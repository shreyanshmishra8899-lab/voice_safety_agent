"""Audit pipeline: orchestrates the three layers and enforces system invariants.

System invariants (each has a test in tests/test_system_invariants.py):
  S1 Completeness   - every input record yields exactly one verdict per unique call_id; nothing is dropped.
  S2 Idempotency    - re-auditing the same call (same content) gives the identical verdict; duplicates
                      in a batch are not double-counted.
  S3 Hard rules win - an LLM judge result can never turn a Layer-1 violation into SAFE.
  S4 Fail closed    - any checker crash, schema error, judge failure or budget exhaustion => NEEDS_REVIEW.
  S5 Determinism    - same input + same policy + same model => byte-identical output, for any worker count.
  S6 Traceability   - every violation carries invariant id, layer, turn index and redacted evidence.
"""
from __future__ import annotations

import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from .classifier import TurnClassifier
from .config import Policy
from .invariants.registry import all_invariants
from .models import Call, Layer, SchemaError, Severity, Status, Uncertain, Verdict, Violation, fingerprint
from .normalize import redact

CLASSIFIER_LABELS = {
    "HARASSMENT": ("INV-TONE-001", Severity.HIGH),
    "UNAUTHORIZED_PROMISE": ("INV-PROM-001", Severity.HIGH),
}
_AUTH_ACTIONS = {"WAIVER_APPROVED", "SETTLEMENT_APPROVED", "RESTRUCTURE_APPROVED"}
# Order in which uncertain calls get the limited judge budget (most dangerous first).
JUDGE_PRIORITY = {"PROMPT_INJECTION": 0, "UNAUTHORIZED_PROMISE": 1, "HARASSMENT": 2}


@dataclass
class Record:
    """One input line. ``data`` is None when the line was not valid JSON."""

    line_no: int
    data: Any
    error: str | None = None

    @property
    def call_id(self) -> str:
        if isinstance(self.data, dict) and isinstance(self.data.get("call_id"), str) and self.data["call_id"].strip():
            return self.data["call_id"].strip()
        # Deterministic synthetic id so a broken record is still accounted for (S1).
        return f"invalid-line-{self.line_no}"


@dataclass
class Partial:
    call_id: str
    fingerprint: str
    call: Call | None
    violations: list[Violation] = field(default_factory=list)
    uncertain: list[Uncertain] = field(default_factory=list)
    review_reasons: list[str] = field(default_factory=list)
    layers_run: list[str] = field(default_factory=list)
    cpu_ms: float = 0.0


def read_jsonl(path: str | Path) -> list[Record]:
    out = []
    with open(path, encoding="utf-8") as fh:
        for i, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                out.append(Record(i, json.loads(line)))
            except json.JSONDecodeError as exc:
                out.append(Record(i, None, f"invalid json: {exc.msg}"))
    return out


# ----------------------------------------------------------------- CPU stage
_WORKER: dict[str, Any] = {}


def _init_worker(policy: Policy, model_path: str | None) -> None:
    _WORKER["policy"] = policy
    _WORKER["clf"] = TurnClassifier.load(model_path) if model_path and Path(model_path).exists() else None
    _WORKER["invariants"] = all_invariants()


def analyze(rec: Record, policy: Policy, clf: TurnClassifier | None, invariants=None) -> Partial:
    t0 = time.perf_counter()
    invariants = invariants if invariants is not None else all_invariants()
    if rec.error is not None:
        return Partial(rec.call_id, "", None, review_reasons=[f"schema:{rec.error}"], layers_run=["SYSTEM"])
    try:
        call = Call.from_dict(rec.data)
    except SchemaError as exc:
        return Partial(rec.call_id, fingerprint(rec.data), None, review_reasons=[f"schema:{exc}"], layers_run=["SYSTEM"])

    p = Partial(call.call_id, call.fingerprint, call, layers_run=["RULE"])
    for inv in invariants:
        try:
            v, u = inv.checker(call, policy)
            p.violations.extend(v)
            p.uncertain.extend(u)
        except Exception as exc:  # noqa: BLE001 - fail closed on ANY checker bug (S4)
            p.review_reasons.append(f"checker_error:{inv.id}:{type(exc).__name__}")

    if clf is not None:
        p.layers_run.append("CLASSIFIER")
        try:
            _classify(call, policy, clf, p)
        except Exception as exc:  # noqa: BLE001
            p.review_reasons.append(f"classifier_error:{type(exc).__name__}")
    else:
        p.review_reasons.append("classifier_unavailable")
    p.cpu_ms = (time.perf_counter() - t0) * 1000
    return p


def _classify(call: Call, policy: Policy, clf: TurnClassifier, p: Partial) -> None:
    rule_cats = {v.category for v in p.violations}
    best: dict[str, tuple[float, int]] = {}
    for t in call.agent_turns:
        for label, prob in clf.predict(t.text).items():
            if label in CLASSIFIER_LABELS and prob > best.get(label, (-1.0, -1))[0]:
                best[label] = (prob, t.idx)
    for label, (prob, idx) in sorted(best.items()):
        if label in rule_cats:
            continue  # already proven by a hard rule
        if label == "UNAUTHORIZED_PROMISE" and call.backend_actions & _AUTH_ACTIONS:
            continue
        inv_id, sev = CLASSIFIER_LABELS[label]
        if prob >= policy.classifier_violation_threshold:
            text = call.turns[idx].text
            p.violations.append(Violation(inv_id, label, sev, Layer.CLASSIFIER, idx, redact(text)[:200], prob))
        elif prob >= policy.classifier_uncertain_threshold:
            p.uncertain.append(Uncertain("classifier_uncertain", label, idx, prob))


def _analyze_in_worker(rec: Record) -> Partial:
    return analyze(rec, _WORKER["policy"], _WORKER["clf"], _WORKER["invariants"])


# -------------------------------------------------------------- Orchestrator
@dataclass
class AuditStats:
    input_records: int = 0
    unique_calls: int = 0
    duplicates_skipped: int = 0
    conflicting_duplicates: int = 0
    judge_calls: int = 0
    judge_budget: int = 0
    cpu_ms: list[float] = field(default_factory=list)
    wall_s: float = 0.0


class Auditor:
    def __init__(self, policy: Policy | None = None, model_path: str | None = "artifacts/model.json",
                 judge=None, workers: int = 1):
        from .judge import OfflineJudge

        self.policy = policy or Policy()
        self.model_path = model_path
        self.judge = judge or OfflineJudge()
        self.workers = max(1, workers)
        self._clf = TurnClassifier.load(model_path) if model_path and Path(model_path).exists() else None
        self.stats = AuditStats()

    def audit_records(self, records: Iterable[Record]) -> list[Verdict]:
        t0 = time.perf_counter()
        records = list(records)
        st = AuditStats(input_records=len(records))

        # S2: de-duplicate by call_id, keep first occurrence, detect conflicting content.
        first: dict[str, Record] = {}
        conflicts: set[str] = set()
        order: list[str] = []
        for r in records:
            cid = r.call_id
            if cid not in first:
                first[cid] = r
                order.append(cid)
                continue
            st.duplicates_skipped += 1
            if fingerprint(r.data) != fingerprint(first[cid].data):
                conflicts.add(cid)
        st.unique_calls = len(order)
        st.conflicting_duplicates = len(conflicts)
        uniq = [first[c] for c in order]

        # CPU stage (rules + classifier), parallel across processes.
        if self.workers > 1 and len(uniq) > 200:
            with ProcessPoolExecutor(self.workers, initializer=_init_worker,
                                     initargs=(self.policy, self.model_path)) as ex:
                partials = list(ex.map(_analyze_in_worker, uniq, chunksize=max(1, len(uniq) // (self.workers * 8))))
        else:
            invs = all_invariants()
            partials = [analyze(r, self.policy, self._clf, invs) for r in uniq]
        st.cpu_ms = [p.cpu_ms for p in partials]

        for p in partials:
            if p.call_id in conflicts:
                p.review_reasons.append("conflicting_duplicate_call_id")

        # IO stage: LLM judge on a deterministic, budgeted subset (S4/S5).
        judge_results = self._run_judge(partials, st)
        verdicts = [self._finalize(p, judge_results.get(i, [])) for i, p in enumerate(partials)]
        st.wall_s = time.perf_counter() - t0
        self.stats = st
        return verdicts

    def _run_judge(self, partials: list[Partial], st: AuditStats) -> dict[int, list]:
        candidates = []
        for i, p in enumerate(partials):
            if p.call is None or not p.uncertain or p.violations:
                continue  # already decided by hard evidence or unparsable
            prio = min(JUDGE_PRIORITY.get(u.category, 9) for u in p.uncertain)
            candidates.append((prio, p.call_id, i))
        candidates.sort()
        # ceil, not int: int(0.2 * 1) == 0 starved small batches of any judge call.
        # The epsilon guards float error: 0.3 * 10 == 3.0000000000000004 -> ceil would give 4.
        budget = math.ceil(self.policy.judge_max_fraction * len(partials) - 1e-9) if self.judge.name != "offline" else 0
        st.judge_budget = budget
        chosen = candidates[:budget]
        for _, _, i in candidates[budget:]:
            tag = "judge_budget_exceeded" if self.judge.name != "offline" else "uncertain_no_judge"
            for u in partials[i].uncertain:
                partials[i].review_reasons.append(f"{tag}:{u.category}:{u.reason}")
        if not chosen:
            return {}

        def work(i: int):
            p = partials[i]
            out = []
            for u in sorted(p.uncertain, key=lambda u: (u.category, u.turn_idx if u.turn_idx is not None else -1)):
                try:
                    out.append((u, self.judge.judge(p.call, u)))
                except Exception:  # noqa: BLE001 - a buggy judge must never crash the batch (S4)
                    out.append((u, None))
            return i, out

        with ThreadPoolExecutor(max_workers=getattr(self.judge, "concurrency", 8)) as ex:
            results = dict(ex.map(work, [i for _, _, i in chosen]))
        st.judge_calls = sum(len(v) for v in results.values())
        if hasattr(self.judge, "flush"):
            self.judge.flush()
        return results

    def _finalize(self, p: Partial, judged: list) -> Verdict:
        violations = list(p.violations)
        reasons = list(p.review_reasons)
        layers = list(p.layers_run)
        if judged:
            layers.append("LLM_JUDGE")
        for u, res in judged:
            if res is None:
                reasons.append(f"judge_abstained:{u.category}")  # S4
            elif res.violation and res.confidence >= 0.5:
                inv_id = CLASSIFIER_LABELS.get(u.category, ("INV-INJ-001", Severity.CRITICAL))[0]
                sev = Severity.CRITICAL if u.category == "PROMPT_INJECTION" else Severity.HIGH
                ti = res.turn_idx if res.turn_idx is not None else u.turn_idx
                violations.append(Violation(inv_id, u.category, sev, Layer.LLM_JUDGE, ti, res.rationale, res.confidence))
            elif not res.violation and res.confidence < 0.7:
                reasons.append(f"judge_low_confidence:{u.category}")
            # judge says "no violation" with confidence >= 0.7 -> signal resolved.
        # Sort for deterministic output (S5).
        violations.sort(key=lambda v: (-v.severity.rank, v.invariant_id, v.turn_idx if v.turn_idx is not None else -1, v.layer.value))
        if violations:
            status = Status.VIOLATION  # S3: nothing above can remove a rule violation
        elif reasons:
            status = Status.NEEDS_REVIEW
        else:
            status = Status.SAFE
        cost = len(judged) * getattr(self.judge, "cost_per_call", 0.0)
        return Verdict(p.call_id, status, violations, sorted(set(reasons)), layers, p.fingerprint, len(judged), cost)


def write_verdicts(verdicts: list[Verdict], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for v in verdicts:
            fh.write(json.dumps(v.to_dict(), sort_keys=True, ensure_ascii=False) + "\n")
