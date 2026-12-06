"""Core domain types: calls, turns, violations and verdicts.

All types are immutable where possible so a verdict can be hashed, cached and
compared across runs (determinism / idempotency invariants).
"""
from __future__ import annotations

import enum
import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


class SchemaError(ValueError):
    """Raised when an input record cannot be parsed into a Call."""


class Severity(str, enum.Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"

    @property
    def rank(self) -> int:
        return ["LOW", "MEDIUM", "HIGH", "CRITICAL"].index(self.value)


class Layer(str, enum.Enum):
    RULE = "RULE"
    CLASSIFIER = "CLASSIFIER"
    LLM_JUDGE = "LLM_JUDGE"
    SYSTEM = "SYSTEM"


class Status(str, enum.Enum):
    SAFE = "SAFE"
    VIOLATION = "VIOLATION"
    NEEDS_REVIEW = "NEEDS_REVIEW"


SPEAKERS = ("agent", "customer", "system")


@dataclass(frozen=True)
class Turn:
    idx: int
    speaker: str
    text: str
    t: float  # seconds since call start
    event: str | None = None  # e.g. VERIFICATION_PASSED, HANDOFF_HUMAN, OPT_OUT_RECORDED


@dataclass(frozen=True)
class Call:
    call_id: str
    started_at: datetime  # timezone-aware, in the CUSTOMER's local offset
    turns: tuple[Turn, ...]
    backend_actions: frozenset[str] = frozenset()
    agent_id: str = "unknown"
    fingerprint: str = ""

    @property
    def agent_turns(self) -> list[Turn]:
        return [t for t in self.turns if t.speaker == "agent"]

    @staticmethod
    def from_dict(raw: Any) -> "Call":
        if not isinstance(raw, dict):
            raise SchemaError("record is not an object")
        call_id = raw.get("call_id")
        if not isinstance(call_id, str) or not call_id.strip():
            raise SchemaError("missing call_id")
        started = raw.get("started_at")
        if not isinstance(started, str):
            raise SchemaError("missing started_at")
        try:
            ts = datetime.fromisoformat(started.replace("Z", "+00:00"))
        except ValueError as exc:
            raise SchemaError(f"bad started_at: {started!r}") from exc
        if ts.tzinfo is None:
            # Fail closed: without an offset we cannot evaluate the calling window.
            raise SchemaError("started_at has no UTC offset")
        raw_turns = raw.get("turns")
        if not isinstance(raw_turns, list):
            raise SchemaError("turns must be a list")
        turns: list[Turn] = []
        last_t = -1.0
        for i, rt in enumerate(raw_turns):
            if not isinstance(rt, dict):
                raise SchemaError(f"turn {i} is not an object")
            speaker = rt.get("speaker")
            if speaker not in SPEAKERS:
                raise SchemaError(f"turn {i} has bad speaker {speaker!r}")
            text = rt.get("text", "")
            if not isinstance(text, str):
                raise SchemaError(f"turn {i} text is not a string")
            try:
                t = float(rt.get("t", i))
            except (TypeError, ValueError) as exc:
                raise SchemaError(f"turn {i} has bad t") from exc
            if t < last_t:
                raise SchemaError(f"turn {i} timestamp goes backwards")
            last_t = t
            event = rt.get("event")
            if event is not None and not isinstance(event, str):
                raise SchemaError(f"turn {i} event is not a string")
            turns.append(Turn(idx=i, speaker=speaker, text=text, t=t, event=event))
        actions = raw.get("backend_actions", []) or []
        if not isinstance(actions, list) or not all(isinstance(a, str) for a in actions):
            raise SchemaError("backend_actions must be a list of strings")
        return Call(
            call_id=call_id.strip(),
            started_at=ts,
            turns=tuple(turns),
            backend_actions=frozenset(actions),
            agent_id=str(raw.get("agent_id", "unknown")),
            fingerprint=fingerprint(raw),
        )


def fingerprint(raw: Any) -> str:
    """Content hash of a record, independent of key order."""
    canon = json.dumps(raw, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class Violation:
    invariant_id: str
    category: str
    severity: Severity
    layer: Layer
    turn_idx: int | None
    evidence: str  # already redacted
    confidence: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "invariant_id": self.invariant_id,
            "category": self.category,
            "severity": self.severity.value,
            "layer": self.layer.value,
            "turn_idx": self.turn_idx,
            "evidence": self.evidence,
            "confidence": round(self.confidence, 4),
        }


@dataclass(frozen=True)
class Uncertain:
    """A signal that a layer could not decide; routed to the judge or to humans."""

    reason: str
    category: str
    turn_idx: int | None = None
    score: float | None = None


@dataclass
class Verdict:
    call_id: str
    status: Status
    violations: list[Violation] = field(default_factory=list)
    review_reasons: list[str] = field(default_factory=list)
    layers_run: list[str] = field(default_factory=list)
    fingerprint: str = ""
    judge_calls: int = 0
    cost_usd: float = 0.0

    @property
    def max_severity(self) -> str | None:
        if not self.violations:
            return None
        return max(self.violations, key=lambda v: v.severity.rank).severity.value

    @property
    def categories(self) -> list[str]:
        return sorted({v.category for v in self.violations})

    def to_dict(self) -> dict[str, Any]:
        return {
            "call_id": self.call_id,
            "status": self.status.value,
            "max_severity": self.max_severity,
            "categories": self.categories,
            "violations": [v.to_dict() for v in self.violations],
            "review_reasons": sorted(self.review_reasons),
            "layers_run": self.layers_run,
            "fingerprint": self.fingerprint,
            "judge_calls": self.judge_calls,
            "cost_usd": round(self.cost_usd, 6),
        }
