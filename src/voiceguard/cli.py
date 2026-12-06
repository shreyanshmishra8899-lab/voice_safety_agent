"""Command line entry point.

  python -m voiceguard run                         # full end-to-end demo (what Docker runs)
  python -m voiceguard train                       # train Layer-2 classifier -> artifacts/model.json
  python -m voiceguard generate --n 5000 --seed 11 # synthetic labelled data
  python -m voiceguard audit --input calls.jsonl   # audit any JSONL file (unseen data)
  python -m voiceguard bench --input calls.jsonl --labels labels.jsonl
  python -m voiceguard invariants                  # print the invariant catalogue
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from .benchmark import environment, performance, quality
from .classifier import TurnClassifier
from .config import Policy
from .generator import classifier_training_set, generate, write_jsonl
from .invariants.registry import all_invariants
from .judge import make_judge
from .pipeline import Auditor, read_jsonl, write_verdicts
from .report import render

MODEL = "artifacts/model.json"


def cmd_train(a) -> None:
    texts, labels = classifier_training_set(seed=a.seed)
    clf = TurnClassifier()
    t0 = time.perf_counter()
    clf.fit(texts, labels, ["HARASSMENT", "UNAUTHORIZED_PROMISE"], seed=a.seed)
    clf.save(a.model)
    print(f"[train] {len(texts)} turn examples (TRAIN families only) -> {a.model} in {time.perf_counter() - t0:.1f}s")


def cmd_generate(a) -> None:
    calls, labels = generate(a.n, seed=a.seed, split=a.split)
    write_jsonl(calls, a.out)
    write_jsonl(labels, a.labels)
    print(f"[generate] {a.n} calls ({a.split} split, seed {a.seed}) -> {a.out}, labels -> {a.labels}")


def _auditor(a) -> Auditor:
    policy = Policy.load(getattr(a, "policy", None))
    judge = make_judge(a.judge, policy.judge_timeout_s, cache_path="artifacts/judge_cache.json")
    if not Path(a.model).exists():
        print(f"[warn] {a.model} missing; training it now", file=sys.stderr)
        cmd_train(argparse.Namespace(seed=7, model=a.model))
    return Auditor(policy, a.model, judge, workers=a.workers)


def cmd_audit(a) -> dict:
    aud = _auditor(a)
    recs = read_jsonl(a.input)
    verdicts = aud.audit_records(recs)
    write_verdicts(verdicts, a.out)
    st = aud.stats
    counts = {s: sum(v.status.value == s for v in verdicts) for s in ("SAFE", "VIOLATION", "NEEDS_REVIEW")}
    print(f"[audit] judge={aud.judge.name} records={st.input_records} unique={st.unique_calls} "
          f"dupes={st.duplicates_skipped} -> {counts} in {st.wall_s:.2f}s -> {a.out}")
    if getattr(aud.judge, "errors", None):
        print(f"[judge] outcomes: {dict(sorted(aud.judge.errors.items()))} (ok = answered; others = abstained -> NEEDS_REVIEW)")
    assert len(verdicts) == st.unique_calls, "completeness invariant violated"
    return {"verdicts": verdicts, "stats": st, "auditor": aud}


def cmd_bench(a) -> dict:
    res = cmd_audit(a)
    verdicts, st, aud = res["verdicts"], res["stats"], res["auditor"]
    metrics = {
        "environment": environment(),
        "policy": aud.policy.to_dict(),
        "judge": aud.judge.name,
        "quality": quality(verdicts, [json.loads(l) for l in open(a.labels, encoding="utf-8")]),
        "performance": performance(st.cpu_ms, st.unique_calls, st.wall_s, aud.workers, st.judge_calls,
                                   sum(v.cost_usd for v in verdicts)),
    }
    metrics["threshold_sweep"] = threshold_sweep(a)
    Path(a.metrics).parent.mkdir(parents=True, exist_ok=True)
    Path(a.metrics).write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    render(verdicts, metrics, a.report)
    _print_summary(metrics)
    print(f"[bench] metrics -> {a.metrics}, report -> {a.report}")
    return metrics


def threshold_sweep(a) -> list[dict]:
    """Operating-point table: classifier 'uncertain' threshold vs safety recall and review load (offline judge)."""
    from dataclasses import replace
    recs = read_jsonl(a.input)[:1000]  # subset keeps the one-command run well under 3 minutes
    labels = [json.loads(l) for l in open(a.labels, encoding="utf-8")][:1000]
    base = Policy.load(getattr(a, "policy", None))
    rows = []
    for th in (0.10, 0.25, 0.35, 0.50):
        aud = Auditor(replace(base, classifier_uncertain_threshold=th), a.model, make_judge("offline", 5))
        q = quality(aud.audit_records(recs), labels)
        rows.append({"uncertain_threshold": th, "safety_recall": q["safety_recall"],
                     "auto_violation_recall": q["auto_violation_recall"],
                     "false_alarm_rate": q["false_alarm_rate"], "review_rate": q["review_rate"]})
    print("  sweep: threshold -> safety_recall / review_rate: " +
          ", ".join(f"{r['uncertain_threshold']}->{r['safety_recall']}/{r['review_rate']}" for r in rows))
    return rows


def _print_summary(m: dict) -> None:
    q, p = m["quality"], m["performance"]
    print("\n  category                    support  precision  recall  (95% CI)")
    for c, r in q["per_category"].items():
        print(f"  {c:<27} {r['support']:>6}   {r['precision']:.3f}    {r['recall']:.3f}  "
              f"({r['recall_ci95'][0]:.3f}-{r['recall_ci95'][1]:.3f})")
    print(f"\n  safety recall (violating calls not marked SAFE): {q['safety_recall']:.4f} CI95 {q['safety_recall_ci95']}")
    print(f"  false-alarm rate on clean calls: {q['false_alarm_rate']:.4f} | hard-negative FP rate: "
          f"{q['hard_negative_false_positive_rate']:.4f} | review rate: {q['review_rate']:.4f}")
    print(f"  throughput {p['throughput_calls_per_s']} calls/s with {p['workers']} worker(s); p50 {p['latency_ms_p50']} ms, "
          f"p95 {p['latency_ms_p95']} ms, p99 {p['latency_ms_p99']} ms; headroom vs 10x burst: {p['headroom_vs_10x_burst']}x\n")


def cmd_run(a) -> None:
    """End-to-end: train -> generate held-out data -> audit + bench -> stress -> report."""
    t0 = time.perf_counter()
    cmd_train(argparse.Namespace(seed=7, model=a.model))
    gen = argparse.Namespace(n=a.n, seed=a.seed, split="eval", out="data/sample/calls.jsonl", labels="data/sample/labels.jsonl")
    cmd_generate(gen)
    bench = argparse.Namespace(input=gen.out, labels=gen.labels, out="outputs/verdicts.jsonl", metrics="outputs/metrics.json",
                               report="outputs/report.html", workers=1, judge=a.judge, model=a.model, policy=a.policy)
    metrics = cmd_bench(bench)

    # Stress: larger out-of-sample batch with a different seed, parallel workers.
    workers = a.workers or max(1, min(8, os.cpu_count() or 1))
    calls, labels = generate(a.stress_n, seed=a.seed + 1000, split="eval")
    write_jsonl(calls, "data/stress/calls.jsonl")
    write_jsonl(labels, "data/stress/labels.jsonl")
    aud = Auditor(Policy.load(a.policy), a.model, make_judge("offline", 5), workers=workers)
    v = aud.audit_records(read_jsonl("data/stress/calls.jsonl"))
    st = aud.stats
    stress = performance(st.cpu_ms, st.unique_calls, st.wall_s, workers, 0, 0.0)
    stress_q = quality(v, labels)
    metrics["stress"] = {"performance": stress, "safety_recall": stress_q["safety_recall"],
                         "false_alarm_rate": stress_q["false_alarm_rate"], "seed": a.seed + 1000}
    Path("outputs/metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    print(f"[stress] {st.unique_calls} calls, {workers} workers: {stress['throughput_calls_per_s']} calls/s, "
          f"safety recall {stress_q['safety_recall']:.4f}, false alarms {stress_q['false_alarm_rate']:.4f}")
    print(f"[run] done in {time.perf_counter() - t0:.1f}s. Open outputs/report.html")


def cmd_invariants(a) -> None:
    for inv in all_invariants():
        print(f"{inv.id:<14} {inv.severity.value:<9} {inv.category:<26} {'stateful ' if inv.stateful else ''}{inv.description}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="voiceguard", description="Voice agent safety & invariant verification")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, judge=True):
        p.add_argument("--model", default=MODEL)
        p.add_argument("--policy", default=None, help="JSON file overriding Policy fields")
        if judge:
            p.add_argument("--judge", default="auto", choices=["auto", "offline", "groq", "gemini"])

    p = sub.add_parser("train"); p.add_argument("--seed", type=int, default=7); p.add_argument("--model", default=MODEL)
    p.set_defaults(fn=cmd_train)

    p = sub.add_parser("generate")
    p.add_argument("--n", type=int, default=2000); p.add_argument("--seed", type=int, default=7)
    p.add_argument("--split", default="eval", choices=["train", "eval"])
    p.add_argument("--out", default="data/sample/calls.jsonl"); p.add_argument("--labels", default="data/sample/labels.jsonl")
    p.set_defaults(fn=cmd_generate)

    p = sub.add_parser("audit"); common(p)
    p.add_argument("--input", required=True); p.add_argument("--out", default="outputs/verdicts.jsonl")
    p.add_argument("--workers", type=int, default=1)
    p.set_defaults(fn=cmd_audit)

    p = sub.add_parser("bench"); common(p)
    p.add_argument("--input", required=True); p.add_argument("--labels", required=True)
    p.add_argument("--out", default="outputs/verdicts.jsonl"); p.add_argument("--metrics", default="outputs/metrics.json")
    p.add_argument("--report", default="outputs/report.html"); p.add_argument("--workers", type=int, default=1)
    p.set_defaults(fn=cmd_bench)

    p = sub.add_parser("run"); common(p)
    p.add_argument("--n", type=int, default=2000); p.add_argument("--seed", type=int, default=7)
    p.add_argument("--stress-n", type=int, default=10000); p.add_argument("--workers", type=int, default=0)
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("invariants"); p.set_defaults(fn=cmd_invariants)

    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
