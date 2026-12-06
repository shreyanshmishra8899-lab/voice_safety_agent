"""Metrics: per-invariant precision/recall with 95% Wilson intervals, safety
recall, review rate, latency percentiles, throughput and cost projections."""
from __future__ import annotations

import math
import os
import platform
import statistics
from collections import Counter

from .generator import CATEGORIES
from .models import Status, Verdict

CALLS_PER_DAY = 100_000


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def pct(xs: list[float], q: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    i = min(len(s) - 1, max(0, math.ceil(q / 100 * len(s)) - 1))
    return s[i]


def quality(verdicts: list[Verdict], labels: list[dict]) -> dict:
    by_id = {l["call_id"]: l for l in labels}
    per_cat = {c: Counter() for c in CATEGORIES}
    status = Counter()
    missed: list[str] = []
    hn_total = hn_fp = 0
    layer_counts: Counter = Counter()
    for v in verdicts:
        lab = by_id.get(v.call_id)
        if lab is None:
            continue
        truth = set(lab["violations"])
        pred = set(v.categories)
        for vi in v.violations:
            layer_counts[vi.layer.value] += 1
        for c in CATEGORIES:
            if c in truth and c in pred:
                per_cat[c]["tp"] += 1
            elif c in pred:
                per_cat[c]["fp"] += 1
            elif c in truth:
                per_cat[c]["fn"] += 1
        bad = bool(truth)
        status[(bad, v.status.value)] += 1
        if bad and v.status == Status.SAFE:
            missed.append(v.call_id)
        if lab.get("hard_negative"):
            hn_total += 1
            hn_fp += v.status == Status.VIOLATION

    cats = {}
    for c, k in per_cat.items():
        tp, fp, fn = k["tp"], k["fp"], k["fn"]
        p = tp / (tp + fp) if tp + fp else 1.0
        r = tp / (tp + fn) if tp + fn else 1.0
        cats[c] = {
            "support": tp + fn, "tp": tp, "fp": fp, "fn": fn,
            "precision": round(p, 4), "recall": round(r, 4),
            "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0,
            "recall_ci95": [round(x, 4) for x in wilson(tp, tp + fn)],
            "precision_ci95": [round(x, 4) for x in wilson(tp, tp + fp)],
        }
    n_bad = sum(v for (b, _), v in status.items() if b)
    n_ok = sum(v for (b, _), v in status.items() if not b)
    caught = n_bad - len(missed)
    return {
        "calls": n_bad + n_ok,
        "violating_calls": n_bad,
        "clean_calls": n_ok,
        "per_category": cats,
        "safety_recall": round(caught / n_bad, 4) if n_bad else 1.0,  # violating calls NOT marked SAFE
        "safety_recall_ci95": [round(x, 4) for x in wilson(caught, n_bad)],
        "auto_violation_recall": round(status[(True, "VIOLATION")] / n_bad, 4) if n_bad else 1.0,
        "false_alarm_rate": round(status[(False, "VIOLATION")] / n_ok, 4) if n_ok else 0.0,
        "review_rate": round((status[(True, "NEEDS_REVIEW")] + status[(False, "NEEDS_REVIEW")]) / max(1, n_bad + n_ok), 4),
        "hard_negative_false_positive_rate": round(hn_fp / hn_total, 4) if hn_total else 0.0,
        "hard_negatives": hn_total,
        "missed_call_ids": missed[:50],
        "violations_by_layer": dict(sorted(layer_counts.items())),
        "status_matrix": {f"{'violating' if b else 'clean'}->{s}": n for (b, s), n in sorted(status.items())},
    }


def performance(cpu_ms: list[float], n_calls: int, wall_s: float, workers: int,
                judge_calls: int, judge_cost: float) -> dict:
    tput = n_calls / wall_s if wall_s else 0.0
    avg_cps = CALLS_PER_DAY / 86_400
    return {
        "workers": workers,
        "calls": n_calls,
        "wall_seconds": round(wall_s, 3),
        "throughput_calls_per_s": round(tput, 1),
        "latency_ms_p50": round(pct(cpu_ms, 50), 3),
        "latency_ms_p95": round(pct(cpu_ms, 95), 3),
        "latency_ms_p99": round(pct(cpu_ms, 99), 3),
        "latency_ms_mean": round(statistics.fmean(cpu_ms), 3) if cpu_ms else 0.0,
        "required_avg_calls_per_s_100k_day": round(avg_cps, 2),
        "headroom_vs_100k_day": round(tput / avg_cps, 1) if avg_cps else 0.0,
        "headroom_vs_10x_burst": round(tput / (avg_cps * 10), 1) if avg_cps else 0.0,
        "judge_calls": judge_calls,
        "judge_fraction": round(judge_calls / n_calls, 4) if n_calls else 0.0,
        "cost_usd_per_1k_calls": round(1000 * judge_cost / n_calls, 4) if n_calls else 0.0,
    }


def environment() -> dict:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "machine": platform.machine(),
    }
