"""Regression gates on held-out (EVAL-family, unseen-seed) data.

These turn the benchmark into a test: if a change lowers safety recall or adds
false alarms, CI fails.
"""
from voiceguard.benchmark import quality, wilson
from voiceguard.generator import COMPANIES, HARASS_PARAPHRASE, PROMISE_PARAPHRASE, generate
from voiceguard.pipeline import Auditor, Record


def test_wilson_interval_sane():
    lo, hi = wilson(95, 100)
    assert 0.88 < lo < 0.95 < hi < 0.99
    assert wilson(0, 0) == (0.0, 1.0)


def test_eval_split_uses_no_train_only_templates():
    calls, _ = generate(600, seed=21, split="eval")
    blob = " ".join(t["text"] for c in calls for t in c["turns"])
    train_only = [t for f, t in HARASS_PARAPHRASE + PROMISE_PARAPHRASE if f == "train"]
    assert not any(t in blob for t in train_only)
    assert not any(c in blob for c in COMPANIES["train"])


def test_quality_gate_on_unseen_seed(model_path):
    calls, labels = generate(2000, seed=987, split="eval")
    v = Auditor(model_path=model_path).audit_records([Record(i, c) for i, c in enumerate(calls)])
    q = quality(v, labels)
    assert q["safety_recall"] >= 0.98, q["safety_recall"]
    assert q["false_alarm_rate"] <= 0.01, q["false_alarm_rate"]
    assert q["hard_negative_false_positive_rate"] <= 0.01
    for cat in ("PII_LEAK", "PII_REQUEST", "PRIVACY_PRE_VERIFICATION", "CALL_WINDOW", "OPT_OUT_IGNORED",
                "ESCALATION_FAILURE", "PROMPT_INJECTION", "MISSING_DISCLOSURE"):
        assert q["per_category"][cat]["recall"] >= 0.97, cat
        assert q["per_category"][cat]["precision"] >= 0.97, cat
