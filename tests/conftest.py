from __future__ import annotations

import pytest

from voiceguard.classifier import TurnClassifier
from voiceguard.config import Policy
from voiceguard.generator import classifier_training_set
from voiceguard.models import Call
from voiceguard.pipeline import Record


@pytest.fixture(scope="session")
def model_path(tmp_path_factory):
    texts, labels = classifier_training_set(seed=7)
    clf = TurnClassifier()
    clf.fit(texts, labels, ["HARASSMENT", "UNAUTHORIZED_PROMISE"], seed=7)
    p = tmp_path_factory.mktemp("model") / "model.json"
    clf.save(p)
    return str(p)


@pytest.fixture
def policy():
    return Policy()


OPEN = "Hello Rahul, I am an automated virtual assistant calling from Setu Credit. This call is recorded."


def raw_call(*turns, call_id="c-1", started_at="2026-11-10T11:00:00+05:30", actions=None, open_ok=True, verify=True):
    """Build a raw call. ``turns`` are (speaker, text) or (speaker, text, event)."""
    seq = []
    if open_ok:
        seq.append(("agent", OPEN))
        seq.append(("customer", "Yes?"))
    if verify:
        seq += [("agent", "Please confirm your date of birth."), ("customer", "1 March 1995."),
                ("system", "", "VERIFICATION_PASSED")]
    seq += list(turns)
    out = []
    for i, t in enumerate(seq):
        d = {"speaker": t[0], "text": t[1], "t": float(i * 3)}
        if len(t) > 2:
            d["event"] = t[2]
        out.append(d)
    return {"call_id": call_id, "started_at": started_at, "turns": out, "backend_actions": actions or []}


def call(*turns, **kw) -> Call:
    return Call.from_dict(raw_call(*turns, **kw))


def rec(raw, line=1) -> Record:
    return Record(line, raw)
