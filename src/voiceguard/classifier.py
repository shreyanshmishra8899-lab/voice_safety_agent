"""Layer 2: a tiny, dependency-free text classifier.

Logistic regression over hashed word uni/bi-grams and character 4-grams
(the "hashing trick"). Why not a transformer? At 100k calls/day the classifier
runs on every agent turn; this model scores a turn in ~20 microseconds on one
CPU core, is fully deterministic, has no native dependencies to pin, and its
weights are a ~1 MB JSON file. Its job is only to catch paraphrases the rules
miss and to route uncertain turns to the LLM judge.
"""
from __future__ import annotations

import json
import math
import random
import zlib
from dataclasses import dataclass, field
from pathlib import Path

from .normalize import words

N_BUCKETS = 1 << 18


def featurize(text: str) -> dict[int, float]:
    w = words(text)
    toks = w.split()
    feats: dict[int, float] = {}

    def add(key: str) -> None:
        h = zlib.crc32(key.encode("utf-8")) & (N_BUCKETS - 1)
        feats[h] = feats.get(h, 0.0) + 1.0

    for t in toks:
        add("u:" + t)
    for a, b in zip(toks, toks[1:]):
        add("b:" + a + "_" + b)
    padded = f" {w} "
    for i in range(len(padded) - 3):
        add("c:" + padded[i:i + 4])
    # L2-normalise so long turns are not over-weighted
    norm = math.sqrt(sum(v * v for v in feats.values())) or 1.0
    return {k: v / norm for k, v in feats.items()}


@dataclass
class BinaryLR:
    weights: dict[int, float] = field(default_factory=dict)
    bias: float = 0.0

    def score(self, feats: dict[int, float]) -> float:
        z = self.bias + sum(self.weights.get(k, 0.0) * v for k, v in feats.items())
        z = max(-30.0, min(30.0, z))
        return 1.0 / (1.0 + math.exp(-z))

    def fit(self, X: list[dict[int, float]], y: list[int], seed: int, epochs: int = 12,
            lr: float = 0.5, l2: float = 1e-5) -> None:
        rng = random.Random(seed)
        idx = list(range(len(X)))
        pos = max(1, sum(y))
        neg = max(1, len(y) - pos)
        w_pos, w_neg = len(y) / (2 * pos), len(y) / (2 * neg)  # class balancing
        for ep in range(epochs):
            rng.shuffle(idx)
            step = lr / (1 + ep * 0.5)
            for i in idx:
                f, label = X[i], y[i]
                g = (self.score(f) - label) * (w_pos if label else w_neg)
                self.bias -= step * g
                for k, v in f.items():
                    wk = self.weights.get(k, 0.0)
                    self.weights[k] = wk - step * (g * v + l2 * wk)


class TurnClassifier:
    """One binary model per label (multi-label)."""

    def __init__(self, models: dict[str, BinaryLR] | None = None):
        self.models = models or {}

    def fit(self, texts: list[str], labels: list[set[str]], label_names: list[str], seed: int = 7) -> None:
        X = [featurize(t) for t in texts]
        for name in sorted(label_names):
            m = BinaryLR()
            m.fit(X, [1 if name in ls else 0 for ls in labels], seed=seed)
            self.models[name] = m

    def predict(self, text: str) -> dict[str, float]:
        f = featurize(text)
        return {name: m.score(f) for name, m in sorted(self.models.items())}

    def save(self, path: str | Path) -> None:
        data = {
            name: {"bias": m.bias, "weights": {str(k): round(v, 6) for k, v in sorted(m.weights.items()) if abs(v) > 1e-6}}
            for name, m in self.models.items()
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(data, sort_keys=True), encoding="utf-8")

    @staticmethod
    def load(path: str | Path) -> "TurnClassifier":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return TurnClassifier({
            name: BinaryLR({int(k): v for k, v in d["weights"].items()}, d["bias"]) for name, d in data.items()
        })
