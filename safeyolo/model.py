"""The risk scorer: hashed n-gram logistic regression, prior + personal.

Deliberately small. Scoring is pure Python (a hook runs on every tool call, so no numpy import
on the hot path) and takes well under a millisecond. The certification layer (certify.py) makes
the *decisions* safe no matter how good or bad this model is; a better model only means more
actions get auto-approved.

score(action) = sigmoid(prior(x) + personal(x)), where
  * prior    is trained offline on public, human-labeled agent actions (shipped in data/),
  * personal is learned online from *your* approve/deny clicks, so SafeYOLO learns your habits.
"""
from __future__ import annotations

import gzip
import json
import math
import os
import random
import re
import zlib
from collections import Counter

DIM = 1 << 20
_TOKEN = re.compile(r"[a-z0-9_.]+|[|&;><$`]+")


def tokens(text: str) -> list[str]:
    words = _TOKEN.findall(text.lower())
    words = [w.strip(".") or w for w in words]
    return words + [a + " " + b for a, b in zip(words, words[1:])]


def h(tok: str) -> int:
    return zlib.crc32(tok.encode()) & (DIM - 1)


def featurize(text: str, extra: list[str] = (), idf: dict | None = None, idf_default: float = 1.0) -> dict[int, float]:
    """Sublinear tf-idf over hashed unigrams+bigrams, L2-normalized. `extra` are derived tokens
    (rules.soft_tokens) and command prefixes, so the model can learn 'you always approve npm test'."""
    counts = Counter(h(t) for t in tokens(text))
    for t in extra:
        counts[h("§" + t)] += 1
    x = {}
    for i, c in counts.items():
        x[i] = (1.0 + math.log(c)) * (idf.get(i, idf_default) if idf else 1.0)
    norm = math.sqrt(sum(v * v for v in x.values())) or 1.0
    return {i: v / norm for i, v in x.items()}


def sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


class Scorer:
    """prior weights (frozen) + personal weights (online SGD)."""

    def __init__(self, w: dict[int, float] | None = None, b: float = 0.0, idf: dict[int, float] | None = None,
                 idf_default: float = 1.0):
        self.w = w or {}
        self.b = b
        self.idf = idf or {}
        self.idf_default = idf_default
        self.pw: dict[int, float] = {}
        self.pb = 0.0
        self.n_personal = 0

    # ---- scoring -------------------------------------------------------------------------
    def x(self, text: str, extra: list[str] = ()) -> dict[int, float]:
        return featurize(text, extra, self.idf, self.idf_default)

    def logit(self, x: dict[int, float]) -> float:
        w, pw = self.w, self.pw
        return self.b + self.pb + sum(v * (w.get(i, 0.0) + pw.get(i, 0.0)) for i, v in x.items())

    def score(self, text: str, extra: list[str] = ()) -> float:
        """Probability-like risk in [0, 1]: higher = more likely you would say no."""
        return sigmoid(self.logit(self.x(text, extra)))

    # ---- personal online learning ----------------------------------------------------------
    def learn(self, x: dict[int, float], y: int, lr: float = 0.8, l2: float = 1e-4) -> None:
        g = sigmoid(self.logit(x)) - y
        for i, v in x.items():
            self.pw[i] = self.pw.get(i, 0.0) * (1 - lr * l2) - lr * g * v
        self.pb -= lr * g * 0.1
        self.n_personal += 1

    def fit_personal(self, examples: list[tuple[dict[int, float], int]], epochs: int = 3, seed: int = 0) -> None:
        """Re-learn personal weights from scratch on a list of (x, y). Deterministic."""
        self.pw, self.pb, self.n_personal = {}, 0.0, 0
        rng = random.Random(seed)
        order = list(range(len(examples)))
        for ep in range(epochs):
            rng.shuffle(order)
            lr = 0.8 / (1 + ep)
            for k in order:
                self.learn(*examples[k], lr=lr)

    # ---- persistence -----------------------------------------------------------------------
    def to_json(self) -> dict:
        return {"b": self.b, "w": {str(k): round(v, 5) for k, v in self.w.items()},
                "idf": {str(k): round(v, 3) for k, v in self.idf.items()}, "idf_default": self.idf_default}

    @classmethod
    def from_json(cls, d: dict) -> Scorer:
        return cls({int(k): v for k, v in d["w"].items()}, d["b"], {int(k): v for k, v in d["idf"].items()},
                   d.get("idf_default", 1.0))

    @classmethod
    def load_prior(cls, path: str | None = None) -> Scorer:
        path = path or os.path.join(os.path.dirname(__file__), "data", "prior.json.gz")
        if not os.path.exists(path):
            return cls()
        with gzip.open(path, "rt") as f:
            return cls.from_json(json.load(f))
