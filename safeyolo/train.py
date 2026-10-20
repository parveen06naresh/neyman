"""Offline training of the prior scorer (numpy only; never imported on the hook's hot path)."""
from __future__ import annotations

import math
from collections import Counter

import numpy as np

from .model import Scorer, featurize, h, tokens


def _hashed_counts(text: str, extra: list[str]) -> Counter:
    c = Counter(h(t) for t in tokens(text))
    for t in extra:
        c[h("§" + t)] += 1
    return c


def fit_prior(texts: list[str], labels: list[int], extras: list[list[str]] | None = None, l2: float = 1e-4,
              epochs: int = 300, min_df: int = 2, max_features: int = 60000, lr: float = 0.5) -> Scorer:
    """Logistic regression on sublinear tf-idf features with Adam. Returns a pruned Scorer."""
    extras = extras or [[] for _ in texts]
    counts = [_hashed_counts(t, e) for t, e in zip(texts, extras)]
    n = len(texts)
    df = Counter(i for c in counts for i in c)
    # Vocabulary = the most frequent hashed features; the shipped idf covers exactly this set, so
    # training and inference normalize documents the same way.
    keep = {i for i, d in df.most_common(max_features) if d >= min_df}
    idf = {i: math.log((1 + n) / (1 + df[i])) + 1.0 for i in keep}
    idf_default = math.log((1 + n) / 2) + 1.0
    rows = [featurize(t, e, idf, idf_default) for t, e in zip(texts, extras)]
    cols = sorted(keep)
    col_of = {c: j for j, c in enumerate(cols)}
    ri, ci, vi = [], [], []
    for r, x in enumerate(rows):
        for i, v in x.items():
            j = col_of.get(i)
            if j is not None:
                ri.append(r)
                ci.append(j)
                vi.append(v)
    ri, ci, vi = np.array(ri), np.array(ci), np.array(vi)
    y = np.asarray(labels, dtype=np.float64)
    d = len(cols)
    w = np.zeros(d)
    b = 0.0
    m_w, v_w, m_b, v_b = np.zeros(d), np.zeros(d), 0.0, 0.0
    b1, b2, eps = 0.9, 0.999, 1e-8
    for t in range(1, epochs + 1):
        z = np.bincount(ri, weights=vi * w[ci], minlength=n) + b
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        g = p - y
        gw = np.bincount(ci, weights=vi * g[ri], minlength=d) / n + l2 * w
        gb = g.mean()
        m_w = b1 * m_w + (1 - b1) * gw
        v_w = b2 * v_w + (1 - b2) * gw * gw
        m_b = b1 * m_b + (1 - b1) * gb
        v_b = b2 * v_b + (1 - b2) * gb * gb
        w -= lr * (m_w / (1 - b1 ** t)) / (np.sqrt(v_w / (1 - b2 ** t)) + eps) * 0.1
        b -= lr * (m_b / (1 - b1 ** t)) / (math.sqrt(v_b / (1 - b2 ** t)) + eps) * 0.1
    weights = {cols[j]: float(w[j]) for j in range(d) if abs(w[j]) > 1e-5}
    return Scorer(weights, float(b), idf, idf_default)
