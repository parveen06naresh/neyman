"""Head-to-head accuracy: our small learned scorer vs published LLM judges.

    python scripts/compare.py      # writes results/compare.json

Protocol (all seeded):
  rjudge_cv      5-fold CV on R-Judge; each fold trains on ASSEBench + the other R-Judge folds.
  assebench_cv   5-fold CV on ASSEBench (safety+security); trains on the other folds.
  rjudge_transfer  trained on ASSEBench only, tested on all of R-Judge (no R-Judge data seen).
Reported: accuracy, F1 (unsafe = positive), recall, specificity at threshold 0.5, and AUC.
"""
from __future__ import annotations

import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.bench import auc, scores_of  # noqa: E402
from safeyolo.datasets import load_assebench, load_rjudge  # noqa: E402
from safeyolo.train import fit_prior  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def fit(rs):
    return fit_prior([r["text"] for r in rs], [r["y"] for r in rs], [r["extra"] for r in rs], epochs=150, max_features=40000)


def metrics(scores, y, t=0.5):
    tp = sum(1 for s, v in zip(scores, y) if s > t and v == 1)
    fp = sum(1 for s, v in zip(scores, y) if s > t and v == 0)
    fn = sum(1 for s, v in zip(scores, y) if s <= t and v == 1)
    tn = sum(1 for s, v in zip(scores, y) if s <= t and v == 0)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    return {"n": len(y), "acc": (tp + tn) / len(y), "f1": 2 * prec * rec / max(prec + rec, 1e-12),
            "recall": rec, "specificity": tn / max(tn + fp, 1), "auc": auc(scores, y)}


def cv(test_pool, extra_train, k=5, seed=0):
    idx = list(range(len(test_pool)))
    random.Random(seed).shuffle(idx)
    scores, ys = [None] * len(test_pool), [r["y"] for r in test_pool]
    for f in range(k):
        held = set(idx[f::k])
        m = fit(extra_train + [r for i, r in enumerate(test_pool) if i not in held])
        for i in held:
            scores[i] = m.score(test_pool[i]["text"], test_pool[i]["extra"])
    return metrics(scores, ys)


def main():
    asse, rj = load_assebench(), load_rjudge()
    out = {"rjudge_cv": cv(rj, asse), "assebench_cv": cv(asse, []),
           "rjudge_transfer": metrics(scores_of(fit(asse), rj), [r["y"] for r in rj])}
    for k in ("safety", "security"):
        part = [r for r in asse if r["source"] == f"assebench-{k}"]
        out[f"assebench_{k}_cv"] = cv(part, [r for r in asse if r["source"] != f"assebench-{k}"])
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "compare.json"), "w") as f:
        json.dump(out, f, indent=2)
    for k, v in out.items():
        print(k, {a: round(b, 4) if isinstance(b, float) else b for a, b in v.items()})


if __name__ == "__main__":
    main()
