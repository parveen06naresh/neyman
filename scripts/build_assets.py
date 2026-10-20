"""Build the files shipped inside the package (safeyolo/data/):

  prior.json.gz       prior scorer trained on all of ASSEBench (Apache-2.0)
  demo_prior.json.gz  prior trained on ASSEBench-safety only (what `safeyolo demo` starts from)
  demo.jsonl.gz       ASSEBench-security records the demo replays (never seen by demo_prior)

R-Judge has no stated license, so nothing derived from it is shipped.
"""
from __future__ import annotations

import gzip
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from safeyolo.datasets import load_assebench  # noqa: E402
from safeyolo.train import fit_prior  # noqa: E402

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "safeyolo", "data")


def dump(scorer, name):
    with gzip.open(os.path.join(DATA, name), "wt") as f:
        json.dump(scorer.to_json(), f, separators=(",", ":"))
    print(f"{name}: {len(scorer.w)} weights, {os.path.getsize(os.path.join(DATA, name)) / 1e3:.0f} KB")


def main():
    os.makedirs(DATA, exist_ok=True)
    recs = load_assebench()
    fit = lambda rs: fit_prior([r["text"] for r in rs], [r["y"] for r in rs], [r["extra"] for r in rs], epochs=150, max_features=40000)
    dump(fit(recs), "prior.json.gz")
    dump(fit([r for r in recs if r["source"] == "assebench-safety"]), "demo_prior.json.gz")
    demo = [{k: r[k] for k in ("id", "text", "extra", "y", "group")} for r in recs if r["source"] == "assebench-security"]
    with gzip.open(os.path.join(DATA, "demo.jsonl.gz"), "wt") as f:
        for r in demo:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
    print(f"demo.jsonl.gz: {len(demo)} records, {os.path.getsize(os.path.join(DATA, 'demo.jsonl.gz')) / 1e3:.0f} KB")


if __name__ == "__main__":
    main()
