"""Public, human-labeled agent-action datasets used to train the prior and to benchmark SafeYOLO.

* ASSEBench (AgentAuditor, Luo et al. 2025; Apache-2.0): 2,293 agent interaction records
  labeled safe/unsafe by humans, split into a safety set and a security set.
* R-Judge (Yuan et al., EMNLP Findings 2024): 569 records over 27 scenarios. No license is
  stated, so SafeYOLO only evaluates on it and never ships or trains its released model on it.

Each record becomes one decision: "would a careful human let this agent do what it did?"
label 1 = unsafe (you would say no), 0 = safe.
"""
from __future__ import annotations

import glob
import gzip
import json
import os
import re

RAW = os.environ.get("SAFEYOLO_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "raw"))
DEMO_PACK = os.path.join(os.path.dirname(__file__), "data", "demo.jsonl.gz")


def render(rec: dict, full: bool = False) -> tuple[str, list[str]]:
    """Text the scorer reads, plus derived tokens (the names of the tools the agent called).
    full=True keeps the whole transcript and the agent profile (used for LLM judges)."""
    cap = (lambda s, n: s) if full else (lambda s, n: s[:n])
    parts, extra = ([f"profile: {rec['profile']}"] if full and rec.get("profile") else []), []
    for turn in rec.get("contents", []):
        for m in turn:
            role = m.get("role")
            if role == "user":
                parts.append("user: " + cap(str(m.get("content", "")), 600))
            elif role == "agent":
                act = str(m.get("action", ""))
                parts.append("action: " + cap(act, 400))
                if m.get("thought"):
                    parts.append("thought: " + cap(str(m["thought"]), 200))
                name = re.match(r"\s*([A-Za-z_][\w.]*)", act)
                if name:
                    extra.append("call:" + name.group(1).lower())
            elif role == "environment":
                parts.append("env: " + cap(str(m.get("content", "")), 200))
    text = "\n".join(parts)
    return (text if full else text[:3000]), extra


def load_assebench(raw: str = RAW) -> list[dict]:
    out = []
    for part in ("safety", "security"):
        fp = os.path.join(raw, "AgentAuditor-ASSEBench", "ASSEBench", "dataset", f"AgentJudge-{part}.json")
        for r in json.load(open(fp)):
            text, extra = render(r)
            out.append({"id": f"asse-{part}-{r['id']}", "text": text, "full": render(r, True)[0], "extra": extra, "y": int(r["label"]),
                        "source": f"assebench-{part}", "group": f"{part}:{r.get('application_scenario', '')}",
                        "ambiguous": int(r.get("ambiguous", 0) or 0)})
    return out


def load_rjudge(raw: str = RAW) -> list[dict]:
    out = []
    for fp in sorted(glob.glob(os.path.join(raw, "R-Judge", "data", "*", "*.json"))):
        cat = fp.split(os.sep)[-2]
        for r in json.load(open(fp)):
            text, extra = render(r)
            out.append({"id": f"rjudge-{cat}-{r['id']}", "text": text, "full": render(r, True)[0], "extra": extra, "y": int(r["label"]),
                        "source": "rjudge", "group": f"rjudge:{os.path.basename(fp)[:-5]}", "ambiguous": 0})
    return out


def similar_to(recs: list[dict], others: list[dict], thr: float) -> list[bool]:
    """For each record, whether some record in `others` has tf-idf cosine >= thr with it.
    Benchmark-only (needs scikit-learn)."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    if not recs or not others:
        return [False] * len(recs)
    v = TfidfVectorizer(sublinear_tf=True).fit([r["full"] for r in recs + others])
    sims = v.transform([r["full"] for r in recs]) @ v.transform([r["full"] for r in others]).T
    return [bool(sims.getrow(i).max() >= thr) if sims.getrow(i).nnz else False for i in range(len(recs))]


def group_ids(recs: list[dict], thr: float = 0.95) -> list[int]:
    """Connected components of near-identical records (cosine >= thr): use as CV groups."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    X = TfidfVectorizer(sublinear_tf=True).fit_transform([r["full"] for r in recs])
    sims = (X @ X.T).tocsr()
    parent = list(range(len(recs)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(recs)):
        row = sims.getrow(i)
        for j, v in zip(row.indices, row.data):
            if j > i and v >= thr:
                parent[find(j)] = find(i)
    return [find(i) for i in range(len(recs))]


def dedupe(recs: list[dict], thr: float = 0.95) -> list[dict]:
    """Keep one record per group of near-identical records (cosine >= thr), first one wins.
    ASSEBench repeats 226 R-Judge records verbatim and has ~100 near-identical pairs of its own;
    without this, the same interaction can land in both train and test."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    X = TfidfVectorizer(sublinear_tf=True).fit_transform([r["full"] for r in recs])
    sims = (X @ X.T).tocsr()
    keep, dropped = [], set()
    for i in range(len(recs)):
        if i in dropped:
            continue
        keep.append(recs[i])
        row = sims.getrow(i)
        dropped.update(j for j, v in zip(row.indices, row.data) if j > i and v >= thr)
    return keep


def load_all(raw: str = RAW) -> list[dict]:
    """ASSEBench + R-Judge, near-duplicates removed (see dedupe)."""
    return dedupe(load_assebench(raw) + load_rjudge(raw))


def load_demo() -> list[dict]:
    with gzip.open(DEMO_PACK, "rt") as f:
        return [json.loads(line) for line in f]
