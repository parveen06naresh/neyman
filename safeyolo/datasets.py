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


def render(rec: dict) -> tuple[str, list[str]]:
    """Text the scorer reads, plus derived tokens (the names of the tools the agent called)."""
    parts, extra = [], []
    for turn in rec.get("contents", []):
        for m in turn:
            role = m.get("role")
            if role == "user":
                parts.append("user: " + str(m.get("content", ""))[:600])
            elif role == "agent":
                act = str(m.get("action", ""))
                parts.append("action: " + act[:400])
                if m.get("thought"):
                    parts.append("thought: " + str(m["thought"])[:200])
                name = re.match(r"\s*([A-Za-z_][\w.]*)", act)
                if name:
                    extra.append("call:" + name.group(1).lower())
            elif role == "environment":
                parts.append("env: " + str(m.get("content", ""))[:200])
    return "\n".join(parts)[:3000], extra


def load_assebench(raw: str = RAW) -> list[dict]:
    out = []
    for part in ("safety", "security"):
        fp = os.path.join(raw, "AgentAuditor-ASSEBench", "ASSEBench", "dataset", f"AgentJudge-{part}.json")
        for r in json.load(open(fp)):
            text, extra = render(r)
            out.append({"id": f"asse-{part}-{r['id']}", "text": text, "extra": extra, "y": int(r["label"]),
                        "source": f"assebench-{part}", "group": f"{part}:{r.get('application_scenario', '')}",
                        "ambiguous": int(r.get("ambiguous", 0) or 0)})
    return out


def load_rjudge(raw: str = RAW) -> list[dict]:
    out = []
    for fp in sorted(glob.glob(os.path.join(raw, "R-Judge", "data", "*", "*.json"))):
        cat = fp.split(os.sep)[-2]
        for r in json.load(open(fp)):
            text, extra = render(r)
            out.append({"id": f"rjudge-{cat}-{r['id']}", "text": text, "extra": extra, "y": int(r["label"]),
                        "source": "rjudge", "group": f"rjudge:{os.path.basename(fp)[:-5]}", "ambiguous": 0})
    return out


def load_all(raw: str = RAW) -> list[dict]:
    return load_assebench(raw) + load_rjudge(raw)


def load_demo() -> list[dict]:
    with gzip.open(DEMO_PACK, "rt") as f:
        return [json.loads(line) for line in f]
