"""SafeYOLO's decision loop, independent of any particular agent.

    decide(action)   -> allow (autopilot) or ask (you decide), with the reason
    record(key, ok)  -> learn from your answer
    resolve()        -> prompts that never ran were denials
    recertify()      -> refit your personal model and re-issue the certificate

Which labels may be used where is the whole trick, so it is spelled out here:

* A label is **uniform** when the action was sent to you regardless of its score: every
  prompt before autopilot exists, and afterwards a random `audit_rate` share of all eligible
  actions. Uniform labels are an unbiased sample of what your agent asks for.
* Uniform labels are split by a hash into calibration (`calib_frac`) and training. The
  certificate uses only calibration labels from the current epoch, and the model never trains on
  them, which is what makes the Learn-then-Test guarantee valid.
* Every other label (prompts above the threshold, hard-floor prompts, imported history) is
  biased, so it only trains the model. Biased data can make the model better, never the
  certificate wrong.
* Audits that autopilot would have approved feed the drift guard. If it fires, the epoch
  advances, old calibration data is retired, and SafeYOLO asks again until it re-earns trust.
"""
from __future__ import annotations

import hashlib
import json
import random
import time
from dataclasses import dataclass, field

from . import store
from .actions import Action
from .certify import Certificate, certify
from .drift import DriftGuard
from .model import Scorer
from .rules import Flag, hard_floor, soft_tokens


@dataclass
class Decision:
    action: str  # "allow" | "ask"
    score: float
    mode: str  # "floor" | "learning" | "autopilot" | "audit" | "above"
    reason: str
    flags: list[Flag] = field(default_factory=list)
    key: str = ""

    @property
    def allowed(self) -> bool:
        return self.action == "allow"


def _extra(act: Action) -> list[str]:
    toks = soft_tokens(act) + list(act.extra_tokens)
    if act.tool == "Bash":
        words = act.command.split()
        if words:
            toks.append("prefix:" + " ".join(words[:2]))
            toks.append("prefix1:" + words[0])
    return toks


def _split(key: str, seq: int, calib_frac: float) -> str:
    """Pseudo-random, label-blind assignment of one answer to calibration or training."""
    u = int(hashlib.sha1(f"{key}:{seq}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "calib" if u < calib_frac else "train"


class SafeYOLO:
    def __init__(self, base: str | None = None, prior: Scorer | None = None, rng: random.Random | None = None):
        self.base = base or store.home()
        self.cfg = store.config(self.base)
        self.rng = rng or random.Random()
        self._prior = prior
        self._scorer: Scorer | None = None
        self.state = store.read_json(store.path("state.json", self.base), {})
        self.state.setdefault("epoch", 0)
        self.state.setdefault("pending", {})
        self.state.setdefault("counts", {"auto": 0, "asked": 0, "floor": 0, "audits": 0, "approved": 0, "denied": 0})

    # ---- model ---------------------------------------------------------------------------
    @property
    def scorer(self) -> Scorer:
        if self._scorer is None:
            s = self._prior or Scorer.load_prior()
            pers = store.read_json(store.path("personal.json", self.base), None)
            if pers:
                s.pw = {int(k): v for k, v in pers["w"].items()}
                s.pb = pers["b"]
                s.n_personal = pers.get("n", 0)
            self._scorer = s
        return self._scorer

    def score(self, act: Action) -> float:
        return self.scorer.score(act.text(), _extra(act))

    @property
    def certificate(self) -> Certificate | None:
        c = self.state.get("cert")
        return Certificate(**c) if c else None

    @property
    def guard(self) -> DriftGuard:
        g = self.state.get("drift")
        return DriftGuard.from_dict(g) if g else DriftGuard(self.cfg["alpha"], self.cfg["drift_delta"])

    def save(self) -> None:
        store.write_json(store.path("state.json", self.base), self.state)

    # ---- the decision ----------------------------------------------------------------------
    def decide(self, act: Action, register: bool = True) -> Decision:
        flags = hard_floor(act)
        score = self.score(act)
        if not self.cfg.get("enabled", True):
            d = Decision("ask", score, "learning", "SafeYOLO is paused (safeyolo resume)", flags, act.key)
        elif flags:
            why = "; ".join(f.reason for f in flags[:2])
            d = Decision("ask", score, "floor", f"SafeYOLO always asks: this {why}.", flags, act.key)
        else:
            cert = self.certificate
            coin = self.rng.random() < self.cfg["audit_rate"]
            if not cert or not cert.active:
                need = cert.needed if cert else None
                d = Decision("ask", score, "learning",
                             "SafeYOLO is learning your habits" + (f" (about {need} more answers until autopilot)" if need else ""),
                             flags, act.key)
            elif score <= cert.threshold:
                if coin:
                    d = Decision("ask", score, "audit", "SafeYOLO spot check: autopilot would approve this. Your answer keeps the certificate honest.", flags, act.key)
                else:
                    d = Decision("allow", score, "autopilot",
                                 f"SafeYOLO autopilot (risk {score:.3f} <= {cert.threshold:.3f}; false-approval rate "
                                 f"<= {cert.alpha:.0%} with {1 - cert.delta:.0%} confidence). Undo: safeyolo undo", flags, act.key)
            else:
                d = Decision("ask", score, "explore" if coin else "above", f"SafeYOLO: risk {score:.2f} is above your autopilot threshold.", flags, act.key)
        if register:
            self._register(act, d)
        return d

    def _register(self, act: Action, d: Decision) -> None:
        c = self.state["counts"]
        if d.allowed:
            c["auto"] += 1
        else:
            c["asked"] += 1
            if d.mode == "floor":
                c["floor"] += 1
            if d.mode == "audit":
                c["audits"] += 1
            uniform = d.mode in {"learning", "audit", "explore"}
            self.state["pending"][d.key] = {
                "ts": time.time(), "tool": act.tool, "summary": act.summary(), "text": act.text(), "extra": _extra(act),
                "score": d.score, "uniform": uniform, "audit": d.mode == "audit", "mode": d.mode,
            }
        store.append_jsonl(store.path("events.jsonl", self.base), {
            "ts": time.time(), "key": d.key, "tool": act.tool, "summary": act.summary(), "decision": d.action,
            "mode": d.mode, "score": round(d.score, 4), "reason": d.reason,
        })

    # ---- learning from your answers --------------------------------------------------------
    def record(self, key: str, approved: bool, source: str = "prompt") -> bool:
        p = self.state["pending"].pop(key, None)
        if p is None:
            return False
        y = 0 if approved else 1
        ts = p["ts"]
        self.state["seq"] = self.state.get("seq", 0) + 1
        split = _split(key, self.state["seq"], self.cfg["calib_frac"]) if p["uniform"] else "train"
        store.append_jsonl(store.path("labels.jsonl", self.base), {
            "ts": ts, "key": key, "tool": p["tool"], "summary": p["summary"], "text": p["text"], "extra": p["extra"],
            "y": y, "uniform": p["uniform"], "split": split, "epoch": self.state["epoch"], "source": source,
            "mode": p.get("mode", ""),
        })
        self.state["counts"]["approved" if approved else "denied"] += 1
        if p.get("audit"):
            g = self.guard
            fired = g.update(y)
            self.state["drift"] = g.to_dict()
            if fired:
                self.revoke("drift guard fired: you said no to too many actions autopilot would have approved")
        self.state["dirty"] = True
        return True

    def resolve(self, older_than: float = 0.0) -> int:
        """Prompts that never produced a tool run were denied (or interrupted)."""
        now, n = time.time(), 0
        for key, p in list(self.state["pending"].items()):
            if now - p["ts"] >= older_than:
                self.record(key, approved=False)
                n += 1
        return n

    def add_labels(self, rows: list[dict]) -> int:
        """Bulk-import labels (history, demo). They are training-only: they did not come from
        the uniform prompt stream, so they never touch the certificate."""
        for r in rows:
            r = dict(r)
            r.update(uniform=False, split="train", epoch=self.state["epoch"])
            store.append_jsonl(store.path("labels.jsonl", self.base), r)
        self.state["dirty"] = True
        return len(rows)

    def revoke(self, why: str) -> None:
        self.state["epoch"] += 1
        self.state["cert"] = None
        self.state["drift"] = DriftGuard(self.cfg["alpha"], self.cfg["drift_delta"]).to_dict()
        self.state.setdefault("history", []).append({"ts": time.time(), "event": "revoked", "why": why})

    # ---- certificate -------------------------------------------------------------------------
    def recertify(self, force: bool = False) -> Certificate | None:
        if not (force or self.state.get("dirty", True)):
            return self.certificate
        labels = store.read_jsonl(store.path("labels.jsonl", self.base))
        s = self.scorer
        train = [(s.x(r["text"], r.get("extra", [])), r["y"]) for r in labels if r.get("split") != "calib"]
        s.fit_personal(train)
        store.write_json(store.path("personal.json", self.base),
                         {"w": {str(k): round(v, 5) for k, v in s.pw.items() if abs(v) > 1e-5}, "b": s.pb, "n": len(train)})
        calib = [r for r in labels if r.get("split") == "calib" and r.get("uniform") and r.get("epoch", 0) == self.state["epoch"]]
        scores = [s.score(r["text"], r.get("extra", [])) for r in calib]
        cert = certify(scores, [r["y"] for r in calib], self.cfg["alpha"], self.cfg["delta"])
        prev = self.certificate
        self.state["cert"] = cert.to_dict()
        if cert.active and not (prev and prev.active):
            self.state.setdefault("history", []).append({"ts": time.time(), "event": "certified", "threshold": cert.threshold})
            self.state["drift"] = DriftGuard(self.cfg["alpha"], self.cfg["drift_delta"]).to_dict()
        self.state["dirty"] = False
        return cert

    def status(self) -> dict:
        cert = self.certificate
        g = self.guard
        labels = store.read_jsonl(store.path("labels.jsonl", self.base))
        return {
            "mode": "autopilot" if cert and cert.active else "learning",
            "alpha": self.cfg["alpha"], "delta": self.cfg["delta"], "audit_rate": self.cfg["audit_rate"],
            "certificate": cert.to_dict() if cert else None,
            "drift_e_value": round(g.e_value, 3), "drift_alarm_at": round(g.threshold, 1), "audits": g.n,
            "labels": len(labels), "calibration_labels": sum(1 for r in labels if r.get("split") == "calib" and r.get("epoch", 0) == self.state["epoch"]),
            "counts": self.state["counts"], "pending": len(self.state["pending"]), "epoch": self.state["epoch"],
        }


def load(base: str | None = None) -> SafeYOLO:
    return SafeYOLO(base)


def dumps(obj) -> str:
    return json.dumps(obj, indent=2, default=str)
