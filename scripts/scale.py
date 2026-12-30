"""Load-test `neyman serve` and check that no decision or answer is lost.

    python scripts/scale.py            # writes results/scale.json (~3 minutes)

The load generator and the server share this machine, so these numbers are a floor. Actions are
ASSEBench-security records labeled by humans, resampled to a 7% risky mix. Every tenant starts cold.
"""
from __future__ import annotations

import argparse
import http.client
import json
import multiprocessing as mp
import os
import platform
import random
import shutil
import socket
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from neyman import store  # noqa: E402
from neyman.datasets import load_demo  # noqa: E402


def client(port, seed, tenants, seconds, q) -> None:
    """One closed-loop agent host: decide, and answer the prompt when asked."""
    rng = random.Random(seed)
    recs = load_demo()
    safe, bad = [r for r in recs if r["y"] == 0], [r for r in recs if r["y"] == 1]
    pool = safe + random.Random(7).sample(bad, round(0.07 * len(safe) / 0.93))
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    conn.connect()
    conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def post(path, body):
        t = time.perf_counter()
        conn.request("POST", path, json.dumps(body))
        r = conn.getresponse()
        out = json.loads(r.read())
        return r.status, out, (time.perf_counter() - t) * 1000

    dec, lab, auto, wrong, errors, i = [], [], 0, 0, 0, 0
    end = time.time() + seconds
    while time.time() < end:
        i += 1
        t, r = rng.choice(tenants), rng.choice(pool)
        code, d, ms = post(f"/v1/{t}/decide", {"tool": "agent_step", "input": {"record": r["text"], "i": f"{seed}-{i}"}})
        dec.append(ms)
        if code != 200:
            errors += 1
        elif d["decision"] == "allow":
            auto += 1
            wrong += r["y"]
        else:
            code, d, ms = post(f"/v1/{t}/label", {"key": d["key"], "approved": r["y"] == 0})
            lab.append(ms)
            errors += code != 200 or not d.get("recorded")
    q.put((dec, lab, auto, wrong, errors))


def run(workers, clients, n_tenants, seconds) -> dict:
    home = tempfile.mkdtemp(prefix="neyman-scale-")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    srv = subprocess.Popen([sys.executable, "-m", "neyman", "serve", "--workers", str(workers), "--port", str(port)],
                           env=dict(os.environ, NEYMAN_HOME=home, PYTHONPATH=ROOT), stdout=subprocess.DEVNULL)
    try:
        time.sleep(2.5)
        tenants = [f"t{i}" for i in range(n_tenants)]
        q = mp.Queue()
        ps = [mp.Process(target=client, args=(port, k, tenants, seconds, q)) for k in range(clients)]
        t0 = time.time()
        [p.start() for p in ps]
        res = [q.get() for _ in ps]
        [p.join() for p in ps]
        wall = time.time() - t0
        dec, lab = np.concatenate([r[0] for r in res]), np.concatenate([r[1] for r in res])
        auto, wrong, errors = (sum(r[k] for r in res) for k in (2, 3, 4))
        # Audit the state on disk against what the clients saw.
        disk = {"auto": 0, "asked": 0, "labels": 0, "events": 0}
        root = os.path.join(home, "tenants")
        for t in os.listdir(root):
            c = store.read_json(os.path.join(root, t, "state.json"), {})["counts"]
            disk["auto"] += c["auto"]
            disk["asked"] += c["asked"]
            disk["labels"] += len(store.read_jsonl(os.path.join(root, t, "labels.jsonl")))
            disk["events"] += len(store.read_jsonl(os.path.join(root, t, "events.jsonl")))
        lost = abs(disk["events"] - len(dec)) + abs(disk["auto"] - auto) + abs(disk["labels"] - len(lab))
        out = {"workers": workers, "clients": clients, "tenants": len(os.listdir(root)), "seconds": round(wall, 1),
               "decisions": len(dec), "answers": len(lab), "decisions_per_s": round(len(dec) / wall, 1),
               "requests_per_s": round((len(dec) + len(lab)) / wall, 1),
               "decide_ms": {f"p{p}": round(float(np.percentile(dec, p)), 2) for p in (50, 95, 99)},
               "label_ms": {f"p{p}": round(float(np.percentile(lab, p)), 2) for p in (50, 95, 99)},
               "auto_approved": auto, "wrong_auto": wrong, "errors": errors, "lost_updates": lost}
        print(json.dumps(out), flush=True)
        return out
    finally:
        srv.terminate()
        srv.wait(20)
        shutil.rmtree(home, ignore_errors=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "scale.json"))
    a = ap.parse_args()
    runs = [run(w, 8, 1000, a.seconds) for w in (1, 2, 4)]
    runs += [run(4, c, 1000, a.seconds) for c in (1, 32)]
    runs += [run(4, 8, 1, a.seconds)]  # worst case: every request fights for the same tenant
    json.dump({"machine": {"cpus": os.cpu_count(), "python": platform.python_version(), "os": platform.system(),
                           "note": "load generator and server share the machine"}, "runs": runs}, open(a.out, "w"), indent=1)
