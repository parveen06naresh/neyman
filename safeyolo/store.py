"""Local state under ~/.safeyolo (override with SAFEYOLO_HOME). Nothing leaves your machine.

  config.json      your dial: alpha, delta, audit rate
  labels.jsonl     every approve/deny SafeYOLO has learned from (append-only)
  state.json       certificate, drift guard, pending prompts, counters
  personal.json    your personal model weights (rebuilt from labels.jsonl)
  events.jsonl     decision log (what was auto-approved, what was asked, and why)
  snapshots/       shadow git repos used by `safeyolo undo`
"""
from __future__ import annotations

import contextlib
import json
import os
import tempfile
import time

try:
    import fcntl
except ImportError:  # Windows: best effort without locking
    fcntl = None

DEFAULT_CONFIG = {
    "alpha": 0.02,  # max false-approval rate you accept (2% = at most 1 in 50 auto-approvals)
    "delta": 0.1,  # the certificate holds with probability >= 90%
    "audit_rate": 0.10,  # share of actions still sent to you as spot checks (feeds the drift guard)
    "calib_frac": 0.6,  # share of spot-check labels reserved for calibration (never trained on)
    "drift_delta": 0.05,  # drift alarm false-alarm budget
    "enabled": True,
}


def home() -> str:
    h = os.environ.get("SAFEYOLO_HOME") or os.path.join(os.path.expanduser("~"), ".safeyolo")
    os.makedirs(h, exist_ok=True)
    return h


def path(name: str, base: str | None = None) -> str:
    return os.path.join(base or home(), name)


def read_json(p: str, default):
    try:
        with open(p) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def write_json(p: str, obj) -> None:
    d = os.path.dirname(p)
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".tmp-")
    with os.fdopen(fd, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
    os.replace(tmp, p)


def append_jsonl(p: str, obj) -> None:
    with open(p, "a") as f:
        f.write(json.dumps(obj, sort_keys=True) + "\n")


def read_jsonl(p: str) -> list[dict]:
    out = []
    try:
        with open(p) as f:
            for line in f:
                line = line.strip()
                if line:
                    with contextlib.suppress(json.JSONDecodeError):
                        out.append(json.loads(line))
    except FileNotFoundError:
        pass
    return out


@contextlib.contextmanager
def locked(base: str | None = None, timeout: float = 10.0):
    """Serialize state updates across concurrent hook processes."""
    p = path("lock", base)
    with open(p, "a+") as f:
        if fcntl is None:
            yield
            return
        t0 = time.time()
        while True:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.time() - t0 > timeout:
                    break  # never wedge the agent on a stuck lock
                time.sleep(0.01)
        try:
            yield
        finally:
            with contextlib.suppress(OSError):
                fcntl.flock(f, fcntl.LOCK_UN)


def config(base: str | None = None) -> dict:
    c = dict(DEFAULT_CONFIG)
    c.update(read_json(path("config.json", base), {}))
    return c


def save_config(c: dict, base: str | None = None) -> None:
    write_json(path("config.json", base), c)
