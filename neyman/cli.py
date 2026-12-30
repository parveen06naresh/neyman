"""neyman: certified autopilot for AI agents."""
from __future__ import annotations

import argparse
import json
import os
import sys

from . import __version__, store
from .actions import Action
from .engine import Neyman

B, D, R, G, Y, C, X = "\033[1m", "\033[2m", "\033[31m", "\033[32m", "\033[33m", "\033[36m", "\033[0m"
if not sys.stdout.isatty() or os.environ.get("NO_COLOR"):
    B = D = R = G = Y = C = X = ""


def _pct(x: float) -> str:
    return f"{x:.1%}" if x < 0.1 else f"{x:.0%}"


def cmd_install(a) -> int:
    from .claude import install
    sp = install(a.scope)
    ab = Neyman()
    ab.recertify(force=True)
    ab.save()
    print(f"{G}Neyman is on.{X} Hooks added to {sp}")
    print(f"  Dial: false-approval rate <= {_pct(ab.cfg['alpha'])} with {1 - ab.cfg['delta']:.0%} confidence  (change: neyman dial 1%)")
    print("  Neyman will watch your answers to Claude Code's prompts and switch on autopilot once it has earned it.")
    print(f"  Tip: {B}neyman learn{X} warms it up from your past Claude Code sessions.  {B}neyman status{X} shows progress.")
    return 0


def cmd_uninstall(a) -> int:
    from .claude import uninstall
    print(f"Removed Neyman hooks from {uninstall(a.scope)}. Your data stays in {store.home()} (delete it any time).")
    return 0


def cmd_status(a) -> int:
    ab = Neyman()
    ab.recertify()
    ab.save()
    s = ab.status()
    if a.json:
        print(json.dumps(s, indent=2))
        return 0
    c, cert = s["counts"], s["certificate"] or {}
    total = c["auto"] + c["asked"]
    print(f"{B}Neyman {__version__}{X}  dial: false approvals <= {_pct(s['alpha'])} at {1 - s['delta']:.0%} confidence")
    if s["mode"] == "autopilot":
        print(f"  {G}AUTOPILOT ON{X}  threshold {cert['threshold']:.3f}, handles ~{_pct(cert['approve_rate'])} of eligible actions")
        print(f"  evidence: {cert['k_selected']} no's in {cert['n_selected']} comparable answers -> true rate <= {_pct(cert['far_upper'])} (upper bound)")
    else:
        need = cert.get("needed")
        print(f"  {Y}LEARNING{X}  {s['calibration_labels']} calibration answers so far" + (f"; about {need} more needed" if need else ""))
    print(f"  so far: {c['auto']} auto-approved, {c['asked']} asked ({c['floor']} hard-floor, {c['audits']} spot checks), "
          f"{c['approved']} yes / {c['denied']} no" + (f"  -> {_pct(c['auto'] / total)} of prompts skipped" if total else ""))
    print(f"  drift guard: e-value {s['drift_e_value']} (alarm at {s['drift_alarm_at']}) over {s['audits']} spot checks")
    return 0


def cmd_dial(a) -> int:
    v = a.alpha.strip().rstrip("%")
    alpha = float(v) / (100 if a.alpha.strip().endswith("%") or float(v) >= 1 else 1)
    if not 0.001 <= alpha <= 0.5:
        print("alpha must be between 0.1% and 50%")
        return 2
    cfg = store.config()
    cfg["alpha"] = alpha
    if a.confidence:
        cfg["delta"] = 1 - float(a.confidence.rstrip("%")) / 100
    store.save_config(cfg)
    with store.locked():
        ab = Neyman()
        ab.state["drift"] = None
        cert = ab.recertify(force=True)
        ab.save()
    print(f"Dial set: at most {_pct(alpha)} of auto-approvals may be ones you'd refuse ({1 - cfg['delta']:.0%} confidence).")
    print("Autopilot ON." if cert and cert.active else f"Autopilot not yet earned at this dial (needs ~{cert.needed} more answers).")
    return 0


def cmd_explain(a) -> int:
    act = Action("Bash", {"command": a.command}) if not a.tool else Action(a.tool, json.loads(a.input or "{}"))
    ab = Neyman()
    d = ab.decide(act, register=False)
    color = G if d.allowed else (R if d.mode == "floor" else Y)
    print(f"{color}{B}{d.action.upper()}{X}  {act.summary()}")
    print(f"  risk score {d.score:.3f}   mode: {d.mode}")
    print(f"  {d.reason}")
    for f in d.flags:
        print(f"  {R}floor{X} [{f.category}] {f.reason}")
    return 0


def cmd_undo(a) -> int:
    from .snapshot import Snapshots
    snaps = Snapshots(os.environ.get("CLAUDE_PROJECT_DIR") or a.project or os.getcwd())
    if a.list:
        entries = [e for e in snaps.list() if e.get("kind") == "action"][-a.n:]
        for i, e in enumerate(reversed(entries), 1):
            print(f"  {i:>3}  {e['sha'][:8]}  {e['label']}")
        return 0
    try:
        r = snaps.restore(a.steps)
    except RuntimeError as e:
        print(f"{R}{e}{X}")
        return 1
    print(f"{G}Restored{X} the project to before: {r['restored_to']['label']}")
    print(f"  {len(r['files'])} file(s) changed back. Changed your mind? neyman undo again restores {r['undo_snapshot'][:8]}... "
          f"(it was saved first)")
    return 0


def cmd_log(a) -> int:
    for e in store.read_jsonl(store.path("events.jsonl"))[-a.n:]:
        tag = f"{G}auto{X}" if e["decision"] == "allow" else (f"{R}floor{X}" if e["mode"] == "floor" else f"{Y}ask {X}")
        print(f"  {tag}  {e['score']:.3f}  {e['summary']}")
    return 0


def cmd_learn(a) -> int:
    from .claude import history_labels
    rows = history_labels(a.path)
    if not rows:
        print("No Claude Code history found.")
        return 0
    with store.locked():
        ab = Neyman()
        ab.add_labels(rows)
        ab.recertify(force=True)
        ab.save()
    no = sum(r["y"] for r in rows)
    print(f"Learned from {len(rows)} past tool calls ({no} you rejected). These train your personal model only;")
    print("the certificate still needs fresh answers, because history is not a fair sample of what prompts.")
    return 0


def cmd_check(a) -> int:
    """Generic agents: JSON action on stdin -> decision JSON on stdout."""
    act = Action.from_dict(json.load(sys.stdin))
    with store.locked():
        ab = Neyman()
        d = ab.decide(act)
        ab.save()
    print(json.dumps({"decision": d.action, "key": d.key, "score": d.score, "mode": d.mode, "reason": d.reason,
                      "flags": [f.__dict__ for f in d.flags]}))
    return 0


def cmd_label(a) -> int:
    with store.locked():
        ab = Neyman()
        ok = ab.record(a.key, approved=a.answer in {"yes", "approve", "y", "1"})
        ab.save()
    print("recorded" if ok else "unknown key (already recorded?)")
    return 0 if ok else 1


def cmd_pause(a, on: bool) -> int:
    cfg = store.config()
    cfg["enabled"] = on
    store.save_config(cfg)
    print("Neyman autopilot resumed." if on else "Neyman paused: every prompt goes to you; hard floor and undo still work.")
    return 0


def cmd_demo(a) -> int:
    from .demo import run
    return run(fast=a.fast, n=a.n, alpha=a.alpha)


def cmd_serve(a) -> int:
    from .serve import serve
    return serve(a.host, a.port, a.workers)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="neyman", description="Certified autopilot for AI agents.")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd")
    s = sub.add_parser("install", help="add Neyman to Claude Code")
    s.add_argument("--scope", choices=["user", "project", "local"], default="user")
    s = sub.add_parser("uninstall", help="remove Neyman hooks")
    s.add_argument("--scope", choices=["user", "project", "local"], default="user")
    s = sub.add_parser("status", help="certificate, autopilot state and counters")
    s.add_argument("--json", action="store_true")
    s = sub.add_parser("dial", help="set your max false-approval rate, e.g. neyman dial 1%%")
    s.add_argument("alpha")
    s.add_argument("--confidence", help="e.g. 95%%")
    s = sub.add_parser("explain", help="what would Neyman do with this command?")
    s.add_argument("command", nargs="?", default="")
    s.add_argument("--tool")
    s.add_argument("--input")
    s = sub.add_parser("undo", help="restore files to before the agent's last action(s)")
    s.add_argument("steps", nargs="?", type=int, default=1)
    s.add_argument("--list", action="store_true")
    s.add_argument("-n", type=int, default=20)
    s.add_argument("--project")
    s = sub.add_parser("log", help="recent decisions")
    s.add_argument("-n", type=int, default=25)
    s = sub.add_parser("learn", help="warm up from your past Claude Code sessions")
    s.add_argument("--path")
    sub.add_parser("check", help="generic agents: decide on a JSON action from stdin")
    s = sub.add_parser("label", help="generic agents: report your answer for a key")
    s.add_argument("key")
    s.add_argument("answer", choices=["yes", "no", "approve", "deny", "y", "n", "1", "0"])
    sub.add_parser("pause", help="send every prompt to you")
    sub.add_parser("resume", help="re-enable autopilot")
    s = sub.add_parser("demo", help="20-second replay on real human-labeled agent actions")
    s.add_argument("--fast", action="store_true")
    s.add_argument("-n", type=int, default=1500)
    s.add_argument("--alpha", type=float, default=0.05)
    s = sub.add_parser("serve", help="HTTP service for many agents, one certificate per person or project")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8377)
    s.add_argument("--workers", type=int, default=1)
    sub.add_parser("hook", help="(internal) Claude Code hook entry point")
    a = p.parse_args(argv)
    if a.cmd == "hook":
        from .claude import main_hook
        return main_hook()
    table = {"install": cmd_install, "uninstall": cmd_uninstall, "status": cmd_status, "dial": cmd_dial,
             "explain": cmd_explain, "undo": cmd_undo, "log": cmd_log, "learn": cmd_learn, "check": cmd_check,
             "label": cmd_label, "demo": cmd_demo, "serve": cmd_serve, "pause": lambda a: cmd_pause(a, False), "resume": lambda a: cmd_pause(a, True)}
    if a.cmd not in table:
        p.print_help()
        return 0
    return table[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
