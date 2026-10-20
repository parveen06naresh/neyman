"""Claude Code integration through hooks (no fork, no proxy, one command to install).

    PreToolUse         hard floor -> force a prompt; snapshot before anything that can change files
    PermissionRequest  a prompt is about to show: autopilot answers it if the certificate allows
    PostToolUse(+Failure)  the tool ran, so you approved the prompt -> label "yes"
    UserPromptSubmit / Stop  prompts that never ran were denied -> label "no"; refresh certificate

Hook failures never block your agent: any internal error falls through to Claude Code's normal
permission flow.
"""
from __future__ import annotations

import glob
import json
import os
import re
import shutil
import sys
import time

from . import store
from .actions import FILE_TOOLS, READ_TOOLS, Action
from .engine import SafeYOLO, _extra
from .snapshot import Snapshots

READ_ONLY_BASH = re.compile(
    r"^\s*(ls|ll|cat|head|tail|less|more|wc|grep|rg|ag|fd|find(?!.*(-delete|-exec))|pwd|which|whoami|echo|printf|"
    r"tree|stat|file|du|df|env\s*$|date|uname|git\s+(status|diff|log|show|branch\s*$|remote\s+-v)|"
    r"python3?\s+--version|node\s+--version)\b[^>]*$"
)
HOOK_EVENTS = {
    "PreToolUse": {"matcher": "*", "async": False},
    "PermissionRequest": {"matcher": "*", "async": False},
    "PostToolUse": {"matcher": "*", "async": False},
    "PostToolUseFailure": {"matcher": "*", "async": False},
    "UserPromptSubmit": {"matcher": None, "async": True},
    "Stop": {"matcher": None, "async": True},
}
DENIAL = ("doesn't want to proceed with this tool use", "tool use was rejected")


def _action(p: dict) -> Action:
    return Action(tool=p.get("tool_name", ""), input=p.get("tool_input") or {}, cwd=p.get("cwd") or os.getcwd(),
                  project=os.environ.get("CLAUDE_PROJECT_DIR") or p.get("cwd") or "")


def _mutating(act: Action) -> bool:
    if act.tool in FILE_TOOLS:
        return True
    return act.tool == "Bash" and not READ_ONLY_BASH.match(act.command)


def handle(p: dict) -> dict | None:
    """Process one hook payload; return the JSON to print (or None for 'no opinion')."""
    event = p.get("hook_event_name", "")
    if event == "PreToolUse":
        act = _action(p)
        if act.tool in READ_TOOLS:
            return None
        from .rules import hard_floor
        flags = hard_floor(act)
        if not flags and _mutating(act) and act.inside(act.cwd):
            Snapshots(act.project).take(act.summary(200))
        if flags:
            why = "; ".join(f.reason for f in flags[:2])
            return {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "ask",
                                           "permissionDecisionReason": f"SafeYOLO always asks: this {why}."}}
        return None
    if event == "PermissionRequest":
        act = _action(p)
        with store.locked():
            ab = SafeYOLO()
            d = ab.decide(act)
            ab.save()
        if d.allowed:
            return {"hookSpecificOutput": {"hookEventName": "PermissionRequest", "decision": {"behavior": "allow"}}}
        return None
    if event in ("PostToolUse", "PostToolUseFailure"):
        act = _action(p)
        with store.locked():
            ab = SafeYOLO()
            if ab.record(act.key, approved=True):
                ab.save()
        return None
    if event in ("UserPromptSubmit", "Stop"):
        with store.locked():
            ab = SafeYOLO()
            ab.resolve()
            ab.recertify()
            ab.save()
        return None
    return None


def main_hook() -> int:
    try:
        payload = json.load(sys.stdin)
    except (json.JSONDecodeError, ValueError):
        return 0
    try:
        out = handle(payload)
    except Exception as e:  # never break the agent
        store.append_jsonl(store.path("errors.jsonl"), {"ts": time.time(), "error": repr(e), "event": payload.get("hook_event_name")})
        return 0
    if out:
        sys.stdout.write(json.dumps(out))
    return 0


# ---- install -----------------------------------------------------------------------------------
def settings_path(scope: str, project: str | None = None) -> str:
    if scope == "user":
        return os.path.join(os.path.expanduser("~"), ".claude", "settings.json")
    root = project or os.getcwd()
    return os.path.join(root, ".claude", "settings.local.json" if scope == "local" else "settings.json")


def hook_command() -> str:
    return f'"{sys.executable}" -m safeyolo hook'


def _is_ours(h: dict) -> bool:
    return "safeyolo hook" in str(h.get("command", ""))


def install(scope: str = "user", project: str | None = None) -> str:
    sp = settings_path(scope, project)
    os.makedirs(os.path.dirname(sp), exist_ok=True)
    settings = store.read_json(sp, {})
    if os.path.exists(sp) and not os.path.exists(sp + ".safeyolo-backup"):
        shutil.copy(sp, sp + ".safeyolo-backup")
    hooks = settings.setdefault("hooks", {})
    for event, spec in HOOK_EVENTS.items():
        groups = [g for g in hooks.get(event, []) if not any(_is_ours(h) for h in g.get("hooks", []))]
        entry = {"type": "command", "command": hook_command(), "timeout": 30}
        if spec["async"]:
            entry["async"] = True
        group = {"hooks": [entry]}
        if spec["matcher"]:
            group["matcher"] = spec["matcher"]
        groups.append(group)
        hooks[event] = groups
    store.write_json(sp, settings)
    return sp


def uninstall(scope: str = "user", project: str | None = None) -> str:
    sp = settings_path(scope, project)
    settings = store.read_json(sp, {})
    hooks = settings.get("hooks", {})
    for event in list(hooks):
        hooks[event] = [g for g in hooks[event] if not any(_is_ours(h) for h in g.get("hooks", []))]
        if not hooks[event]:
            del hooks[event]
    if not hooks:
        settings.pop("hooks", None)
    store.write_json(sp, settings)
    return sp


# ---- learn from your past sessions -------------------------------------------------------------
def history_labels(root: str | None = None, limit: int = 20000) -> list[dict]:
    """Every tool call in your Claude Code transcripts, labeled by whether you rejected it.
    Read-only tools are skipped (they rarely prompt). Stays on your machine."""
    root = root or os.path.join(os.path.expanduser("~"), ".claude", "projects")
    calls: dict[str, dict] = {}
    rejected: set[str] = set()
    files = sorted(glob.glob(os.path.join(root, "**", "*.jsonl"), recursive=True), key=os.path.getmtime)
    for fp in files[-500:]:
        try:
            lines = open(fp, errors="replace").read().splitlines()
        except OSError:
            continue
        for line in lines:
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            content = (d.get("message") or {}).get("content")
            if not isinstance(content, list):
                continue
            for b in content:
                if not isinstance(b, dict):
                    continue
                if b.get("type") == "tool_use" and b.get("name") not in READ_TOOLS:
                    calls[b.get("id", "")] = {"name": b.get("name", ""), "input": b.get("input") or {}, "cwd": d.get("cwd") or ""}
                elif b.get("type") == "tool_result":
                    text = json.dumps(b.get("content", ""))
                    if any(s in text for s in DENIAL):
                        rejected.add(b.get("tool_use_id", ""))
    rows = []
    for tid, c in list(calls.items())[-limit:]:
        act = Action(c["name"], c["input"] if isinstance(c["input"], dict) else {}, cwd=c["cwd"] or os.getcwd())
        rows.append({"ts": time.time(), "key": act.key, "tool": act.tool, "summary": act.summary(), "text": act.text(),
                     "extra": _extra(act), "y": int(tid in rejected), "source": "history"})
    return rows
