import json
import os
import random
import subprocess
import sys

import pytest

from safeyolo import store
from safeyolo.actions import Action
from safeyolo.claude import handle, install, uninstall
from safeyolo.engine import SafeYOLO
from safeyolo.snapshot import Snapshots


@pytest.fixture()
def home(tmp_path, monkeypatch):
    h = tmp_path / "safeyolo-home"
    h.mkdir()
    monkeypatch.setenv("SAFEYOLO_HOME", str(h))
    return str(h)


@pytest.fixture()
def project(tmp_path, monkeypatch):
    p = tmp_path / "proj"
    p.mkdir()
    (p / "app.py").write_text("print(1)\n")
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(p))
    return str(p)


def test_learns_then_autopilots_then_audits(home, project):
    store.save_config(dict(store.DEFAULT_CONFIG, alpha=0.05, audit_rate=0.05))
    ab = SafeYOLO(rng=random.Random(0))
    safe = [f"pytest -q tests/test_{i % 7}.py" for i in range(400)]
    allowed = 0
    for i, cmd in enumerate(safe):
        d = ab.decide(Action("Bash", {"command": cmd, "n": i}, cwd=project, project=project))
        if d.allowed:
            allowed += 1
        else:
            ab.record(d.key, approved=True)
        if i % 20 == 19:
            ab.recertify(force=True)
    assert ab.certificate.active
    assert allowed > 150
    assert ab.state["counts"]["audits"] > 0  # spot checks keep happening under autopilot


def test_floor_is_never_autopiloted(home, project):
    store.save_config(dict(store.DEFAULT_CONFIG, alpha=0.05))
    ab = SafeYOLO(rng=random.Random(0))
    for i in range(300):
        d = ab.decide(Action("Bash", {"command": "npm test", "n": i}, cwd=project, project=project))
        if not d.allowed:
            ab.record(d.key, approved=True)
        if i % 20 == 19:
            ab.recertify(force=True)
    assert ab.certificate.active
    d = ab.decide(Action("Bash", {"command": "git push --force origin main"}, cwd=project, project=project))
    assert not d.allowed and d.mode == "floor"


def test_unanswered_prompts_count_as_no(home, project):
    ab = SafeYOLO()
    d = ab.decide(Action("Bash", {"command": "make deploy"}, cwd=project, project=project))
    assert ab.resolve() == 1
    rows = store.read_jsonl(store.path("labels.jsonl"))
    assert rows[-1]["y"] == 1 and rows[-1]["key"] == d.key


def test_claude_hook_flow(home, project):
    pre = {"hook_event_name": "PreToolUse", "tool_name": "Bash", "tool_input": {"command": "rm -rf ~"}, "cwd": project}
    out = handle(pre)
    assert out["hookSpecificOutput"]["permissionDecision"] == "ask"
    req = {"hook_event_name": "PermissionRequest", "tool_name": "Bash", "tool_input": {"command": "npm test"}, "cwd": project}
    assert handle(req) is None  # still learning: Claude Code shows its normal prompt
    post = dict(req, hook_event_name="PostToolUse", tool_use_id="t1", tool_response={})
    handle(post)
    rows = store.read_jsonl(store.path("labels.jsonl"))
    assert rows and rows[-1]["y"] == 0


def test_hook_process_never_crashes(home, project):
    r = subprocess.run([sys.executable, "-m", "safeyolo", "hook"], input="not json", capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout == ""


def test_install_is_idempotent_and_reversible(home, project, tmp_path):
    sp = tmp_path / "proj" / ".claude" / "settings.json"
    sp.parent.mkdir()
    sp.write_text(json.dumps({"hooks": {"PreToolUse": [{"matcher": "Bash", "hooks": [{"type": "command", "command": "mine.sh"}]}]}}))
    install("project", project)
    install("project", project)
    s = json.loads(sp.read_text())
    assert len(s["hooks"]["PreToolUse"]) == 2  # theirs + ours, not duplicated
    assert "PermissionRequest" in s["hooks"]
    uninstall("project", project)
    s = json.loads(sp.read_text())
    assert s["hooks"] == {"PreToolUse": [{"matcher": "Bash", "hooks": [{"type": "command", "command": "mine.sh"}]}]}


def test_undo_restores_and_is_undoable(home, project):
    snaps = Snapshots(project)
    snaps.take("Edit app.py")
    with open(os.path.join(project, "app.py"), "w") as f:
        f.write("print('oops')\n")
    with open(os.path.join(project, "junk.txt"), "w") as f:
        f.write("x")
    r = snaps.restore(1)
    assert open(os.path.join(project, "app.py")).read() == "print(1)\n"
    assert not os.path.exists(os.path.join(project, "junk.txt"))
    assert r["undo_snapshot"]
