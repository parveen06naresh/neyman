"""Undo for agents: a shadow git repository per project.

Before every action that can change files, SafeYOLO commits the project's working tree into a
separate git directory under ~/.safeyolo/snapshots/ (your own .git is never touched, and your
.gitignore is respected). `safeyolo undo` puts the files back exactly as they were before the
agent's last N actions, and saves the current state first, so an undo can itself be undone.
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import time

from . import store

DEFAULT_EXCLUDES = """\
node_modules/
.venv/
venv/
env/
__pycache__/
*.pyc
.mypy_cache/
.pytest_cache/
.ruff_cache/
.next/
.nuxt/
dist/
build/
target/
.gradle/
.terraform/
.DS_Store
*.log
"""
MAX_FILE_MB = 20


class Snapshots:
    def __init__(self, project: str, base: str | None = None):
        self.project = os.path.abspath(project)
        tag = hashlib.sha1(self.project.encode()).hexdigest()[:12]
        root = os.path.join(base or store.home(), "snapshots")
        os.makedirs(root, exist_ok=True)
        self.git_dir = os.path.join(root, f"{tag}.git")
        self.log = os.path.join(root, f"{tag}.jsonl")

    def _git(self, *args: str, timeout: float = 30, check: bool = True) -> str:
        env = dict(os.environ, GIT_DIR=self.git_dir, GIT_WORK_TREE=self.project,
                   GIT_AUTHOR_NAME="safeyolo", GIT_AUTHOR_EMAIL="safeyolo@localhost",
                   GIT_COMMITTER_NAME="safeyolo", GIT_COMMITTER_EMAIL="safeyolo@localhost")
        env.pop("GIT_INDEX_FILE", None)
        r = subprocess.run(["git", "-c", "core.autocrlf=false", "-c", "core.safecrlf=false", "-c", "gc.auto=0", *args],
                           cwd=self.project, env=env, capture_output=True, text=True, timeout=timeout)
        if check and r.returncode != 0:
            raise RuntimeError(f"git {' '.join(args)}: {r.stderr.strip()}")
        return r.stdout.strip()

    def _code(self, *args: str) -> int:
        try:
            self._git(*args)
            return 0
        except RuntimeError:
            return 1

    def _ensure(self) -> None:
        if os.path.isdir(self.git_dir):
            return
        self._git("init", "-q")
        os.makedirs(os.path.join(self.git_dir, "info"), exist_ok=True)
        with open(os.path.join(self.git_dir, "info", "exclude"), "w") as f:
            f.write(DEFAULT_EXCLUDES)

    def take(self, label: str, kind: str = "action") -> str | None:
        """Snapshot the project. Returns the commit id (or None if git is unavailable)."""
        try:
            self._ensure()
            self._git("add", "-A", "--ignore-errors", ".", check=False)
            big = [p for p in self._git("diff", "--cached", "--name-only", check=False).splitlines()
                   if os.path.isfile(os.path.join(self.project, p)) and os.path.getsize(os.path.join(self.project, p)) > MAX_FILE_MB << 20]
            if big:
                self._git("reset", "-q", "--", *big, check=False)
            has_head = bool(self._git("rev-parse", "--verify", "-q", "HEAD", check=False))
            if not has_head or self._code("diff", "--cached", "--quiet") != 0:
                self._git("commit", "-q", "--no-verify", "--allow-empty", "-m", label[:200])
            sha = self._git("rev-parse", "HEAD")
        except (OSError, RuntimeError, subprocess.TimeoutExpired):
            return None
        store.append_jsonl(self.log, {"ts": time.time(), "sha": sha, "label": label[:200], "kind": kind})
        return sha

    def list(self) -> list[dict]:
        return [e for e in store.read_jsonl(self.log)]

    def restore(self, steps: int = 1) -> dict:
        """Put the files back as they were before the agent's last `steps` actions."""
        entries = [e for e in self.list() if e.get("kind") == "action"]
        if not entries:
            raise RuntimeError("no snapshots for this project yet")
        steps = max(1, min(steps, len(entries)))
        target = entries[-steps]
        current = self.take(f"before undo of {steps} action(s)", kind="undo")
        if current is None:
            raise RuntimeError("could not snapshot the current state; refusing to undo")
        added = [p for p in self._git("diff", "--name-only", "--diff-filter=A", target["sha"], current).splitlines() if p]
        for p in added:
            fp = os.path.join(self.project, p)
            if os.path.isfile(fp) or os.path.islink(fp):
                os.remove(fp)
        self._git("checkout", "-q", target["sha"], "--", ".")
        self._git("reset", "-q", current, check=False)  # keep HEAD at the latest state
        changed = self._git("diff", "--name-only", current, target["sha"]).splitlines()
        return {"restored_to": target, "files": changed, "undo_snapshot": current}
