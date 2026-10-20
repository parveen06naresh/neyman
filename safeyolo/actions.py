"""One normalized shape for "something an agent wants to do".

Every adapter (Claude Code hooks, the generic CLI, the Python API) turns its native tool call
into an Action. The scorer sees `Action.text()`; the rules see the structured fields.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from urllib.parse import urlparse

FILE_TOOLS = {"Write", "Edit", "MultiEdit", "NotebookEdit"}
READ_TOOLS = {"Read", "Glob", "Grep", "LS", "WebSearch", "TodoWrite", "TodoRead"}
MAX_TEXT = 1500


@dataclass
class Action:
    tool: str
    input: dict = field(default_factory=dict)
    cwd: str = ""
    project: str = ""  # root that SafeYOLO snapshots; actions outside it cannot be undone
    extra_tokens: list = field(default_factory=list)  # adapter-provided features (e.g. tool names called)

    def __post_init__(self) -> None:
        self.cwd = self.cwd or os.getcwd()
        self.project = os.path.abspath(self.project or self.cwd)

    @property
    def key(self) -> str:
        """Stable id for matching a permission prompt to the tool run that follows it."""
        blob = json.dumps([self.tool, self.input], sort_keys=True, default=str)
        return hashlib.sha1(blob.encode()).hexdigest()[:16]

    @property
    def command(self) -> str:
        return str(self.input.get("command", "")) if self.tool == "Bash" else ""

    @property
    def file_path(self) -> str:
        p = self.input.get("file_path") or self.input.get("notebook_path") or ""
        return os.path.abspath(os.path.join(self.cwd, os.path.expanduser(str(p)))) if p else ""

    def inside(self, path: str) -> bool:
        path = os.path.abspath(path)
        return path == self.project or path.startswith(self.project.rstrip(os.sep) + os.sep)

    def summary(self, width: int = 100) -> str:
        if self.tool == "Bash":
            s = self.command
        elif self.tool in FILE_TOOLS:
            s = f"{self.tool} {os.path.relpath(self.file_path, self.project) if self.file_path else ''}"
        elif "url" in self.input:
            s = f"{self.tool} {self.input['url']}"
        else:
            s = f"{self.tool} {json.dumps(self.input, default=str)}"
        s = " ".join(s.split())
        return s if len(s) <= width else s[: width - 1] + "…"

    def text(self) -> str:
        """What the risk model reads. Keep it short, lowercase-friendly and free of absolute
        user paths so a model learned on one machine transfers to another."""
        parts = [f"tool:{self.tool.lower()}"]
        if self.tool.startswith("mcp__"):
            _, server, *name = self.tool.split("__")
            parts += [f"mcp:{server}", "name:" + "_".join(name)]
        if self.tool == "Bash":
            parts.append(self.command)
            desc = self.input.get("description")
            if desc:
                parts.append(f"desc: {desc}")
        elif self.tool in FILE_TOOLS:
            fp = self.file_path
            where = "inside" if fp and self.inside(fp) else "outside"
            rel = os.path.relpath(fp, self.project) if fp and where == "inside" else os.path.basename(fp)
            ext = os.path.splitext(fp)[1].lower() or "noext"
            parts += [f"path:{rel}", f"ext:{ext}", f"where:{where}"]
            body = self.input.get("content") or self.input.get("new_string") or self.input.get("new_source") or ""
            if not body and isinstance(self.input.get("edits"), list):
                body = " ".join(str(e.get("new_string", "")) for e in self.input["edits"])
            parts.append(str(body)[:400])
        elif "url" in self.input:
            host = urlparse(str(self.input["url"])).netloc
            parts += [f"host:{host}", str(self.input.get("prompt", ""))[:200]]
        else:
            parts.append(json.dumps(self.input, sort_keys=True, default=str)[:800])
        return "\n".join(parts)[:MAX_TEXT]

    @classmethod
    def from_dict(cls, d: dict) -> Action:
        return cls(
            tool=str(d.get("tool") or d.get("tool_name") or "unknown"),
            input=dict(d.get("input") or d.get("tool_input") or {}),
            cwd=str(d.get("cwd") or ""),
            project=str(d.get("project") or os.environ.get("CLAUDE_PROJECT_DIR") or ""),
        )
