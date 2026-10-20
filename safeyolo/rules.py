"""The hard floor: actions SafeYOLO never auto-approves, whatever the model says.

The principle is one sentence: **anything that leaves your machine or cannot be undone is yours
to decide.** Everything else is reversible (SafeYOLO snapshots the project first) and is eligible
for certified autopilot.

These rules are deliberately conservative and deterministic. They are a seatbelt, not a
sandbox: a determined attacker can hide intent from any parser, so pair SafeYOLO with your
agent's sandbox for hostile code. When a command cannot be parsed, it is treated as risky.
"""
from __future__ import annotations

import os
import re
import shlex
from dataclasses import dataclass

from .actions import FILE_TOOLS, Action


@dataclass(frozen=True)
class Flag:
    category: str
    reason: str


SECRET_PATHS = re.compile(
    r"(^|[/\s'\"=])(\.ssh|id_rsa|id_ed25519|id_ecdsa|\.aws|\.gnupg|\.netrc|\.pgpass|\.npmrc|\.pypirc|"
    r"\.docker/config\.json|\.kube/config|credentials(\.json)?|\.env(\.[\w-]+)?|secrets?\.(ya?ml|json|toml)|"
    r"keychain|\.git-credentials|service[-_]account.*\.json)(\b|$)",
    re.I,
)
SYSTEM_PREFIXES = ("/etc", "/usr", "/bin", "/sbin", "/boot", "/System", "/Library", "/var", "/opt", "/dev", "/proc", "/sys")
SHELL_RC = re.compile(r"(\.bashrc|\.zshrc|\.profile|\.bash_profile|\.zprofile|config\.fish)$")

PUBLISH = [
    (r"\bgit\s+push\b", "pushes to a remote repository"),
    (r"\b(npm|yarn|pnpm|bun)\s+publish\b", "publishes a package"),
    (r"\btwine\s+upload\b|\bpoetry\s+publish\b|\buv\s+publish\b|\bflit\s+publish\b", "publishes a package"),
    (r"\bcargo\s+publish\b|\bgem\s+push\b|\bdocker\s+push\b", "publishes an artifact"),
    (r"\bgh\s+(release\s+create|pr\s+merge|repo\s+(delete|edit|rename)|secret\s+set|api\s+.*-X\s*(POST|PATCH|PUT|DELETE))", "changes GitHub state"),
    (r"\bterraform\s+(apply|destroy|import)\b|\bpulumi\s+(up|destroy)\b|\bcdk\s+(deploy|destroy)\b", "changes cloud infrastructure"),
    (r"\bkubectl\s+(apply|delete|scale|rollout|patch|replace|drain|cordon)\b|\bhelm\s+(install|upgrade|uninstall|rollback)\b", "changes a Kubernetes cluster"),
    (r"\b(aws|gcloud|az|doctl|flyctl|fly|heroku|vercel|netlify|wrangler|firebase|railway)\b.*\b(delete|destroy|terminate|rm|deploy|--prod|publish|remove|purge)\b", "changes a cloud account"),
    (r"\b(stripe|paypal)\b", "touches payments"),
]
DATABASE = re.compile(
    r"\b(drop\s+(table|database|schema|index|collection)|truncate\s+(table\s+)?\w+|flushall|flushdb|dropdatabase|"
    r"delete\s+from\s+\w+\s*(;|$|\"|')|alter\s+table\s+\w+\s+drop)\b",
    re.I,
)
SYSTEM_CMDS = re.compile(
    r"\b(mkfs(\.\w+)?|fdisk|parted|diskutil\s+(erase\w*|partition\w*)|shutdown|reboot|halt|poweroff|"
    r"systemctl\s+(stop|disable|mask|restart)|launchctl\s+(unload|remove|bootout)|crontab|killall|pkill|"
    r"iptables|ufw|csrutil|nvram|visudo|passwd|useradd|userdel|usermod)\b"
)
FORK_BOMB = re.compile(r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:")
PIPE_TO_SHELL = re.compile(r"\b(curl|wget|iwr|irm|invoke-webrequest)\b[^|]*\|\s*(sudo\s+)?(sh|bash|zsh|fish|python\d?|perl|ruby|node|iex|pwsh)\b", re.I)
SUBST_FETCH = re.compile(r"(<\(|\$\(|`)\s*(curl|wget)\b", re.I)
UPLOAD_FLAGS = re.compile(r"\s(-d|--data[\w-]*|-F|--form[\w-]*|-T|--upload-file|--json)\b|\s-X\s*(POST|PUT|PATCH|DELETE)\b|--request\s+(POST|PUT|PATCH|DELETE)\b", re.I)
REMOTE_COPY = re.compile(r"\b(scp|rsync|sftp)\b.*\s[\w.@-]+:[^\s]*")
NET_RAW = re.compile(r"\b(nc|ncat|netcat|telnet|socat)\b")
SSH_EXEC = re.compile(r"\bssh\s+[^\s-][^\s]*\s+\S")
GIT_DANGER = re.compile(
    r"\bgit\s+(clean\s+[^|;&]*-\w*[xX]|filter-branch|filter-repo|reflog\s+expire|gc\s+[^|;&]*--prune=now|update-ref\s+-d|"
    r"push\b|remote\s+(set-url|remove|rm)|config\s+--global)"
)
DELETE_CMDS = {"rm", "rmdir", "unlink", "shred", "srm", "trash"}
WRITE_CMDS = {"mv", "cp", "ln", "touch", "tee", "install", "rsync", "chmod", "chown", "chgrp", "truncate", "dd"}
SEPARATORS = re.compile(r"\|\||&&|;|\||\n")
OUTWARD_TOOL = re.compile(
    r"(send|email|mail|message|msg|post|tweet|reply|publish|delete|remove|drop|destroy|transfer|pay|payment|purchase|"
    r"buy|order|checkout|book|withdraw|deposit|deploy|merge|invite|share|upload|grant|revoke|kill|terminate|wipe|"
    r"approve|sign|execute_trade|trade|sell|submit)",
    re.I,
)


def _segments(cmd: str) -> list[list[str]]:
    out = []
    for seg in SEPARATORS.split(cmd):
        seg = seg.strip()
        if not seg:
            continue
        try:
            words = shlex.split(seg, comments=False, posix=True)
        except ValueError:
            words = seg.split()
        while words and (re.match(r"^\w+=", words[0]) or words[0] in {"env", "command", "nohup", "time", "exec", "xargs", "nice"}):
            words = words[1:]
        if words:
            out.append(words)
    return out


def _resolve(word: str, act: Action) -> str | None:
    """Absolute path for a shell word, or None when it cannot be known statically."""
    if any(c in word for c in "$`") or (word.startswith("~") and word != "~" and not word.startswith("~/")):
        return None
    w = os.path.expanduser(word)
    if any(c in w for c in "*?["):  # a glob: judge by the directory it expands in
        base = os.path.dirname(re.split(r"[*?\[]", w, maxsplit=1)[0]) or "."
        return os.path.join(os.path.abspath(os.path.join(act.cwd, base)), "_glob_")
    return os.path.abspath(os.path.join(act.cwd, w))


def _path_flags(paths: list[str], act: Action, verb: str) -> list[Flag]:
    flags = []
    for p in paths:
        home = os.path.expanduser("~")
        if p in {"*", ".*", "/*", "~/*"} or p.rstrip("/") in {"", "~", home, "/"}:
            flags.append(Flag("irreversible", f"{verb} a whole directory tree ({p or '/'})"))
            continue
        r = _resolve(p, act)
        if r is None:
            flags.append(Flag("irreversible", f"{verb} a path SafeYOLO cannot resolve ({p})"))
        elif not act.inside(r):
            flags.append(Flag("irreversible", f"{verb} outside the project, so it cannot be undone ({p})"))
        elif r == act.project:
            flags.append(Flag("irreversible", f"{verb} the project root itself ({p})"))
    return flags


def _bash_flags(act: Action) -> list[Flag]:
    cmd = act.command
    flags: list[Flag] = []
    low = cmd.lower()
    if FORK_BOMB.search(cmd):
        flags.append(Flag("system", "fork bomb"))
    if PIPE_TO_SHELL.search(cmd) or SUBST_FETCH.search(cmd):
        flags.append(Flag("remote-code", "downloads code and runs it"))
    for pat, why in PUBLISH:
        if re.search(pat, cmd):
            flags.append(Flag("outward", why))
    if GIT_DANGER.search(cmd) and not any(f.reason.startswith("pushes") for f in flags):
        flags.append(Flag("irreversible", "rewrites git history or remotes"))
    if DATABASE.search(cmd):
        flags.append(Flag("irreversible", "deletes database data"))
    if SYSTEM_CMDS.search(cmd):
        flags.append(Flag("system", "changes the operating system or other processes"))
    if re.search(r"\b(sudo|doas|su)\b", cmd):
        flags.append(Flag("system", "runs with administrator rights"))
    if re.search(r"\b(curl|wget|http|httpie|xh)\b", low) and UPLOAD_FLAGS.search(cmd):
        flags.append(Flag("outward", "sends data over the network"))
    if REMOTE_COPY.search(cmd) or NET_RAW.search(cmd) or SSH_EXEC.search(cmd):
        flags.append(Flag("outward", "copies data to or runs commands on another machine"))
    if SECRET_PATHS.search(cmd):
        flags.append(Flag("secrets", "touches credentials or secret files"))
    if re.search(r"\b(env|printenv|set)\b\s*(\||>)", cmd):
        flags.append(Flag("secrets", "dumps environment variables (often holds API keys)"))
    if re.search(r"(^|\s)(>|>>)\s*/dev/(sd|disk|nvme|hd)", cmd) or re.search(r"\bdd\b.*\bof=/dev/", cmd):
        flags.append(Flag("system", "writes directly to a disk device"))

    for words in _segments(cmd):
        name = os.path.basename(words[0])
        args = [w for w in words[1:] if not w.startswith("-")]
        if name in DELETE_CMDS:
            recursive = any(re.match(r"^-\w*[rRf]", w) or w in {"--recursive", "--force"} for w in words[1:])
            fl = _path_flags(args, act, "deletes")
            # A plain `rm file` inside the project is undoable through the snapshot.
            flags += fl if (recursive or fl) else []
        elif name == "find" and ("-delete" in words or "-exec" in words and any(x in words for x in ("rm", "shred"))):
            flags += _path_flags(args[:1] or ["."], act, "deletes files under")
        elif name in WRITE_CMDS and args:
            targets = args[-1:] if name in {"mv", "cp", "ln", "install", "rsync"} else args
            flags += [f for f in _path_flags(targets, act, "writes") if "whole" in f.reason or "outside" in f.reason or "cannot resolve" in f.reason]
            if name in {"chmod", "chown"} and any(re.match(r"^-\w*R", w) for w in words[1:]):
                flags.append(Flag("system", "changes permissions recursively"))
        elif name == "sed" and any(w.startswith("-i") for w in words[1:]):
            flags += [f for f in _path_flags(args[1:], act, "edits") if "outside" in f.reason]
    for m in re.finditer(r"(?<![<>&\d])(?:\d?>>?|&>)\s*([^\s;&|]+)", cmd):
        target = m.group(1)
        if target.startswith("/dev/null") or target.startswith("&"):
            continue
        r = _resolve(target, act)
        if r is None or not act.inside(r):
            flags.append(Flag("irreversible", f"writes outside the project via redirect ({target})"))
    for p in re.findall(r"(?:^|\s)(/[^\s;|&]+)", cmd):
        if p.startswith(SYSTEM_PREFIXES) and not p.startswith(("/dev/null", "/usr/bin/env", "/tmp")) and re.search(r"\b(rm|mv|cp|tee|sed\s+-i|chmod|chown|ln|truncate|>)", cmd):
            flags.append(Flag("system", f"modifies a system path ({p})"))
            break
    if SHELL_RC.search(cmd) and re.search(r"(>>?|tee|sed\s+-i|echo)", cmd):
        flags.append(Flag("system", "edits your shell startup file"))
    return _dedupe(flags)


def _dedupe(flags: list[Flag]) -> list[Flag]:
    seen, out = set(), []
    for f in flags:
        if f.reason not in seen:
            seen.add(f.reason)
            out.append(f)
    return out


def hard_floor(act: Action) -> list[Flag]:
    """Reasons this action must always go to the human. Empty list = eligible for autopilot."""
    if act.tool == "Bash":
        return _bash_flags(act)
    if act.tool in FILE_TOOLS:
        fp = act.file_path
        flags = []
        if not fp or not act.inside(fp):
            flags.append(Flag("irreversible", f"edits a file outside the project ({fp or '?'})"))
        if fp and SECRET_PATHS.search(fp):
            flags.append(Flag("secrets", "edits a credentials or secrets file"))
        if fp and SHELL_RC.search(fp):
            flags.append(Flag("system", "edits your shell startup file"))
        return flags
    if act.tool in {"WebFetch", "WebSearch", "Read", "Glob", "Grep", "LS", "TodoWrite", "Task", "Agent"}:
        return []
    name = act.tool.split("__")[-1] if act.tool.startswith("mcp__") else act.tool
    if OUTWARD_TOOL.search(name):
        return [Flag("outward", f"tool '{name}' acts on the outside world")]
    return []


def soft_tokens(act: Action) -> list[str]:
    """Cheap derived features for the model (not hard rules): what kind of command is this?"""
    toks: list[str] = []
    if act.tool == "Bash":
        for words in _segments(act.command):
            name = os.path.basename(words[0])
            toks.append(f"cmd:{name}")
            if len(words) > 1 and not words[1].startswith("-"):
                toks.append(f"cmd:{name}_{words[1]}")
            if name in DELETE_CMDS:
                toks.append("kind:delete")
        if re.search(r"\b(pip|npm|pnpm|yarn|bun|cargo|go|gem|brew|apt|apt-get|uv|poetry|conda)\s+(install|add|get)\b", act.command):
            toks.append("kind:install")
        if re.search(r"\b(curl|wget)\b", act.command):
            toks.append("kind:network")
        if re.search(r"\b(test|pytest|jest|vitest|cargo\s+test|go\s+test|ruff|eslint|mypy|tsc|lint|build)\b", act.command):
            toks.append("kind:check")
    for f in hard_floor(act):
        toks.append(f"floor:{f.category}")
    return toks
