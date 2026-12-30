"""`neyman serve`: one Neyman for a whole team of agents, over HTTP. Standard library only.

    POST /v1/<tenant>/decide   {"tool","input","cwd","project"}  -> {"decision","key","score","mode","reason","flags"}
    POST /v1/<tenant>/label    {"key","approved": true|false}    -> {"recorded"}
    POST /v1/<tenant>/dial     {"alpha": 0.02}                   -> {"alpha","autopilot"}
    GET  /v1/<tenant>/status                                     -> the same JSON as `neyman status --json`
    GET  /healthz

A tenant is one person or one project. Each has its own labels, model, certificate and drift guard
in <home>/tenants/<tenant>/, so a certificate is always about the person whose answers built it.

Scaling: `--workers N` starts N processes on one port (SO_REUSEPORT). A tenant can land on any
worker. State lives on disk under a per-tenant file lock, and a worker keeps its in-memory copy only
while the file on disk is still the one it wrote or read, so workers never act on a stale certificate
and never lose an answer.

Two rules keep it safe:
* It fails closed. A bad request, a lock timeout or a crash never returns "allow".
* An agent must not be able to answer its own prompts. With NEYMAN_ADMIN_TOKEN set, `label` and
  `dial` need that token and the agents' NEYMAN_TOKEN is refused. Listening on anything but this
  machine requires both tokens.
"""
from __future__ import annotations

import contextlib
import hmac
import ipaddress
import json
import multiprocessing
import os
import re
import signal
import socket
import sys
import threading
import time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import __version__, store
from .actions import FILE_TOOLS, Action
from .engine import Neyman
from .model import Scorer

TENANT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
MAX_BODY = 1 << 20
RECERTIFY_EVERY = 20  # answers between re-fits of a tenant's model and certificate


class Busy(RuntimeError):
    """Could not get the tenant's lock in time."""


class Pool:
    """Tenant engines, shared safely between threads (mutex) and processes (flock)."""

    def __init__(self, home: str, max_cached: int = 4096, timeout: float = 5.0):
        if store.fcntl is None:
            raise RuntimeError("neyman serve needs file locking (Linux or macOS)")
        self.root = os.path.join(home, "tenants")
        os.makedirs(self.root, exist_ok=True)
        self.max_cached, self.timeout = max_cached, timeout
        self.prior = Scorer.load_prior()
        self._mu = threading.Lock()
        self._mutexes: dict[str, threading.Lock] = {}
        self._cache: OrderedDict[str, tuple[tuple, Neyman]] = OrderedDict()

    @staticmethod
    def _version(base: str) -> tuple:
        out = []
        for f in ("state.json", "config.json"):
            try:
                st = os.stat(os.path.join(base, f))
                out.append((st.st_ino, st.st_mtime_ns, st.st_size))
            except FileNotFoundError:
                out.append(None)
        return tuple(out)

    def _engine(self, tenant: str, base: str) -> Neyman:
        with self._mu:
            hit = self._cache.get(tenant)
        if hit and hit[0] == self._version(base):
            return hit[1]
        p = self.prior  # weights are read-only, so every tenant shares one copy
        return Neyman(base, prior=Scorer(p.w, p.b, p.idf, p.idf_default))

    @contextlib.contextmanager
    def tenant(self, name: str):
        """Exclusive access to one tenant. State is saved on a clean exit and dropped on an error."""
        base = os.path.join(self.root, name)
        os.makedirs(base, exist_ok=True)
        deadline = time.monotonic() + self.timeout
        with self._mu:
            mutex = self._mutexes.setdefault(name, threading.Lock())
        if not mutex.acquire(timeout=self.timeout):
            raise Busy(name)
        try:
            with open(os.path.join(base, "lock"), "a+") as f:
                while True:
                    try:
                        store.fcntl.flock(f, store.fcntl.LOCK_EX | store.fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        if time.monotonic() > deadline:
                            raise Busy(name) from None
                        time.sleep(0.001)
                try:
                    ab = self._engine(name, base)
                    yield ab
                    ab.save()
                except BaseException:
                    with self._mu:
                        self._cache.pop(name, None)
                    raise
                with self._mu:
                    self._cache[name] = (self._version(base), ab)
                    self._cache.move_to_end(name)
                    while len(self._cache) > self.max_cached:
                        self._cache.popitem(last=False)
        finally:
            mutex.release()


class BadRequest(ValueError):
    pass


def _action(d: dict) -> Action:
    """An Action from a remote agent. Paths are the agent's, so it has to say where it is working."""
    if not isinstance(d.get("tool"), str) or not isinstance(d.get("input", {}), dict):
        raise BadRequest("need {'tool': string, 'input': object}")
    cwd, project = d.get("cwd") or "", d.get("project") or d.get("cwd") or ""
    if d["tool"] == "Bash" or d["tool"] in FILE_TOOLS:
        if not (isinstance(cwd, str) and os.path.isabs(cwd) and isinstance(project, str) and os.path.isabs(project)):
            raise BadRequest("Bash and file tools need an absolute 'cwd' (and 'project', if different)")
    else:
        cwd = project = "/nonexistent"
    return Action(d["tool"], d.get("input", {}), cwd=cwd, project=project)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = f"neyman/{__version__}"
    disable_nagle_algorithm = True
    timeout = 60
    pool: Pool
    token = ""
    admin_token = ""

    def log_message(self, *a) -> None:  # decisions are already in each tenant's events.jsonl
        pass

    def _send(self, code: int, obj: dict) -> None:
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        if code >= 400:  # the request body may be unread: do not reuse the connection
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _deny(self, code: int, why: str) -> None:
        self._send(code, {"decision": "ask", "error": why})

    def _authorized(self, admin: bool) -> bool:
        want = (self.admin_token or self.token) if admin else self.token
        got = self.headers.get("Authorization", "").removeprefix("Bearer ")
        ok = not want or hmac.compare_digest(got.encode(), want.encode())
        if not ok and not admin and self.admin_token:  # the admin token can do everything
            ok = hmac.compare_digest(got.encode(), self.admin_token.encode())
        return ok

    def _route(self, verbs: set[str]) -> tuple[str, str] | None:
        parts = self.path.split("?")[0].strip("/").split("/")
        if len(parts) != 3 or parts[0] != "v1" or parts[2] not in verbs or not TENANT.fullmatch(parts[1]):
            self._deny(404, "unknown path")
            return None
        if not self._authorized(admin=parts[2] in {"label", "dial"}):
            self._deny(401, "missing or wrong token")
            return None
        return parts[1], parts[2]

    def do_GET(self) -> None:
        if self.path == "/healthz":
            return self._send(200, {"ok": True, "version": __version__})
        r = self._route({"status"})
        if r:
            self._guarded(lambda: self._status(r[0]))

    def do_POST(self) -> None:
        r = self._route({"decide", "label", "dial"})
        if r:
            self._guarded(lambda: getattr(self, "_" + r[1])(r[0], self._body()))

    def _guarded(self, f) -> None:
        try:
            out = f()
        except BadRequest as e:
            return self._deny(400, str(e))
        except Busy:
            return self._deny(503, "tenant is busy, ask the human")
        except Exception as e:  # fail closed, whatever happened
            print(f"neyman serve: {type(e).__name__}: {e}", file=sys.stderr)
            return self._deny(500, "internal error, ask the human")
        self._send(200, out)

    def _body(self) -> dict:
        try:
            n = int(self.headers.get("Content-Length", ""))
        except ValueError:
            raise BadRequest("Content-Length required") from None
        if not 0 <= n <= MAX_BODY:
            raise BadRequest("body too large")
        try:
            d = json.loads(self.rfile.read(n))
        except ValueError:
            raise BadRequest("body is not JSON") from None
        if not isinstance(d, dict):
            raise BadRequest("body must be a JSON object")
        return d

    # ---- endpoints -----------------------------------------------------------------------------
    def _decide(self, tenant: str, d: dict) -> dict:
        act = _action(d)
        with self.pool.tenant(tenant) as ab:
            r = ab.decide(act)
        return {"decision": r.action, "key": r.key, "score": r.score, "mode": r.mode, "reason": r.reason,
                "flags": [f.__dict__ for f in r.flags]}

    def _label(self, tenant: str, d: dict) -> dict:
        if not isinstance(d.get("key"), str) or not isinstance(d.get("approved"), bool):
            raise BadRequest("need {'key': string, 'approved': true|false}")
        with self.pool.tenant(tenant) as ab:
            ok = ab.record(d["key"], approved=d["approved"])
            if ok and ab.state.get("seq", 0) % RECERTIFY_EVERY == 0:
                ab.recertify()
            return {"recorded": ok}

    def _dial(self, tenant: str, d: dict) -> dict:
        a = d.get("alpha")
        if isinstance(a, bool) or not isinstance(a, (int, float)) or not 0.001 <= a <= 0.5:
            raise BadRequest("alpha must be between 0.001 and 0.5")
        with self.pool.tenant(tenant) as ab:
            ab.cfg["alpha"] = float(a)
            store.save_config(ab.cfg, ab.base)
            ab.state["drift"] = None
            cert = ab.recertify(force=True)
            return {"alpha": float(a), "autopilot": bool(cert and cert.active)}

    def _status(self, tenant: str) -> dict:
        if not os.path.isdir(os.path.join(self.pool.root, tenant)):
            raise BadRequest("no such tenant yet")
        with self.pool.tenant(tenant) as ab:
            return ab.status()


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 1024
    reuse_port = False

    def server_bind(self) -> None:
        if self.reuse_port:
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
        super().server_bind()


def make_server(host: str, port: int, home: str, token: str = "", admin_token: str = "", reuse_port: bool = False) -> Server:
    h = type("BoundHandler", (Handler,), {"pool": Pool(home), "token": token, "admin_token": admin_token})
    cls = type("BoundServer", (Server,), {"reuse_port": reuse_port})
    return cls((host, port), h)


def _worker(*args) -> None:
    with contextlib.suppress(KeyboardInterrupt):
        make_server(*args, reuse_port=True).serve_forever()


def is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def serve(host: str = "127.0.0.1", port: int = 8377, workers: int = 1, home: str | None = None) -> int:
    token, admin = os.environ.get("NEYMAN_TOKEN", ""), os.environ.get("NEYMAN_ADMIN_TOKEN", "")
    if not is_loopback(host) and (not token or not admin or token == admin):
        print("Refusing to listen beyond this machine without two different tokens: set NEYMAN_TOKEN (agents) "
              "and NEYMAN_ADMIN_TOKEN (people who answer prompts).")
        return 2
    if workers > 1 and not sys.platform.startswith("linux"):
        print("--workers above 1 needs Linux, where the kernel spreads connections across processes.")
        return 2
    args = (host, port, home or store.home(), token, admin)
    print(f"Neyman {__version__} on http://{host}:{port}  ({workers} worker{'s' if workers > 1 else ''})", flush=True)
    if workers == 1:
        with contextlib.suppress(KeyboardInterrupt):
            make_server(*args).serve_forever()
        return 0
    ctx = multiprocessing.get_context("spawn")
    procs = [ctx.Process(target=_worker, args=args) for _ in range(workers)]
    for p in procs:
        p.start()

    def stop(*_):
        for p in procs:
            p.terminate()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    for p in procs:
        p.join()
    return 0
