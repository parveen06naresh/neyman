import http.client
import json
import os
import subprocess
import sys
import threading
import time

import pytest

from neyman import store
from neyman.serve import make_server, serve


class Client:
    def __init__(self, port, token=""):
        self.port, self.token = port, token

    def __call__(self, method, path, body=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        raw = body if isinstance(body, bytes) else (json.dumps(body).encode() if body is not None else None)
        c.request(method, path, raw, {"Authorization": f"Bearer {self.token}"} if self.token else {})
        r = c.getresponse()
        out = r.status, json.loads(r.read())
        c.close()
        return out


@pytest.fixture()
def start(tmp_path):
    servers = []

    def go(**kw):
        s = make_server("127.0.0.1", 0, str(tmp_path), **kw)
        threading.Thread(target=s.serve_forever, daemon=True).start()
        servers.append(s)
        return s.server_address[1]

    yield go
    for s in servers:
        s.shutdown()
        s.server_close()


def bash(cmd, i=0):
    return {"tool": "Bash", "input": {"command": cmd, "n": i}, "cwd": "/work/app"}


def test_earns_autopilot_per_tenant(start):
    c = Client(start())
    assert c("POST", "/v1/ana/dial", {"alpha": 0.05}) == (200, {"alpha": 0.05, "autopilot": False})
    allowed = 0
    for i in range(260):
        code, d = c("POST", "/v1/ana/decide", bash(f"pytest -q tests/test_{i % 7}.py", i))
        assert code == 200
        if d["decision"] == "allow":
            allowed += 1
        else:
            assert c("POST", "/v1/ana/label", {"key": d["key"], "approved": True})[1] == {"recorded": True}
    assert allowed > 50
    assert c("GET", "/v1/ana/status")[1]["mode"] == "autopilot"
    # Ana's certificate says nothing about Ben, and never covers the hard floor.
    assert c("POST", "/v1/ben/decide", bash("pytest -q tests/test_1.py"))[1]["mode"] == "learning"
    assert c("POST", "/v1/ana/decide", bash("git push origin main"))[1]["mode"] == "floor"
    assert c("POST", "/v1/ana/decide", bash("rm -rf /work/other"))[1]["mode"] == "floor"


def test_agent_cannot_answer_its_own_prompts(start):
    port = start(token="agent", admin_token="human")
    agent, human, nobody = Client(port, "agent"), Client(port, "human"), Client(port)
    assert nobody("POST", "/v1/t/decide", bash("ls"))[0] == 401
    code, d = agent("POST", "/v1/t/decide", bash("ls"))
    assert code == 200
    assert agent("POST", "/v1/t/label", {"key": d["key"], "approved": True})[0] == 401
    assert agent("POST", "/v1/t/dial", {"alpha": 0.5})[0] == 401
    assert human("POST", "/v1/t/label", {"key": d["key"], "approved": True}) == (200, {"recorded": True})


@pytest.mark.parametrize("path,body,code", [
    ("/v1/t/decide", b"not json", 400),
    ("/v1/t/decide", [1], 400),
    ("/v1/t/decide", {"tool": "Bash", "input": {"command": "ls"}}, 400),  # no cwd
    ("/v1/t/decide", {"tool": "Bash", "input": {"command": "ls"}, "cwd": "rel"}, 400),
    ("/v1/t/decide", {"tool": 3}, 400),
    ("/v1/t/label", {"key": "x", "approved": "yes"}, 400),
    ("/v1/t/dial", {"alpha": 5}, 400),
    ("/v1/../decide", {}, 404),
    ("/v1/..%2f..%2fetc/decide", {}, 404),
    ("/v1/t/nope", {}, 404),
])
def test_bad_requests_never_allow(start, path, body, code):
    got, d = Client(start())("POST", path, body)
    assert got == code
    assert d["decision"] == "ask"


def test_internal_error_fails_closed(start, monkeypatch):
    from neyman.engine import Neyman
    port = start()
    monkeypatch.setattr(Neyman, "decide", lambda *a, **k: 1 / 0)
    code, d = Client(port)("POST", "/v1/t/decide", bash("ls"))
    assert (code, d["decision"]) == (500, "ask")


def test_two_servers_share_a_tenant_without_losing_answers(start, tmp_path):
    """Two independent caches over one directory, as with --workers: every update must survive."""
    ports = [start(), start()]
    errors = []

    def hammer(k):
        c = Client(ports[k % 2])
        for i in range(15):  # 120 answers: too few to certify at 2%, so every action is asked
            code, d = c("POST", "/v1/shared/decide", bash(f"echo {k}-{i}"))
            ok = code == 200 and c("POST", "/v1/shared/label", {"key": d["key"], "approved": True})[1] == {"recorded": True}
            if not ok:
                errors.append((k, i))

    ts = [threading.Thread(target=hammer, args=(k,)) for k in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errors
    s = Client(ports[0])("GET", "/v1/shared/status")[1]
    assert s["counts"]["asked"] == s["counts"]["approved"] == s["labels"] == 120
    assert len(store.read_jsonl(str(tmp_path / "tenants" / "shared" / "events.jsonl"))) == 120


def test_refuses_public_bind_without_tokens(monkeypatch, tmp_path):
    monkeypatch.setenv("NEYMAN_HOME", str(tmp_path))
    monkeypatch.delenv("NEYMAN_TOKEN", raising=False)
    monkeypatch.delenv("NEYMAN_ADMIN_TOKEN", raising=False)
    assert serve("0.0.0.0", 0) == 2


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="SO_REUSEPORT load balancing is Linux-only")
def test_multi_worker_process(tmp_path):
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    p = subprocess.Popen([sys.executable, "-m", "neyman", "serve", "--workers", "2", "--port", str(port)],
                         env=dict(os.environ, NEYMAN_HOME=str(tmp_path)))
    try:
        c = Client(port)
        for _ in range(100):
            try:
                if c("GET", "/healthz")[0] == 200:
                    break
            except OSError:
                time.sleep(0.1)
        for i in range(30):
            assert c("POST", "/v1/t/decide", bash(f"echo {i}"))[0] == 200
        assert c("GET", "/v1/t/status")[1]["counts"]["asked"] == 30
    finally:
        p.terminate()
        assert p.wait(10) == 0
