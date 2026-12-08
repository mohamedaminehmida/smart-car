"""Web server (server.py): health endpoint, version in the hello, a bad message does not drop the connection, a
console opened during an autopilot run only watches, the console files are never cached stale."""
import time

import pytest

pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

import server  # noqa: E402
from car.core import CarCore  # noqa: E402
from car.hardware import NullHardware  # noqa: E402


@pytest.fixture
def client(tmp_path):
    core = CarCore(str(tmp_path / "c.json"), NullHardware(), "synthetic")
    core.sessions.root = str(tmp_path / "sessions")
    core.presets.user_path = str(tmp_path / "user.json")
    old = server.core
    server.core = core
    try:
        yield TestClient(server.app), core       # (no lifespan: the camera and control threads are not started)
    finally:
        server.core = old


def _until(ws, kind, n=50):
    for _ in range(n):
        m = ws.receive_json()
        if m.get("t") == kind:
            return m
    raise AssertionError(f"no '{kind}' message")


def test_health_reports_mode_model_vision_and_version(client):
    c, core = client
    for url in ("/api/health", "/api/status"):
        r = c.get(url)
        assert r.status_code == 200 and r.headers["cache-control"] == "no-store"
        h = r.json()
        assert h["ok"] is True and h["version"] == server.VERSION and h["mode"] == "manual"
        assert h["model"] == core.cfg["auto_model"] and set(h["vision"]) >= {"fps", "latency_ms", "proc_ms", "slow"}
        assert "cpu_temp_c" in h and h["clients"] == 0


def test_hello_carries_the_server_version(client):
    c, _ = client
    with c.websocket_connect("/ws") as ws:
        hello = ws.receive_json()
        assert hello["t"] == "hello" and hello["server"]["version"] == server.VERSION
        assert any(p["key"] == "atlas_max_speed" for p in hello["params"])


def test_a_failing_message_does_not_drop_the_connection(client, monkeypatch):
    c, core = client
    real = core.handle

    def handle(msg, cid=None):
        if msg.get("t") == "boom":
            raise ValueError("bug behind this message")
        return real(msg, cid)
    monkeypatch.setattr(core, "handle", handle)
    with c.websocket_connect("/ws") as ws:
        ws.receive_json()
        ws.send_text("not json")
        ws.send_bytes(b"\x00binary")
        ws.send_json({"t": "boom"})
        ws.send_json({"t": "set", "key": "atlas_max_speed", "value": 55})
        cfg = _until(ws, "cfg")                     # still connected, and the next message was handled
        assert cfg["cfg"]["atlas_max_speed"] == 55
        state = _until(ws, "state")
        assert any("boom" in e["text"] for e in state["events"])


def test_a_console_opened_during_an_autopilot_run_only_watches(client):
    c, core = client
    with c.websocket_connect("/ws") as first:
        hello1 = first.receive_json()
        assert core.driver == hello1["id"]
        core.mode = "auto"                           # the first console is running the autopilot
        with c.websocket_connect("/ws") as second:
            hello2 = second.receive_json()
            assert core.driver == hello1["id"] != hello2["id"]
            second.send_json({"t": "take_control"})  # it can still take the car on purpose
            for _ in range(40):
                if core.driver == hello2["id"]:
                    break
                time.sleep(0.02)
            assert core.driver == hello2["id"]
        core.mode = "manual"


def test_console_files_are_revalidated(client):
    c, _ = client
    for path in ("/", "/app.js", "/simple.js", "/style.css"):
        r = c.get(path)
        assert r.status_code == 200 and r.headers["cache-control"] == "no-cache", path
