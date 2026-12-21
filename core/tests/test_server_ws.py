import time

import pytest
from fastapi.testclient import TestClient

from face_director_core.server import create_app


@pytest.fixture
def client():
    with TestClient(create_app()) as c:
        yield c


def hello(ws, cid, cam):
    ws.send_json({"type": "hello", "client_id": cid, "cam_id": cam, "role": "viewer"})


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    j = r.json()
    assert j["status"] == "ok"
    assert j["mode"] == "EYE_CONTACT"
    assert j["paused"] is False
    assert j["viewers_count"] == 0
    assert "server_ts_ms" in j


def test_state_is_frame(client):
    j = client.get("/api/state").json()
    assert j["type"] == "state_frame"
    assert set(j) >= {"seq", "server_ts_ms", "mode", "paused", "head_pose", "eye_gaze", "blendshapes", "viewers"}


def test_command_sets_mode(client):
    r = client.post("/api/command", json={"mode": "LOOK_DOWN"})
    assert r.status_code == 200
    assert client.get("/api/health").json()["mode"] == "LOOK_DOWN"
    assert client.get("/api/state").json()["mode"] == "LOOK_DOWN"
    assert client.post("/api/command", json={"mode": "BOGUS"}).status_code == 422


def test_script_endpoint_switches_to_script(client):
    body = {"name": "s", "keyframes": [{"duration_ms": 500, "mode": "LOOK_UP"}]}
    assert client.post("/api/script", json=body).status_code == 200
    assert client.get("/api/health").json()["mode"] == "SCRIPT"


def test_clock_ping_pong(client):
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "clock_ping", "client_ts_ms": 123.5})
        for _ in range(20):  # state frames may interleave
            m = ws.receive_json()
            if m["type"] == "clock_pong":
                break
        assert m["client_ts_ms"] == 123.5
        assert m["server_rx_ms"] <= m["server_tx_ms"]
        assert abs(m["server_tx_ms"] - time.time() * 1000) < 5000


def test_ws_set_mode_and_pause(client):
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "set_mode", "mode": "LOOK_LEFT"})
        ws.send_json({"type": "set_paused", "paused": True})
        for _ in range(60):
            m = ws.receive_json()
            if m["type"] == "state_frame" and m["mode"] == "LOOK_LEFT" and m["paused"]:
                break
        else:
            pytest.fail("mode/pause not reflected")


def test_broadcast_to_two_viewers(client):
    with client.websocket_connect("/ws") as front, client.websocket_connect("/ws") as side:
        hello(front, "a", "front")
        hello(side, "b", "side45")
        for ws in (front, side):
            for _ in range(90):
                m = ws.receive_json()
                if m["type"] == "state_frame" and len(m["viewers"]) == 2:
                    break
            else:
                pytest.fail("viewers not broadcast")
            assert {v["cam_id"] for v in m["viewers"]} == {"front", "side45"}
        assert client.get("/api/health").json()["viewers_count"] == 2
        seqs = []
        for _ in range(3):
            seqs.append(front.receive_json()["seq"])
        assert seqs == sorted(seqs) and len(set(seqs)) == 3


def test_tracking_input_passthrough(client):
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "tracking_input", "blendshapes": {"jawOpen": 0.7}})
        ws.send_json({"type": "set_mode", "mode": "LOOK_DOWN"})
        for _ in range(60):
            m = ws.receive_json()
            if m["type"] == "state_frame" and m["blendshapes"].get("jawOpen") == 0.7:
                break
        else:
            pytest.fail("jawOpen not preserved")
        assert m["mode"] == "LOOK_DOWN"
