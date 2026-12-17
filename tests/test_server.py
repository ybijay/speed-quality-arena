import json

import pytest
from fastapi.testclient import TestClient

import arena.race as race_mod
from arena.server import create_app
from fake_server import make_transport
from test_arena import BAD_SUMMARY, GOOD_SUMMARY


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(race_mod, "RUNS_DIR", tmp_path)
    monkeypatch.setenv("FIREWORKS_API_KEY", "fake")
    answers = {
        "accounts/fireworks/models/glm-5p3-flash": GOOD_SUMMARY,
        "accounts/fireworks/models/minimax-m3": BAD_SUMMARY,
    }
    return TestClient(create_app(transport=make_transport(answers, judge_reply='{"score": 7, "reason": "ok"}')))


def events(text: str) -> list[tuple[str, dict]]:
    out = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        out.append((lines["event"], json.loads(lines["data"])))
    return out


def test_page_and_lists(client):
    assert "Speed vs Quality Arena" in client.get("/").text
    assert {t["key"] for t in client.get("/api/tasks").json()} == {"coding", "reasoning", "summarizing"}
    models = {m["label"]: m for m in client.get("/api/models").json()}
    assert models["GLM 5.3 Flash"]["status"] == "ready"


def test_race_streams_events_and_saves_a_run(client):
    r = client.get("/api/race", params={"task": "summarizing", "models": "GLM 5.3 Flash,MiniMax M3"})
    assert r.status_code == 200
    evs = events(r.text)
    kinds = [k for k, _ in evs]
    assert kinds[0] == "begin" and kinds[-1] == "result"
    assert kinds.count("start") == 2 and kinds.count("graded") == 2 and "delta" in kinds
    done = [d for k, d in evs if k == "done"]
    assert all("answer" not in d["completion"] for d in done)  # answers come once, with the grade
    assert evs[-1][1]["best"] == "GLM 5.3 Flash"

    runs = client.get("/api/runs").json()
    assert len(runs) == 1 and runs[0]["best"] == "GLM 5.3 Flash"
    saved = client.get(f"/api/runs/{runs[0]['id']}").json()
    assert len(saved["entries"]) == 2


def test_bad_requests(client):
    assert client.get("/api/race", params={"task": "nope"}).status_code == 404
    assert client.get("/api/race", params={"task": "summarizing", "models": "Nobody"}).status_code == 400
    assert client.get("/api/runs/..").status_code == 404
