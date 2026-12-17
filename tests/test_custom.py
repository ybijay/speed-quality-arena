"""Your own prompt: no rubric, the judge alone scores it, saved and exported like any race."""

import json

import pytest
from fastapi.testclient import TestClient

import arena.race as race_mod
from arena.server import create_app
from arena.tasks import CustomTask
from fake_server import make_transport
from test_arena import GOOD_SUMMARY
from test_server import events


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(race_mod, "RUNS_DIR", tmp_path)
    monkeypatch.setenv("FIREWORKS_API_KEY", "fake")
    answers = {"accounts/fireworks/models/glm-5p3-flash": GOOD_SUMMARY,
               "accounts/fireworks/models/minimax-m3": "short answer"}
    return TestClient(create_app(transport=make_transport(answers, judge_reply='{"score": 8, "reason": "solid"}')))


def test_custom_prompt_races_with_judge_only_quality(client):
    held = client.post("/api/custom", json={"prompt": "Explain TCP slow start in 3 bullets.", "goal": "3 bullets"}).json()
    assert held["id"].startswith("custom:") and held["title"].startswith("Your prompt: Explain TCP")
    r = client.get("/api/race", params={"task": held["id"], "models": ["GLM 5.3 Flash", "MiniMax M3"], "judge": "false"})
    evs = events(r.text)
    graded = [d["entry"] for k, d in evs if k == "graded"]
    assert all(g["auto_score"] is None and g["judge_score"] == 8 and g["quality"] == 80 for g in graded)
    assert evs[-1][0] == "result" and evs[-1][1]["best"]
    run = client.get("/api/runs").json()[0]
    saved = client.get(f"/api/runs/{run['id']}").json()
    assert saved["prompt"] == "Explain TCP slow start in 3 bullets." and saved["goal"] == "3 bullets"
    assert run["title"].startswith("Your prompt:")
    assert "Explain TCP slow start" in client.get(f"/api/runs/{run['id']}/report.html").text


def test_custom_prompt_limits(client):
    assert client.post("/api/custom", json={"prompt": "   "}).status_code == 400
    assert "limit" in client.post("/api/custom", json={"prompt": "x" * 9000}).json()["detail"]
    r = client.get("/api/race", params={"task": "custom:gone", "models": ["GLM 5.3 Flash"]})
    assert events(r.text)[0][0] == "failed"


def test_custom_task_defaults():
    t = CustomTask("  hello  ")
    assert t.prompt == "hello" and t.goal and t.messages() == [{"role": "user", "content": "hello"}]
