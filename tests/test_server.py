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
    page = client.get("/")
    assert "Speed vs Quality Arena" in page.text and 'id="stop"' in page.text
    assert page.headers["cache-control"] == "no-cache"
    listed = client.get("/api/tasks").json()
    assert {"coding", "reasoning", "summarizing"} <= {t["key"] for t in listed}
    assert sum(t["suite"] == "genbench" for t in listed) == 14
    assert max(len(t["prompt"]) for t in listed) < 6200  # long-context logs are cut for the page
    models = {m["label"]: m for m in client.get("/api/models").json()}
    assert models["GLM 5.3 Flash"]["status"] == "ready"


def test_race_streams_events_and_saves_a_run(client):
    r = client.get("/api/race", params={"task": "summarizing", "models": ["GLM 5.3 Flash", "MiniMax M3"]})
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


def test_model_label_with_a_comma(client, tmp_path, monkeypatch):
    # The local Qwen's label, "Qwen3.6 35B-A3B (Blueboy, local)", once broke the model list.
    import arena.server as server_mod
    from arena.config import load_config as real_load

    def load_with_comma():
        cfg = real_load()
        cfg.find("GLM 5.3 Flash").label = "GLM (fast, cheap)"
        return cfg

    monkeypatch.setattr(server_mod, "load_config", load_with_comma)
    evs = events(client.get("/api/race", params={"task": "summarizing", "models": ["GLM (fast, cheap)"], "judge": "false"}).text)
    assert [d["label"] for k, d in evs if k == "start"] == ["GLM (fast, cheap)"]
    assert evs[-1][0] == "result"


def test_bad_requests_come_back_as_failed_events(client):
    for params in ({"task": "nope"}, {"task": "summarizing", "models": ["Nobody"]}):
        r = client.get("/api/race", params=params)
        assert r.status_code == 200
        (kind, data), = events(r.text)
        assert kind == "failed" and data["error"]
    assert client.get("/api/runs/..").status_code == 404


def test_report_is_one_self_contained_page(client):
    client.get("/api/race", params={"task": "summarizing", "models": ["GLM 5.3 Flash", "MiniMax M3"]})
    run_id = client.get("/api/runs").json()[0]["id"]
    r = client.get(f"/api/runs/{run_id}/report.html")
    assert r.status_code == 200 and "attachment" in r.headers["content-disposition"]
    page = r.text
    assert "window.ARENA_REPORT = " in page and '"run_id": "' + run_id in page
    assert 'href="http' not in page and 'src="http' not in page  # nothing fetched from elsewhere
    assert client.get("/api/runs/nope/report.html").status_code == 404


def test_report_escapes_a_closing_script_tag_in_an_answer(tmp_path, monkeypatch):
    import arena.report as report_mod
    monkeypatch.setattr(race_mod, "RUNS_DIR", tmp_path)
    folder = tmp_path / "2026-12-17_000000_x"
    folder.mkdir()
    (folder / "results.json").write_text(json.dumps({
        "task": "x", "title": "X", "started_at": "2026-12-17T00:00:00", "best": None, "entries": [
            {"completion": {"label": "A", "answer": "</script><script>alert(1)</script>", "reasoning": "long"}}]}))
    page = report_mod.build_report(folder.name)
    data_part = page.split("window.ARENA_REPORT = ", 1)[1].split(";</script>", 1)[0]
    assert "</script>" not in data_part and "long" not in data_part


def test_page_has_the_router_check_panel(client):
    page = client.get("/").text
    assert 'id="router"' in page and "function routerCheck(" in page
