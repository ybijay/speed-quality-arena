"""Public demo mode (`arena web --public`): one race at a time for everyone, the rest watch it live."""

import json
import time

import httpx
import pytest
from fastapi.testclient import TestClient

import arena.race as race_mod
import arena.server as server_mod
from arena.server import PublicMode, create_app
from test_stop import CFG, handler

ADMIN = "admin-secret"


@pytest.fixture
def make(tmp_path, monkeypatch):
    monkeypatch.setattr(race_mod, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(server_mod, "load_config", lambda: CFG)

    def build(**settings):
        return TestClient(create_app(transport=httpx.MockTransport(handler),
                                     public=PublicMode(admin_token=ADMIN, **settings)))
    return build


def read(r, until=None):
    """Yield (event, data) from a streaming response until `until(event, data)` is true or it ends."""
    event = None
    if not hasattr(r, "lines"):  # keep one line iterator per response, so reading can resume
        r.lines = r.iter_lines()
    for line in r.lines:
        if line.startswith("event: "):
            event = line[7:]
        elif line.startswith("data: "):
            data = json.loads(line[6:])
            yield event, data
            if until and until(event, data):
                return


def wait_idle(c, seconds=10):
    end = time.time() + seconds
    while c.get("/api/status").json()["live"]:
        assert time.time() < end, "the race never finished"
        time.sleep(0.05)


RACE = {"task": "summarizing", "models": ["Fast", "Slow"], "judge": "false"}
fast_graded = lambda e, d: e == "graded" and d["label"] == "Fast"  # noqa: E731


def test_one_race_for_everyone_and_only_its_starter_can_stop_it(make):
    with make() as c:
        assert c.get("/api/status").json()["live"] is None
        with c.stream("GET", "/api/race", params=RACE) as mine:
            first = list(read(mine, fast_graded))
            assert first[0][0] == "owner" and first[1][0] == "begin"
            token, run_id = first[0][1]["token"], first[1][1]["run_id"]
            assert first[1][1]["public"] is True

            status = c.get("/api/status").json()
            assert status["live"]["run_id"] == run_id and status["live"]["models"] == ["Fast", "Slow"]

            # a second visitor pressing Start race watches this one instead, from its start
            with c.stream("GET", "/api/race", params={**RACE, "models": ["Fast"]}) as other:
                seen = list(read(other, fast_graded))
            kinds = [k for k, _ in seen]
            assert kinds[0] == "busy" and kinds[1] == "begin" and "owner" not in kinds
            assert seen[1][1]["run_id"] == run_id and seen[1][1]["elapsed"] >= 0
            assert all("at" in d for k, d in seen if k in ("start", "delta", "done", "graded"))

            # and so does anyone who just opens the page
            with c.stream("GET", "/api/live") as watcher:
                assert [k for k, _ in read(watcher, fast_graded)][0] == "begin"

            assert c.post(f"/api/stop/{run_id}").status_code == 403
            assert c.post(f"/api/stop/{run_id}", params={"token": "guess"}).status_code == 403
            assert c.post(f"/api/stop/{run_id}", params={"token": token}).json() == {"stopping": run_id}
            rest = list(read(mine))
        result = rest[-1]
        assert result[0] == "result" and result[1]["stopped"] is True and result[1]["best"] == "Fast"
        assert "/" not in result[1]["folder"] and "\\" not in result[1]["folder"]  # no path on Bijay's disk
        wait_idle(c)
        with c.stream("GET", "/api/live") as watcher:
            assert [k for k, _ in read(watcher)] == ["idle"]


def test_the_race_goes_on_when_its_starter_leaves_and_admin_can_stop_it(make):
    with make() as c:
        with c.stream("GET", "/api/race", params=RACE) as mine:
            run_id = [d for k, d in read(mine, lambda e, d: e == "begin")][-1]["run_id"]
        time.sleep(0.2)
        assert c.get("/api/status").json()["live"]["run_id"] == run_id  # others may still be watching
        assert c.post(f"/api/stop/{run_id}", params={"token": ADMIN}).status_code == 200
        wait_idle(c)
        assert c.get("/api/runs").json()[0]["stopped"] is True


def test_time_limit_stops_a_long_race(make):
    with make(max_race_s=0.5) as c:
        with c.stream("GET", "/api/race", params=RACE) as mine:
            seen = list(read(mine))
    kinds = [k for k, _ in seen]
    assert "notice" in kinds and seen[-1][0] == "result" and seen[-1][1]["stopped"] is True


def test_races_are_capped_but_not_for_the_admin(make):
    fast = {**RACE, "models": ["Fast"]}
    with make(races_per_hour=1) as c:
        with c.stream("GET", "/api/race", params=fast) as r:
            assert list(read(r))[-1][0] == "result"
        wait_idle(c)
        assert c.get("/api/status").json()["races_left_hour"] == 0
        with c.stream("GET", "/api/race", params=fast) as r:
            (kind, data), = list(read(r))
        assert kind == "failed" and "1 races an hour" in data["error"]
        with c.stream("GET", "/api/race", params={**fast, "admin": ADMIN}) as r:
            assert list(read(r))[-1][0] == "result"
        assert c.get("/api/status", params={"admin": ADMIN}).json()["admin"] is True
        assert c.get("/api/status", params={"admin": "nope"}).json()["admin"] is False


def test_suite_off_custom_capped_docs_hidden(make):
    with make(custom_limit=50) as c:
        with c.stream("GET", "/api/suite") as r:
            (kind, data), = list(read(r))
        assert kind == "failed" and "off on the public demo" in data["error"]
        assert c.post("/api/custom", json={"prompt": "x" * 51}).status_code == 400
        held = c.post("/api/custom", json={"prompt": "Say hi", "goal": "short"}).json()
        assert held["limits"]["prompt"] == 50
        for path in ("/docs", "/openapi.json", "/redoc"):
            assert c.get(path).status_code == 404
    with make(custom_limit=0) as c:
        assert c.post("/api/custom", json={"prompt": "Say hi"}).status_code == 403


def test_watchers_see_a_typed_prompt_and_old_typed_prompts_stay_private(make, tmp_path):
    old = tmp_path / "2026-12-17_101010_custom"
    old.mkdir()
    (old / "results.json").write_text(json.dumps({"task": "custom", "title": "Your prompt: private", "entries": [],
                                                  "folder": str(old)}))
    suite = tmp_path / "2026-12-18_101010_genbench"
    suite.mkdir()
    (suite / "suite.json").write_text(json.dumps({"suite": "genbench", "title": "s", "models": [], "tests": [],
                                                  "folder": "D:\\CLAUDE-WORK\\runs\\2026-12-18_101010_genbench"}))
    with make() as c:
        assert [r["id"] for r in c.get("/api/runs").json()] == [suite.name]
        assert c.get(f"/api/runs/{old.name}").status_code == 404
        assert c.get(f"/api/runs/{old.name}/report.html").status_code == 404
        assert c.get(f"/api/runs/{suite.name}").json()["folder"] == suite.name
        assert "CLAUDE-WORK" not in c.get(f"/api/runs/{suite.name}/report.html").text

        held = c.post("/api/custom", json={"prompt": "Summarize: the db was slow", "goal": "one line"}).json()
        with c.stream("GET", "/api/race", params={"task": held["id"], "models": ["Fast"]}) as r:
            seen = list(read(r))
        begin = next(d for k, d in seen if k == "begin")
        assert begin["prompt"] == "Summarize: the db was slow" and begin["goal"] == "one line"
        mine = seen[-1][1]["folder"]
        assert mine in [r["id"] for r in c.get("/api/runs").json()]  # typed during the demo: listed
        assert c.get(f"/api/runs/{mine}").status_code == 200


def test_private_mode_is_unchanged(tmp_path, monkeypatch):
    monkeypatch.setattr(race_mod, "RUNS_DIR", tmp_path)
    c = TestClient(create_app())
    assert c.get("/api/status").json() == {"public": False}
    assert c.get("/openapi.json").status_code == 200
