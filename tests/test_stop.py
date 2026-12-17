"""Stopping a race or a suite partway: what finished is kept, the rest is marked stopped."""

import asyncio
import json

import httpx
from fastapi.testclient import TestClient

import arena.race as race_mod
from arena.config import Config, ModelSpec, Provider, RunSettings
from arena.race import STOPPED, race
from arena.server import create_app
from arena.suite import run_suite
from arena.tasks import load_tasks, suite_tasks
from fake_server import sse
from test_arena import GOOD_SUMMARY


async def handler(request: httpx.Request) -> httpx.Response:
    """"fast" answers at once; "slow" never does (until it's cancelled)."""
    model = json.loads(request.content)["model"]
    if model == "slow":
        await asyncio.sleep(60)
    return httpx.Response(200, content=sse([{"choices": [{"index": 0, "delta": {"content": GOOD_SUMMARY},
                                                          "finish_reason": "stop"}]}]),
                          headers={"content-type": "text/event-stream"})


MODELS = [ModelSpec("Fast", "fw", "fast"), ModelSpec("Slow", "fw", "slow")]
CFG = Config({"fw": Provider("fw", "https://fake.test/v1", api_key="k")}, MODELS, None,
             RunSettings(max_tokens=64, temperature=0, timeout_s=120))


def test_stopping_a_race_keeps_what_finished(tmp_path, monkeypatch):
    monkeypatch.setattr(race_mod, "RUNS_DIR", tmp_path)

    async def go():
        stop = asyncio.Event()
        events = []

        def on_event(label, kind, payload):
            events.append((label, kind))
            if (label, kind) == ("Fast", "graded"):
                stop.set()

        result = await asyncio.wait_for(
            race(CFG, load_tasks()["summarizing"], MODELS, use_judge=False, on_event=on_event,
                 transport=httpx.MockTransport(handler), stop=stop), 10)
        return result, events

    result, events = asyncio.run(go())
    by = {e.completion.label: e for e in result.entries}
    assert result.stopped and result.best == "Fast"
    assert by["Fast"].quality is not None
    assert by["Slow"].completion.error == STOPPED and by["Slow"].completion.total_s is not None
    assert ("Slow", "done") in events and ("Slow", "graded") in events  # the page hears about it
    saved = json.loads((tmp_path.glob("*/results.json").__next__()).read_text())
    assert saved["stopped"] is True


def test_a_race_without_stop_is_not_marked_stopped(tmp_path, monkeypatch):
    monkeypatch.setattr(race_mod, "RUNS_DIR", tmp_path)
    result = asyncio.run(race(CFG, load_tasks()["summarizing"], MODELS[:1], use_judge=False,
                              transport=httpx.MockTransport(handler), stop=asyncio.Event()))
    assert not result.stopped and result.best == "Fast"


def test_stopping_a_suite_drops_the_running_test(tmp_path, monkeypatch):
    monkeypatch.setattr(race_mod, "RUNS_DIR", tmp_path)
    tasks = suite_tasks(load_tasks(), "genbench")[:3]
    fast_only = [MODELS[0]]

    async def go():
        stop = asyncio.Event()

        def on_event(kind, payload):
            if kind == "test_done":
                stop.set()  # stop after the first test

        return await run_suite(CFG, "genbench", tasks, fast_only, use_judge=False, on_event=on_event,
                               transport=httpx.MockTransport(handler), stop=stop)

    result = asyncio.run(go())
    assert result.stopped and result.planned == 3 and len(result.tests) == 1
    assert "stopped after 1" in result.title
    saved = json.loads(next(tmp_path.glob("*/suite.json")).read_text())
    assert saved["stopped"] is True and saved["planned"] == 3


def test_stop_endpoint_stops_a_live_race(tmp_path, monkeypatch):
    monkeypatch.setattr(race_mod, "RUNS_DIR", tmp_path)
    monkeypatch.setenv("FIREWORKS_API_KEY", "fake")
    import arena.server as server_mod
    monkeypatch.setattr(server_mod, "load_config", lambda: CFG)
    client = TestClient(create_app(transport=httpx.MockTransport(handler)))
    assert client.post("/api/stop/nope").status_code == 404

    seen = []
    with client.stream("GET", "/api/race", params={"task": "summarizing", "models": ["Fast", "Slow"],
                                                   "judge": "false"}) as r:
        event = None
        for line in r.iter_lines():
            if line.startswith("event: "):
                event = line[7:]
            elif line.startswith("data: "):
                data = json.loads(line[6:])
                seen.append(event)
                if event == "begin":
                    run_id = data["run_id"]
                if event == "graded" and data["label"] == "Fast":
                    assert client.post(f"/api/stop/{run_id}").json() == {"stopping": run_id}
                if event == "result":
                    assert data["stopped"] is True and data["best"] == "Fast"
                    break
    assert seen[-1] == "result"
    runs = client.get("/api/runs").json()
    assert runs[0]["stopped"] is True
