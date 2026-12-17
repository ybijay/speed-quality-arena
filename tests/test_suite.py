import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient

import arena.race as race_mod
from arena.config import Config, ModelSpec, Provider, RunSettings
from arena.server import create_app
from arena.suite import run_suite, total_up
from arena.tasks import load_tasks, suite_tasks
from fake_server import sse


def test_genbench_tasks_build_their_prompts():
    tasks = load_tasks()
    long = tasks["long_context_48k"]
    assert "{{context}}" not in long.prompt and long.prompt_tokens > 40000
    assert not long.judged and tasks["code_trace_python"].judged


def entry(label, quality, total, error=None, cost=0.01):
    return {"label": label, "quality": quality, "auto_score": quality, "judge_score": None, "ttft_s": 1.0,
            "total_s": total, "tokens_per_sec": 100.0, "cost_usd": cost, "truncated": False,
            "skipped": error is not None, "error": error}


def test_total_up_leaves_out_tests_a_model_skipped():
    tests = [
        {"key": "a", "entries": [entry("Fast", 90, 10), entry("Slow", 100, 50)]},
        {"key": "b", "entries": [entry("Fast", 80, 20), entry("Slow", 80, 40)]},
        {"key": "long", "entries": [entry("Fast", 0, 5, error="skipped: too long"), entry("Slow", 100, 90)]},
    ]
    common, totals, best = total_up(["Fast", "Slow"], tests)
    assert common == ["a", "b"]
    by = {t.label: t for t in totals}
    assert by["Fast"].quality == 85.0 and by["Slow"].quality == 90.0
    assert by["Slow"].total_s == 90.0 and by["Slow"].tests_answered == 3 and by["Fast"].tests_answered == 2
    assert best == "Fast"  # 85 is within 90% of 90, and faster


def answering_transport():
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        text = '{"score": 7, "reason": "ok"}' if body["model"] == "judge" else "```json\n{}\n```\n- a\n- b"
        chunks = [{"choices": [{"index": 0, "delta": {"content": text}, "finish_reason": "stop"}],
                   "usage": {"prompt_tokens": 100, "completion_tokens": 20}}]
        return httpx.Response(200, content=sse(chunks))

    return httpx.MockTransport(handler)


def test_suite_runs_every_test_and_skips_what_does_not_fit(tmp_path, monkeypatch):
    monkeypatch.setattr(race_mod, "RUNS_DIR", tmp_path)
    providers = {"fw": Provider("fw", "https://fake.test/v1", api_key="k")}
    models = [ModelSpec("Big", "fw", "big"), ModelSpec("Small", "fw", "small", context_window=32768)]
    cfg = Config(providers, models, ModelSpec("judge", "fw", "judge"), RunSettings(max_tokens=64, timeout_s=5))
    tasks = suite_tasks(load_tasks(), "genbench")
    seen = []
    result = asyncio.run(run_suite(cfg, "genbench", tasks, models, transport=answering_transport(),
                                   on_event=lambda kind, payload: seen.append(kind)))
    assert len(result.tests) == 14 and seen.count("test_begin") == 14
    long48 = next(t for t in result.tests if t["key"] == "long_context_48k")
    small = next(e for e in long48["entries"] if e["label"] == "Small")
    assert small["skipped"] and "context window" in small["error"]
    assert "long_context_48k" not in result.common and len(result.common) == 13
    assert (tmp_path / result.folder.split("/")[-1] / "suite.json").exists()


def test_suite_over_the_web(tmp_path, monkeypatch):
    monkeypatch.setattr(race_mod, "RUNS_DIR", tmp_path)
    monkeypatch.setenv("FIREWORKS_API_KEY", "fake")
    client = TestClient(create_app(transport=answering_transport()))
    r = client.get("/api/suite", params={"suite": "genbench", "models": ["GLM 5.3 Flash"], "judge": "false"})
    kinds = [block.split("\n")[0] for block in r.text.strip().split("\n\n")]
    assert kinds[0] == "event: begin" and kinds[-1] == "event: result"
    assert kinds.count("event: test_done") == 14
    runs = client.get("/api/runs").json()
    assert runs[0]["kind"] == "suite" and runs[0]["tests"] == 14
    assert client.get(f"/api/runs/{runs[0]['id']}").json()["kind"] == "suite"
