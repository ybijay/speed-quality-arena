"""A racer that fails or gets stuck before its first token is retried once."""

import asyncio
import json

import httpx

import arena.race as race_mod
from arena.config import Config, ModelSpec, Provider, RunSettings
from arena.race import race
from arena.tasks import load_tasks
from fake_server import sse
from test_arena import GOOD_SUMMARY

MODELS = [ModelSpec("A", "fw", "a")]


def cfg(first_token_timeout_s=60.0):
    return Config({"fw": Provider("fw", "https://fake.test/v1", api_key="k")}, MODELS, None,
                  RunSettings(max_tokens=64, temperature=0, timeout_s=30, first_token_timeout_s=first_token_timeout_s))


def ok() -> httpx.Response:
    return httpx.Response(200, content=sse([{"choices": [{"index": 0, "delta": {"content": GOOD_SUMMARY},
                                                          "finish_reason": "stop"}]}]),
                          headers={"content-type": "text/event-stream"})


def run(handler, c=None):
    events = []
    result = asyncio.run(race(c or cfg(), load_tasks()["summarizing"], MODELS, use_judge=False,
                              transport=httpx.MockTransport(handler),
                              on_event=lambda label, kind, payload: events.append(kind)))
    return result.entries[0], events


def test_http_error_is_retried_once(tmp_path, monkeypatch):
    monkeypatch.setattr(race_mod, "RUNS_DIR", tmp_path)
    replies = iter([httpx.Response(503, json={"error": "overloaded"}), ok()])
    e, events = run(lambda request: next(replies))
    assert e.completion.error is None and e.quality is not None
    assert e.completion.retried.startswith("HTTP 503")
    assert events.count("start") == 2 and "retry" in events


def test_stuck_before_first_token_is_retried(tmp_path, monkeypatch):
    monkeypatch.setattr(race_mod, "RUNS_DIR", tmp_path)
    calls = []

    async def handler(request):
        calls.append(1)
        if len(calls) == 1:
            await asyncio.sleep(30)  # says nothing
        return ok()

    e, _ = run(handler, cfg(first_token_timeout_s=0.3))
    assert len(calls) == 2 and e.completion.error is None
    assert e.completion.retried == "no first token after 0.3s"


def test_failing_twice_says_both_reasons(tmp_path, monkeypatch):
    monkeypatch.setattr(race_mod, "RUNS_DIR", tmp_path)
    e, _ = run(lambda request: httpx.Response(429, json={"error": "rate limited"}))
    assert e.completion.error.startswith("HTTP 429") and "failed twice" in e.completion.error


def test_running_out_of_tokens_is_not_retried(tmp_path, monkeypatch):
    monkeypatch.setattr(race_mod, "RUNS_DIR", tmp_path)
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(200, content=sse([{"choices": [{"index": 0, "delta": {"content": "partial"},
                                                              "finish_reason": "length"}]}]))

    e, _ = run(handler)
    assert len(calls) == 1 and e.completion.truncated and not e.completion.retried
