"""Strata: /health warm-up, not-ready fail-fast, per-model request extras, stream_options fallback."""

import asyncio
import json

import httpx
import pytest

from arena.client import stream_chat
from arena.config import Config, ConfigError, ModelSpec, Provider, RunSettings, _warmup_kind, load_config
from arena.race import race
from arena.tasks import load_tasks
from arena.warmup import warm_up
from fake_server import sse
from test_arena import GOOD_SUMMARY

STRATA = Provider("strata", "http://127.0.0.1:18100/v1", stream_usage_option=True, warmup="health")
QWEN4 = ModelSpec("Qwen4", "strata", "qwen4-35b-a3b-q4_k_m", context_window=65536)


def answer(text: str = "ok") -> httpx.Response:
    return httpx.Response(200, content=sse([{"choices": [{"index": 0, "delta": {"content": text}, "finish_reason": "stop"}]}]),
                          headers={"content-type": "text/event-stream"})


def test_warmup_kinds():
    assert _warmup_kind(True) == "ollama" and _warmup_kind("health") == "health"
    assert _warmup_kind(False) is None and _warmup_kind("none") is None
    with pytest.raises(ConfigError):
        _warmup_kind("bogus")


def test_arena_toml_races_qwen4_on_strata():
    cfg = load_config()
    qwen4 = next(m for m in cfg.models if m.provider == "strata")
    assert qwen4.enabled and qwen4.context_window == 65536 and qwen4.model == "qwen4-35b-a3b-q4_k_m"
    assert cfg.providers["strata"].warmup == "health"
    assert cfg.providers["ollama"].warmup == "ollama"
    assert not next(m for m in cfg.models if m.provider == "ollama").enabled


def test_health_warmup_waits_until_loaded(monkeypatch):
    import arena.warmup as w
    monkeypatch.setattr(w, "HEALTH_POLL_S", 0)
    replies = iter([{"loaded": False}, {"loaded": False}, {"status": "ok", "loaded": True}])
    seen = []

    def handler(request):
        seen.append(str(request.url))
        return httpx.Response(200, json=next(replies))

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await warm_up(client, STRATA, QWEN4, timeout_s=60)

    result = asyncio.run(go())
    assert result.error is None and result.load_s is not None
    assert seen == ["http://127.0.0.1:18100/health"] * 3


def test_strata_not_up_fails_fast_without_sending_the_prompt(tmp_path, monkeypatch):
    import arena.race as race_mod
    monkeypatch.setattr(race_mod, "RUNS_DIR", tmp_path)
    chats = []

    def handler(request):
        if request.url.host == "127.0.0.1":
            raise httpx.ConnectError("connection refused", request=request)
        chats.append(json.loads(request.content)["model"])
        return answer(GOOD_SUMMARY)

    providers = {"fw": Provider("fw", "https://fake.test/v1", api_key="k"), "strata": STRATA}
    models = [ModelSpec("Hosted", "fw", "hosted"), QWEN4]
    cfg = Config(providers, models, None, RunSettings(max_tokens=64, temperature=0, timeout_s=5))
    result = asyncio.run(race(cfg, load_tasks()["summarizing"], models, use_judge=False,
                              transport=httpx.MockTransport(handler)))
    by = {e.completion.label: e.completion for e in result.entries}
    assert chats == ["hosted"]
    assert by["Qwen4"].error.startswith("not ready:") and "tunnel" in by["Qwen4"].error
    assert by["Hosted"].error is None
    assert result.best == "Hosted"


def test_extra_body_is_merged_into_the_request():
    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        return answer()

    spec = ModelSpec("Q", "strata", "q", extra_body={"chat_template_kwargs": {"enable_thinking": False}})

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await stream_chat(client, STRATA, spec, [], max_tokens=10, temperature=0, timeout_s=5)

    asyncio.run(go())
    assert sent[0]["chat_template_kwargs"] == {"enable_thinking": False}


def test_server_that_rejects_stream_options_is_retried_without_it():
    sent = []

    def handler(request):
        body = json.loads(request.content)
        sent.append(body)
        if "stream_options" in body:
            return httpx.Response(400, json={"error": "unknown field stream_options"})
        return answer("hello there")

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await stream_chat(client, STRATA, QWEN4, [], max_tokens=10, temperature=0, timeout_s=5)

    completion = asyncio.run(go())
    assert len(sent) == 2 and "stream_options" not in sent[1]
    assert completion.error is None and completion.answer == "hello there"


def test_suite_averages_survive_a_model_that_answered_nothing():
    from arena.suite import total_up

    def e(label, quality, error=None):
        return {"label": label, "quality": quality, "error": error, "total_s": 2.0, "ttft_s": 0.5,
                "tokens_per_sec": 50.0, "cost_usd": 0.0, "truncated": False}

    tests = [{"key": k, "entries": [e("A", 80), e("Qwen4", None, "not ready: down")]} for k in ("t1", "t2")]
    common, totals, best = total_up(["A", "Qwen4"], tests)
    assert common == ["t1", "t2"] and best == "A"
    assert {t.label: t.tests_answered for t in totals} == {"A": 2, "Qwen4": 0}
