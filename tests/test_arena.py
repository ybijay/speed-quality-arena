import asyncio

import httpx
import pytest

from arena.client import split_think, stream_chat
from arena.config import Config, ModelSpec, Provider, RunSettings
from arena.judge import parse_verdict
from arena.client import Completion
from arena.race import Entry, combine, pick_best, race
from arena.tasks import auto_grade, load_tasks

from fake_server import make_transport

GOOD_SUMMARY = """- Checkout was degraded for 47 minutes on Dec 9 after a payments-api deploy.
- Root cause: the database connection pool was raised to 80 per pod, exceeding Postgres's 1,500 connection limit at full scale.
- About 2,300 customers saw failed checkouts, costing an estimated $86,000; no data was lost.
- The team fixed it by rolling back the release after scaling down failed.
- Main follow-up: put PgBouncer in front of pg-east-1 so pods share a bounded pool."""

BAD_SUMMARY = "Here is a summary: there was an outage and it got fixed."


def cfg_with(models: list[ModelSpec], judge: ModelSpec | None = None) -> Config:
    providers = {"fw": Provider("fw", "https://fake.test/v1", api_key="k", api_key_env="FIREWORKS_API_KEY")}
    return Config(providers, models, judge, RunSettings(max_tokens=512, temperature=0.0, timeout_s=10))


def test_stream_chat_parses_answer_reasoning_usage_and_cost():
    spec = ModelSpec("A", "fw", "model-a", price_in=1.0, price_out=2.0)
    cfg = cfg_with([spec])
    seen = []

    async def go():
        async with httpx.AsyncClient(transport=make_transport({"model-a": "hello world"}, reasoning="hmm")) as client:
            return await stream_chat(client, cfg.providers["fw"], spec, [{"role": "user", "content": "hi"}],
                                     max_tokens=10, temperature=0, timeout_s=5,
                                     on_event=lambda kind, text: seen.append(kind))

    out = asyncio.run(go())
    assert out.error is None
    assert out.answer == "hello world"
    assert out.reasoning == "hmm"
    assert out.ttft_s is not None and out.first_answer_s is not None
    assert (out.prompt_tokens, out.completion_tokens) == (1000, 200)
    assert out.cost_usd == pytest.approx((1000 * 1.0 + 200 * 2.0) / 1e6)
    assert seen[0] == "reasoning" and "answer" in seen
    assert not out.tokens_estimated


def test_missing_key_is_reported_not_sent():
    spec = ModelSpec("A", "fw", "model-a")
    provider = Provider("fw", "https://fake.test/v1", api_key=None, api_key_env="FIREWORKS_API_KEY")

    async def go():
        async with httpx.AsyncClient(transport=make_transport({})) as client:
            return await stream_chat(client, provider, spec, [], max_tokens=1, temperature=0, timeout_s=1)

    assert "FIREWORKS_API_KEY" in asyncio.run(go()).error


def test_http_error_is_captured():
    spec = ModelSpec("A", "fw", "nope")
    cfg = cfg_with([spec])

    async def go():
        async with httpx.AsyncClient(transport=make_transport({})) as client:
            return await stream_chat(client, cfg.providers["fw"], spec, [], max_tokens=1, temperature=0, timeout_s=1)

    assert asyncio.run(go()).error.startswith("HTTP 404")


def test_split_think():
    assert split_think("<think>plan</think>\nAnswer") == ("Answer", "<think>plan</think>")


def test_tasks_load_and_summary_rubric_separates_good_from_bad(tmp_path):
    tasks = load_tasks()
    assert {"coding", "reasoning", "summarizing"} <= set(tasks)
    assert len([t for t in tasks.values() if t.suite == "genbench"]) == 14
    task = tasks["summarizing"]
    good = auto_grade(task, GOOD_SUMMARY, tmp_path / "good")
    bad = auto_grade(task, BAD_SUMMARY, tmp_path / "bad")
    assert good.score >= 90, good.checks
    assert bad.score < 30


def test_parse_verdict():
    assert parse_verdict('Sure. {"score": 8, "reason": "ok"}') == (8.0, "ok")
    assert parse_verdict('{"score": 14}')[0] == 10.0
    assert parse_verdict("no json")[0] is None


def test_combine_and_best_pick():
    assert combine(80, 6) == 70.0
    assert combine(80, None) == 80
    fast_ok = Entry(Completion("fast", "m1", "fw", total_s=2.0), quality=85)
    slow_top = Entry(Completion("slow", "m2", "fw", total_s=9.0), quality=92)
    fast_bad = Entry(Completion("faster", "m3", "fw", total_s=1.0), quality=40)
    assert pick_best([fast_ok, slow_top, fast_bad]) == "fast"


def test_race_end_to_end(tmp_path, monkeypatch):
    import arena.race as race_mod

    monkeypatch.setattr(race_mod, "RUNS_DIR", tmp_path)
    models = [ModelSpec("Good", "fw", "good"), ModelSpec("Bad", "fw", "bad")]
    judge = ModelSpec("judge", "fw", "judge-model")
    cfg = cfg_with(models, judge)
    transport = make_transport({"good": GOOD_SUMMARY, "bad": BAD_SUMMARY}, judge_reply='{"score": 9, "reason": "fine"}')
    events = []
    result = asyncio.run(race(cfg, load_tasks()["summarizing"], models, transport=transport,
                              on_event=lambda label, kind, payload: events.append((label, kind))))
    by = {e.completion.label: e for e in result.entries}
    assert by["Good"].quality > by["Bad"].quality
    assert by["Good"].judge_score == 9.0
    assert result.best == "Good"
    assert (tmp_path / result.folder.split("/")[-1] / "results.json").exists()
    assert ("Good", "start") in events and ("Good", "graded") in events


def test_router_served_model_is_recorded_and_priced():
    spec = ModelSpec("Nexus Auto", "fw", "auto", served_prices={"glm-5p3": [1.0, 2.0]})
    cfg = cfg_with([spec])

    def handler(request: httpx.Request) -> httpx.Response:
        from fake_server import sse
        chunks = [
            {"model": "accounts/fireworks/models/glm-5p3", "choices": [{"index": 0, "delta": {"content": "pong"}}]},
            {"model": "accounts/fireworks/models/glm-5p3", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
             "usage": {"prompt_tokens": 1000, "completion_tokens": 200}},
        ]
        return httpx.Response(200, content=sse(chunks), headers={"content-type": "text/event-stream"})

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await stream_chat(client, cfg.providers["fw"], spec, [], max_tokens=5, temperature=0, timeout_s=5)

    out = asyncio.run(go())
    assert out.served_model == "accounts/fireworks/models/glm-5p3"
    assert out.cost_usd == pytest.approx((1000 * 1.0 + 200 * 2.0) / 1e6)

    spec.served_prices = {"glm-5p3": [9.0, 9.0], "glm": [1.0, 2.0]}
    chunks_model = "glm-5p3-ultrafast"
    def handler2(request):
        from fake_server import sse
        return httpx.Response(200, content=sse([{"model": chunks_model, "choices": [{"index": 0, "delta": {"content": "x"}, "finish_reason": "stop"}],
                                                 "usage": {"prompt_tokens": 1000, "completion_tokens": 200}}]),
                              headers={"content-type": "text/event-stream"})
    async def go2():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler2)) as client:
            return await stream_chat(client, cfg.providers["fw"], spec, [], max_tokens=5, temperature=0, timeout_s=5)
    out = asyncio.run(go2())
    assert out.cost_usd == pytest.approx((1000 * 9.0 + 200 * 9.0) / 1e6)


def test_arena_toml_has_nexus_auto():
    from arena.config import load_config
    cfg = load_config()
    spec = cfg.find("Nexus Auto")
    assert spec is not None and spec.model == "auto"
    assert cfg.provider_for(spec).api_key_env == "NEXUS_API_KEY"


def test_split_think_with_only_a_closing_tag():
    answer, thoughts = split_think("Let me trace q1... ```\n[1]\n```\n</think>\n```json\n{\"q1\": 2}\n```")
    assert answer == '```json\n{"q1": 2}\n```'
    assert "trace q1" in thoughts


def test_truncated_reasoning_is_flagged():
    spec = ModelSpec("A", "fw", "model-a", max_tokens=99)
    cfg = cfg_with([spec])
    sent = {}

    def handler(request: httpx.Request) -> httpx.Response:
        import json as _json
        from fake_server import sse
        sent.update(_json.loads(request.content))
        chunks = [{"choices": [{"index": 0, "delta": {"reasoning_content": "thinking " * 50}}]},
                  {"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]}]
        return httpx.Response(200, content=sse(chunks))

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await stream_chat(client, cfg.providers["fw"], spec, [], max_tokens=16384, temperature=0, timeout_s=5)

    out = asyncio.run(go())
    assert sent["max_tokens"] == 99  # the model's own limit wins
    assert out.truncated and out.answer == "" and out.reasoning


def test_reasoning_effort_is_sent_only_when_set():
    sent = []

    def handler(request: httpx.Request) -> httpx.Response:
        import json as _json
        from fake_server import sse
        sent.append(_json.loads(request.content))
        return httpx.Response(200, content=sse([{"choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}]}]))

    async def go(spec):
        cfg = cfg_with([spec])
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            await stream_chat(client, cfg.providers["fw"], spec, [], max_tokens=10, temperature=0, timeout_s=5)

    asyncio.run(go(ModelSpec("A", "fw", "a", reasoning_effort="low")))
    asyncio.run(go(ModelSpec("B", "fw", "b")))
    assert sent[0]["reasoning_effort"] == "low" and "reasoning_effort" not in sent[1]


def test_local_models_warm_up_before_the_race(tmp_path, monkeypatch):
    import json as _json

    import arena.race as race_mod
    from fake_server import sse

    monkeypatch.setattr(race_mod, "RUNS_DIR", tmp_path)
    order = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/generate":
            order.append(("warmup", _json.loads(request.content)["model"]))
            return httpx.Response(200, json={"done": True})
        model = _json.loads(request.content)["model"]
        order.append(("chat", model))
        return httpx.Response(200, content=sse([{"choices": [{"index": 0, "delta": {"content": GOOD_SUMMARY}, "finish_reason": "stop"}]}]))

    providers = {
        "fw": Provider("fw", "https://fake.test/v1", api_key="k"),
        "ollama": Provider("ollama", "http://blueboy.test:11434/v1", stream_usage_option=True, warmup="ollama"),
    }
    models = [ModelSpec("Hosted", "fw", "hosted"), ModelSpec("Local", "ollama", "qwen")]
    cfg = Config(providers, models, None, RunSettings(max_tokens=64, temperature=0, timeout_s=5))
    events = []
    result = asyncio.run(race(cfg, load_tasks()["summarizing"], models, use_judge=False,
                              transport=httpx.MockTransport(handler),
                              on_event=lambda label, kind, payload: events.append((label, kind))))
    assert order[0] == ("warmup", "qwen")  # loaded before anyone started
    assert {o for o in order[1:]} == {("chat", "hosted"), ("chat", "qwen")}
    by = {e.completion.label: e.completion for e in result.entries}
    assert by["Local"].load_s is not None and by["Hosted"].load_s is None
    assert events.index(("Local", "warmed")) < events.index(("Hosted", "start"))
    assert result.judge == ""  # judging off is recorded, so the page says "No judge"


def test_failed_judge_is_retried_once_after_the_others(tmp_path, monkeypatch):
    import json as _json

    import arena.race as race_mod
    from fake_server import sse

    monkeypatch.setattr(race_mod, "RUNS_DIR", tmp_path)
    log = []
    judge_replies = {"A": iter(["no json here", '{"score": 6, "reason": "fine"}']),
                     "B": iter(['{"score": 9, "reason": "good"}']),
                     "C": iter(["nope", "still nope"])}

    def handler(request: httpx.Request) -> httpx.Response:
        body = _json.loads(request.content)
        if body["model"] == "judge":
            who = next(k for k in judge_replies if f"answer from {k}" in body["messages"][0]["content"])
            log.append(who)
            text = next(judge_replies[who])
        else:
            text = GOOD_SUMMARY + f"\nanswer from {body['model']}"
        return httpx.Response(200, content=sse([{"choices": [{"index": 0, "delta": {"content": text}, "finish_reason": "stop"}]}]))

    models = [ModelSpec(x, "fw", x) for x in "ABC"]
    cfg = cfg_with(models, ModelSpec("judge", "fw", "judge"))
    events = []
    result = asyncio.run(race(cfg, load_tasks()["summarizing"], models, use_judge=True,
                              transport=httpx.MockTransport(handler),
                              on_event=lambda label, kind, payload: events.append((label, kind))))
    by = {e.completion.label: e for e in result.entries}
    assert sorted(log[:3]) == ["A", "B", "C"] and sorted(log[3:]) == ["A", "C"]  # retries come after every first try
    assert by["A"].judge_score == 6.0 and by["B"].judge_score == 9.0
    assert by["C"].judge_score is None and "failed twice" in by["C"].judge_reason
    assert by["C"].quality == by["C"].auto_score
    assert not any(e.judge_retry_pending for e in result.entries)
    assert events.count(("A", "graded")) == 2 and events.count(("B", "graded")) == 1
    assert result.judge == "judge"  # no label in this config: the model id's last part


def test_no_answer_is_not_judged(tmp_path, monkeypatch):
    import json as _json

    import arena.race as race_mod
    from fake_server import sse

    monkeypatch.setattr(race_mod, "RUNS_DIR", tmp_path)
    judged = []

    def handler(request: httpx.Request) -> httpx.Response:
        if _json.loads(request.content)["model"] == "judge":
            judged.append(1)
        return httpx.Response(200, content=sse([{"choices": [{"index": 0, "delta": {"reasoning_content": "thinking..."},
                                                              "finish_reason": "length"}]}]))

    models = [ModelSpec("A", "fw", "a")]
    cfg = cfg_with(models, ModelSpec("judge", "fw", "judge"))
    result = asyncio.run(race(cfg, load_tasks()["summarizing"], models, use_judge=True,
                              transport=httpx.MockTransport(handler)))
    e = result.entries[0]
    assert judged == [] and e.completion.truncated and e.judge_score is None and e.judge_reason == ""


def test_parse_verdict_survives_braces_in_the_reason():
    reply = 'Looking at `{"a": 1}`...\n{"score": 9, "reason": "uses st.session_state[\'x\'] and an f-string {x} correctly"}'
    assert parse_verdict(reply) == (9.0, "uses st.session_state['x'] and an f-string {x} correctly")
    assert parse_verdict('```json\n{\n  "score": 7,\n  "reason": "ok"\n}\n```')[0] == 7.0


def test_scoreboard_ranks_by_quality_then_time_with_unfinished_last():
    from arena.cli import rank_key

    def e(label, quality, total, truncated=False, error=None):
        return Entry(Completion(label, label, "fw", total_s=total, truncated=truncated, error=error), quality=quality)

    entries = [e("fast-ok", 90, 10), e("slow-top", 100, 100), e("cut-off", 95, 5, truncated=True),
               e("failed", None, 1, error="HTTP 500"), e("tie-slower", 90, 20)]
    assert [x.completion.label for x in sorted(entries, key=rank_key)] == [
        "slow-top", "fast-ok", "tie-slower", "cut-off", "failed"]


def test_judge_has_a_display_name():
    from arena.config import load_config
    from arena.race import judge_name
    assert judge_name(load_config()) == "GLM 5.3"
