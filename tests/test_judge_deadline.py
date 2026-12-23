"""The judge gives up on time, so a card never sits at "grading" for minutes."""

import asyncio
import json
import time

import httpx

from arena.config import Config, ModelSpec, Provider, RunSettings
from arena.judge import judge
from arena.race import race
from arena.tasks import load_tasks
from test_arena import GOOD_SUMMARY

import arena.race as race_mod

JUDGE = ModelSpec("judge", "fw", "judge-model")


def cfg(judge_timeout_s: float) -> Config:
    return Config({"fw": Provider("fw", "https://fake.test/v1", api_key="k")}, [ModelSpec("A", "fw", "a")], JUDGE,
                  RunSettings(max_tokens=64, temperature=0, timeout_s=600, judge_timeout_s=judge_timeout_s))


calls = []


async def handler(request: httpx.Request) -> httpx.Response:
    """Racer "a" answers at once. The judge keeps thinking, a token every 50 ms, and never stops,
    so httpx's own (inactivity) timeout never fires."""
    model = json.loads(request.content)["model"]
    calls.append(model)

    async def stream():
        if model == "a":
            chunk = {"choices": [{"index": 0, "delta": {"content": GOOD_SUMMARY}, "finish_reason": "stop"}]}
            yield f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode()
            return
        while True:
            yield f"data: {json.dumps({'choices': [{'index': 0, 'delta': {'reasoning_content': 'hmm '}}]})}\n\n".encode()
            await asyncio.sleep(0.05)

    return httpx.Response(200, content=stream(), headers={"content-type": "text/event-stream"})


def test_a_judge_that_never_finishes_gives_up_at_the_deadline():
    calls.clear()

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await judge(client, cfg(0.5), load_tasks()["summarizing"], GOOD_SUMMARY)

    t0 = time.perf_counter()
    verdict = asyncio.run(go())
    assert time.perf_counter() - t0 < 3
    assert verdict.score is None and "longer than 0.5s" in verdict.reason
    assert calls == ["judge-model"]  # no retry after running out of time


def test_race_shows_judging_and_keeps_the_rubric_score(tmp_path, monkeypatch):
    monkeypatch.setattr(race_mod, "RUNS_DIR", tmp_path)
    c = cfg(0.5)
    events = []
    result = asyncio.run(race(c, load_tasks()["summarizing"], c.models, use_judge=True,
                              transport=httpx.MockTransport(handler),
                              on_event=lambda label, kind, payload: events.append(kind)))
    e = result.entries[0]
    assert events.index("judging") < events.index("graded")
    assert e.judge_score is None and "longer than" in e.judge_reason
    assert e.auto_score is not None and e.quality == e.auto_score  # rubric alone, as the card says


def test_stop_while_judging_keeps_the_rubric_score(tmp_path, monkeypatch):
    monkeypatch.setattr(race_mod, "RUNS_DIR", tmp_path)
    c = cfg(60)

    async def go():
        stop = asyncio.Event()

        def on_event(label, kind, payload):
            if kind == "judging":
                asyncio.get_running_loop().call_later(0.2, stop.set)

        return await asyncio.wait_for(race(c, load_tasks()["summarizing"], c.models, use_judge=True, stop=stop,
                                           transport=httpx.MockTransport(handler), on_event=on_event), 10)

    result = asyncio.run(go())
    e = result.entries[0]
    assert result.stopped and not e.completion.error
    assert e.quality == e.auto_score and e.judge_reason == "judge stopped" and result.best == "A"


def test_entries_record_how_the_rubric_was_made(tmp_path, monkeypatch):
    monkeypatch.setattr(race_mod, "RUNS_DIR", tmp_path)
    c = Config(cfg(1).providers, cfg(1).models, None, cfg(1).run)
    result = asyncio.run(race(c, load_tasks()["summarizing"], c.models, use_judge=False,
                              transport=httpx.MockTransport(handler)))
    e = result.entries[0]
    assert e.rubric_mode in ("mean", "accuracy", "quality") and e.rubric_accuracy is not None
    assert not e.judged and e.quality == e.auto_score


def test_score_survives_unescaped_quotes_in_the_reason():
    from arena.judge import parse_verdict

    score, reason = parse_verdict('{"score": 4, "reason": "q5 wrongly gives "embed" instead of "too-small", so it fails"}')
    assert score == 4 and '"embed"' in reason
    assert parse_verdict("The score is unclear")[0] is None
