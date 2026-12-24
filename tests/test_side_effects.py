import asyncio
import json

import httpx
from test_thinking import config, server, tt  # noqa: F401  (also puts experiments/ on the path)

import side_effects as se
from arena.tasks import load_tasks


def go(tmp_path, budget, judge_ok=True):
    models, inner = [], server([], judge_ok)

    async def handler(request):
        body = json.loads(request.content)
        models.append((body["model"], body.get("reasoning_effort")))
        return await inner.handle_async_request(request)

    cfg = config()
    text = asyncio.run(se.run(cfg, [load_tasks()["python_streamlit_job_parser"]], se.pair(cfg, "mine"), budget=budget,
                              folder=tmp_path, transport=httpx.MockTransport(handler)))
    return models, text


def test_races_both_models_at_low(tmp_path):
    models, text = go(tmp_path, 100)
    assert {m for m in models if m[0] != "judge"} == {("flash", "low"), ("mine", "low")}
    assert "**Average of 1**" in text
    assert (tmp_path / "summary.md").read_text(encoding="utf-8") == text


def test_stops_before_the_limit(tmp_path):
    models, text = go(tmp_path, 0.01)
    assert models == [] and "Stopped after 0 of 1" in text


def test_a_failed_judge_leaves_the_test_out_of_the_average(tmp_path):
    _models, text = go(tmp_path, 100, judge_ok=False)
    assert "judge failed" in text and "Average" not in text
