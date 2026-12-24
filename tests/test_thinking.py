import asyncio
import json
import sys
from pathlib import Path

import httpx
import pytest

from arena.config import Config, ModelSpec, Provider
from arena.tasks import load_tasks

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import thinking_test as tt  # noqa: E402
from fake_server import sse  # noqa: E402


def config():
    provider = Provider("fireworks", "http://fake/v1", api_key="k", api_key_env="K")
    flash = ModelSpec("GLM 5.3 Flash", "fireworks", "flash", price_in=0.15, price_out=0.50)
    return Config({"fireworks": provider}, [flash], ModelSpec("GLM 5.3", "fireworks", "judge", price_in=1.4, price_out=4.4))


def server(seen, judge_ok=True):
    def handler(request):
        body = json.loads(request.content)
        if body["model"] == "judge":
            text, tokens = ('{"score": 9, "reason": "fine"}' if judge_ok else "no verdict"), 100
        else:
            effort = body.get("reasoning_effort")
            seen.append(effort)
            text, tokens = "print('hi')", {None: 30000, "high": 9000, "low": 1500}[effort]
        return httpx.Response(200, content=sse([
            {"choices": [{"index": 0, "delta": {"reasoning_content": "hmm " * 20}}]},
            {"choices": [{"index": 0, "delta": {"content": text}, "finish_reason": "stop"}],
             "usage": {"prompt_tokens": 100, "completion_tokens": tokens}}]))
    return httpx.MockTransport(handler)


def go(tmp_path, seen, budget, repeats=2, judge_ok=True):
    task = load_tasks()["python_streamlit_job_parser"]
    return asyncio.run(tt.run(config(), [task], repeats=repeats, budget=budget, full=True, folder=tmp_path,
                              transport=server(seen, judge_ok)))


def test_sends_each_setting_and_saves(tmp_path):
    seen = []
    rows, text = go(tmp_path, seen, 100)
    assert sorted(map(str, seen)) == ["None", "None", "high", "high", "low", "low"]
    assert {r.setting: r.tokens for r in rows} == {"default": 30000, "high": 9000, "low": 1500}
    assert all(r.judge == 9 for r in rows)
    assert (tmp_path / "summary.md").read_text(encoding="utf-8") == text
    assert len(json.loads((tmp_path / "rows.json").read_text())) == 6


def test_stops_before_the_budget_could_be_passed(tmp_path):
    seen = []
    rows, text = go(tmp_path, seen, 0.01)
    assert rows == [] and seen == []
    assert "Stopped after 0 of 2" in text


def test_failed_judge_is_charged_in_full_and_left_out(tmp_path):
    rows, text = go(tmp_path, [], 100, repeats=1, judge_ok=False)
    task = load_tasks()["python_streamlit_job_parser"]
    assert all(r.quality is None for r in rows)
    assert all(r.cost_usd >= 2 * tt.judge_ceiling(config(), True, task) for r in rows)
    assert "nothing to compare" in text


def row(setting, quality, seconds, test="t", repeat=1):
    return tt.Row(test, repeat, setting, seconds, 100, 0.5, quality, quality, None, False, None, 0.0)


@pytest.mark.parametrize("low,seconds,expected", [(96, 30, '"low" passes'), (90, 30, "No setting passes"),
                                                  (100, 60, "No setting passes")])
def test_verdict_rule(low, seconds, expected):
    rows = [row("default", 100, 100), row("high", 100, 80), row("low", low, seconds)]
    assert expected in tt.verdict(tt.summarize(rows), full=True)


def test_race_missing_one_score_counts_for_nobody():
    rows = [row("default", 100, 100), row("high", 100, 80), row("low", 100, 30),
            row("default", 0, 100, repeat=2), row("high", 0, 80, repeat=2), row("low", None, 30, repeat=2)]
    assert tt.summarize(rows)["default"]["quality"] == 100
