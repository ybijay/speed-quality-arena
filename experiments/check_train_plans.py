"""Offline checks for train_plans.py. Run with pytest inside the cookbook's environment (the arena's lacks it)."""

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plans  # noqa: E402
import train_plans as tp  # noqa: E402

pytest.importorskip("training.recipes.experiment.async_rl_loop_serverless")
from training.recipes.experiment import async_rl_loop_serverless as loop  # noqa: E402


@pytest.mark.parametrize("smoke", [True, False])
def test_config_is_free_and_valid(tmp_path, smoke):
    config = tp.make_config(tmp_path, smoke=smoke)
    assert config.training_tier == "free"
    loop._validate_config(config)


def test_renderer_is_registered():
    import training.renderer.glm53_flash_effort  # noqa: F401
    from training.renderer import is_renderer_registered

    assert is_renderer_registered(tp.RENDERER)


def test_watched_plans_are_not_the_final_test_or_practice():
    assert not set(tp.PROGRESS_SEEDS) & (set(range(1, 9)) | set(range(101, 201)))
    assert max(tp.PROGRESS_SEEDS) < plans.TRAIN_FROM


def test_metric_counts_only_perfect_plans_and_drops_as_wrong():
    run = lambda r: SimpleNamespace(segments=[SimpleNamespace(reward=r)])  # noqa: E731
    assert tp.fully_right([], [[run(1.0), run(0.45)], [None, run(1.0)]])["eval/accuracy"] == 0.5


def test_train_passes_practice_rows_and_saves_the_result(tmp_path, monkeypatch):
    seen = {}

    def fake_main(config, **kw):
        seen.update(kw, config=config)
        return {"steps": 2, "training_session": "s", "final_sampler_snapshot": "x/snap"}

    monkeypatch.setattr(loop, "main", fake_main)
    tp.train(tmp_path, smoke=True)
    assert [r["seed"] for r in seen["rows"]] == list(range(plans.TRAIN_FROM, plans.TRAIN_FROM + 8))
    assert seen["config"].training_tier == "free"
    assert json.loads((tmp_path / "result.json").read_text())["steps"] == 2


def test_rollout_grades_the_answer_for_its_own_seed(monkeypatch):
    import training.renderer as renderer_mod
    import training.utils as utils_mod
    import training.utils.rl.rollout as rollout_mod

    captured = {}

    async def fake_rollout(item, **kw):
        captured["messages"] = kw["message_builder"](item)
        return await kw["reward_fn"](item, {"role": "assistant", "content": "# Nothing useful"}, True)

    monkeypatch.setattr(rollout_mod, "single_turn_renderer_rollout", fake_rollout)
    monkeypatch.setattr(utils_mod, "build_renderer", lambda *a, **k: object())
    assert renderer_mod.get_text_content({"role": "assistant", "content": "x"}) == "x"
    setup = SimpleNamespace(tokenizer=None, tokenizer_id="t", sampler=SimpleNamespace(sample_with_prompt_tokens=None), sample_kwargs={})
    score = asyncio.run(tp.make_rollout_fn(setup)(tp.row(plans.TRAIN_FROM)))
    assert 0 < score < 0.5
    assert captured["messages"][-1]["content"] == plans.build_prompt(plans.make_case(plans.TRAIN_FROM))


def test_promote_picks_the_final_checkpoint(monkeypatch):
    import fireworks.training.sdk as sdk

    calls = []

    class Client:
        def __init__(self, api_key): ...
        def list_training_session_checkpoints(self, session):
            base = "accounts/me/trainingSessions/s/checkpoints/"
            return [{"name": base + "plans-step-0", "promotable": True}, {"name": base + "plans-step-2", "promotable": True}]
        def promote_session_checkpoint(self, **kw):
            calls.append(kw)

    monkeypatch.setattr(sdk, "FireworksClient", Client)
    monkeypatch.setenv("FIREWORKS_API_KEY", "k")
    name = tp.promote({"training_session": "accounts/me/trainingSessions/s", "final_sampler_snapshot": "a/plans-step-2"}, "plans-1")
    assert name == "accounts/me/models/plans-1"
    assert calls[0]["name"].endswith("plans-step-2")
