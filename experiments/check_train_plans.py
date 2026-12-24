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


def test_rollout_grades_the_answer_for_its_own_seed(tmp_path, monkeypatch):
    import training.utils as utils_mod
    import training.utils.rl.rollout as rollout_mod

    captured = {}

    async def fake_rollout(item, **kw):
        captured["messages"] = kw["message_builder"](item)
        return await kw["reward_fn"](item, {"role": "assistant", "content": "Hm.</think># Nothing useful"}, True)

    monkeypatch.setattr(rollout_mod, "single_turn_renderer_rollout", fake_rollout)
    monkeypatch.setattr(utils_mod, "build_renderer", lambda *a, **k: object())
    setup = SimpleNamespace(tokenizer=Letters(), tokenizer_id="t", sampler=SimpleNamespace(sample_with_prompt_tokens=None), sample_kwargs={})
    samples = tmp_path / "samples.jsonl"
    score = asyncio.run(tp.make_rollout_fn(setup, samples=samples)(tp.row(plans.TRAIN_FROM)))
    assert 0 < score < 0.5
    assert json.loads(samples.read_text())["reward"] == score
    assert captured["messages"][-1]["content"] == plans.build_prompt(plans.make_case(plans.TRAIN_FROM))


PLAN = "# Plan\n\n## Summary\nShort."


@pytest.mark.parametrize("content, want", [
    (f"<think># Draft\n</think>{PLAN}", PLAN),  # raw text: the sampled tokens lacked the stop marker
    (f"# Draft</think>\n\n{PLAN}<|user|>", PLAN),
    (f"<think>Hm.</think>{PLAN}<|assistant|>More.</think>{PLAN}", PLAN),  # ran on into a second plan
    ([{"type": "thinking", "thinking": "Hm."}, {"type": "text", "text": f"{PLAN}<|assistant|>More.</think>{PLAN}"}], PLAN),
    ("<think>still thinking # Plan", ""),
    ("still thinking when the limit came", ""),
    ([{"type": "thinking", "thinking": "# Draft"}, {"type": "text", "text": "\n" + PLAN}], PLAN),
])
def test_only_the_plan_is_graded(content, want):
    assert tp.answer_text({"role": "assistant", "content": content}) == want


class Letters:
    """A stand-in tokenizer: one token per character, plus GLM's markers."""

    marks = ["<|user|>", "<|observation|>", "<|endoftext|>", "<|assistant|>", "<|system|>", "<think>", "</think>",
             "<|image|>", "<|begin_of_image|>", "<|end_of_image|>", "[gMASK]", "<sop>"]

    def encode(self, text, add_special_tokens=False, **_):
        out = []
        while text:
            mark = next((m for m in self.marks if text.startswith(m)), None)
            out.append(2_000_000 + self.marks.index(mark) if mark else ord(text[0]))
            text = text[len(mark or "x"):]
        return out

    def decode(self, tokens, **_):
        return "".join(self.marks[t - 2_000_000] if t >= 2_000_000 else chr(t) for t in tokens)


@pytest.mark.parametrize("ending", ["", "<|user|>", "<|assistant|>", f"<|assistant|>more</think>{PLAN}<|user|>"])
def test_the_real_renderer_with_and_without_the_stop_marker(ending):
    from training.renderer.glm5 import GLM53FlashRenderer

    renderer = GLM53FlashRenderer(Letters(), reasoning_effort="low")
    message, _ok = renderer.parse_response(Letters().encode(f"some # thinking</think>{PLAN}{ending}"))
    assert tp.answer_text(message) == PLAN


def test_sampling_stops_at_every_turn_marker_and_keeps_only_the_first_plan(tmp_path):
    """The cookbook's real renderer and rollout, with a sampler that ends its answer the way the model did."""
    from training.renderer.glm5 import GLM53FlashRenderer

    letters, sent = Letters(), {}

    async def sampler(prompt, **kw):
        sent.update(kw)
        out = letters.encode(f"Hm.</think>{PLAN}<|assistant|>")
        return [SimpleNamespace(prompt_len=len(prompt), full_tokens=[*prompt, *out], sampling_logprobs=[-0.1] * len(out),
                                inference_logprobs=None, routing_matrices=None, finish_reason="stop", text="")]

    samples = tmp_path / "samples.jsonl"
    setup = SimpleNamespace(tokenizer=letters, tokenizer_id="t", sample_kwargs={"max_tokens": 99},
                            sampler=SimpleNamespace(sample_with_prompt_tokens=sampler))
    with pytest.MonkeyPatch.context() as mp:
        import training.utils as utils_mod
        import training.utils.rl.rollout.renderer as rollout_renderer
        mp.setattr(utils_mod, "build_renderer", lambda *a, **k: GLM53FlashRenderer(letters, reasoning_effort="low"))
        mp.setattr(rollout_renderer, "require_references", lambda refs: refs)
        run = asyncio.run(tp.make_rollout_fn(setup, samples=samples)(tp.row(plans.TRAIN_FROM)))
    assert sent["stop"] == tp.TURN_ENDS
    entry = json.loads(samples.read_text())
    assert entry["answer"] == PLAN and entry["stopped"]
    assert run.segments[0].reward == entry["reward"]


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
