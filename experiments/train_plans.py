"""Train GLM 5.3 Flash to get long project plans right at its low thinking setting, on Fireworks' free tier.

Runs in the environment of the Fireworks cookbook (https://github.com/fw-ai-external/cookbook), not the arena's,
on Linux, macOS or WSL: from its training/ folder, `pip install -e .`, then

    python /path/to/experiments/train_plans.py --check             # offline: show the settings and one example
    python /path/to/experiments/train_plans.py --smoke             # a tiny free run, to prove the setup works
    python /path/to/experiments/train_plans.py --model-id plans-1  # the real free run

The model writes several plans for each set of practice notes, plans.reward scores them, and training favors
the better ones (reinforcement learning). The tier is fixed to "free": there's no option here to pay.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plans import TRAIN_FROM, build_prompt, grade, make_case, reward  # noqa: E402

BASE_MODEL = "accounts/fireworks/models/glm-5p3-flash"
TOKENIZER = "zai-org/GLM-5.3-Flash"
RENDERER = "glm53_flash_low"  # adds the same line to the prompt as reasoning_effort "low" does when serving
TIER = "free"
TURN_ENDS = ["<|user|>", "<|observation|>", "<|assistant|>", "<|endoftext|>"]  # the API takes at most 4
NEXT_TURN = re.compile("|".join(map(re.escape, TURN_ENDS)))
PROGRESS_SEEDS = range(201, 233)  # watched during training; the before-and-after plans (101-200) stay unseen


def row(seed: int) -> dict:
    return {"seed": seed, "messages": [{"role": "user", "content": build_prompt(make_case(seed))}]}


def fully_right(_rows, runs) -> dict[str, float]:
    """The share of plans with nothing wrong. A dropped sample counts as wrong."""
    expected = sum(len(per_row) for per_row in runs)
    rewards = [run.segments[0].reward for per_row in runs for run in per_row if run is not None]
    return {"eval/accuracy": sum(r >= 1.0 for r in rewards) / expected if expected else 0.0,
            "eval/mean_reward": sum(rewards) / expected if expected else 0.0,
            "eval/samples": float(len(rewards))}


def answer_text(message) -> str:
    """The plan alone, as an app would receive it: no thinking, and nothing if the thinking never ended.

    The renderer hands back the raw text, thinking included, when it finds none of its own stop markers.
    Only the first turn counts: anything after a turn marker isn't part of the answer.
    """
    content = message["content"]
    if not isinstance(content, str):
        text = "".join(p["text"] for p in content if p["type"] == "text")
        return NEXT_TURN.split(text)[0].strip()
    _thinking, ended, answer = NEXT_TURN.split(content)[0].partition("</think>")
    return answer.strip() if ended else ""


def turn_ends(tokenizer) -> list[int]:
    """The markers that end an answer. The renderer's own list lacks <|assistant|>, which the model often uses
    here: without it, most answers in the first real run went on into a second plan."""
    ids = [tokenizer.encode(mark, add_special_tokens=False) for mark in TURN_ENDS]
    if any(len(i) != 1 for i in ids):
        raise RuntimeError(f"{TOKENIZER} no longer has all of these as single tokens: {TURN_ENDS}")
    return [i[0] for i in ids]


def make_rollout_fn(setup, *, samples: Path | None = None):
    """One plan per call, graded against the answer its seed gives, and kept in the samples file."""
    from training.utils import build_renderer, prepare_sampling_messages
    from training.utils.rl.rollout import single_turn_renderer_rollout

    renderer = build_renderer(setup.tokenizer, setup.tokenizer_id, RENDERER, load_image_processor=False)
    stop = turn_ends(setup.tokenizer)

    async def score(item: dict, message, parsed: bool) -> float:
        case, answer = make_case(item["seed"]), answer_text(message)
        points = reward(case, answer)
        if samples:
            stopped = parsed or bool(NEXT_TURN.search(str(message["content"])))
            failed = [name for name, ok in grade(case, answer).items() if not ok]
            entry = {"seed": item["seed"], "reward": points, "failed": failed, "stopped": stopped, "answer": answer}
            with samples.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
        return points

    async def rollout(item: dict):
        return await single_turn_renderer_rollout(
            item, renderer=renderer, sample_with_prompt_tokens=setup.sampler.sample_with_prompt_tokens,
            message_builder=lambda r: prepare_sampling_messages(r["messages"]), reward_fn=score,
            sample_kwargs=setup.sample_kwargs, tokenizer=setup.tokenizer, stop=stop)

    return rollout


def make_config(run_dir: Path, *, smoke: bool):
    from training.recipes.experiment.async_rl_loop_serverless import Config
    from training.utils import WandBConfig

    return Config(
        base_model=BASE_MODEL, tokenizer_model=TOKENIZER, training_tier=TIER,
        max_rows=8 if smoke else 256, prompt_groups_per_step=4 if smoke else 16, completions_per_prompt=4,
        min_group_size=2, max_concurrency_rollout_sample=32,
        # In the 80-plan "before" test 40 of the 42 right answers fit in 8,192 tokens, but only 22 fit in 4,096.
        # An answer still thinking at the limit is graded as empty.
        max_completion_tokens=8192, max_seq_len=12288, temperature=1.0, learning_rate=1e-4, lora_rank=16, lora_alpha=32, weight_decay=0.0,
        snapshot_prefix="plans", log_path=str(run_dir), metrics_file=str(run_dir / "metrics.jsonl"),
        wandb=WandBConfig(entity=None, project="plans"))


def promote(result: dict, model_id: str) -> str:
    """Keep the final checkpoint as a model on the account. Must happen before the session's files expire."""
    from fireworks.training.sdk import FireworksClient

    client = FireworksClient(api_key=os.environ["FIREWORKS_API_KEY"])
    snapshot = result["final_sampler_snapshot"].split("/")[-1]
    found = [c for c in client.list_training_session_checkpoints(result["training_session"])
             if c.get("promotable") and c["name"].endswith(snapshot)]
    if not found:
        raise RuntimeError(f"no promotable checkpoint matches {snapshot!r} in {result['training_session']}")
    client.promote_session_checkpoint(name=found[0]["name"], output_model_id=model_id, base_model=BASE_MODEL)
    return found[0]["name"].split("/trainingSessions/")[0] + f"/models/{model_id}"


def close_session(session: str) -> None:
    """Free the account's one free-run slot now instead of waiting for the session to expire."""
    from fireworks.training.sdk import FireworksClient

    FireworksClient(api_key=os.environ["FIREWORKS_API_KEY"]).delete_training_session(session)


def train(run_dir: Path, *, smoke: bool) -> dict:
    from training.recipes.experiment import async_rl_loop_serverless
    from training.utils.progress import TerminalProgress, progress_stop
    from training.utils.rl.heldout import make_heldout_evaluation
    from training.utils.rl.losses import has_reward_variance

    config = make_config(run_dir, smoke=smoke)
    watched = [row(s) for s in list(PROGRESS_SEEDS)[: 4 if smoke else None]]
    practice = [row(TRAIN_FROM + i) for i in range(config.max_rows)]
    evaluation = make_heldout_evaluation(watched, samples_per_row=2, metrics_fn=fully_right, max_concurrency=32)
    with TerminalProgress(accuracy_metric="eval/accuracy", run_dir=run_dir, title="Project plans") as progress:
        progress.evaluation_samples = len(watched) * 2
        progress("run_started", method="rl", base_model=BASE_MODEL, run_id=run_dir.name)
        try:
            result = async_rl_loop_serverless.main(
                config, rollout_fn_factory=functools.partial(make_rollout_fn, samples=run_dir / "samples.jsonl"), dynamic_filter_fn=has_reward_variance,
                evaluation_fn=evaluation, evaluation_interval=1 if smoke else 4, rows=practice, progress_fn=progress)
        except BaseException as exc:
            progress_stop(progress, exc)
            raise
    (run_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Train GLM 5.3 Flash on project plans, on Fireworks' free tier.")
    p.add_argument("--check", action="store_true", help="show the settings and one example; contacts nothing")
    p.add_argument("--smoke", action="store_true", help="a tiny run of 2 steps, to prove the setup works")
    p.add_argument("--model-id", help="keep the trained model on your account under this name")
    p.add_argument("--close", metavar="SESSION", help="only close a training session that a stopped run left open")
    p.add_argument("--run-dir", type=Path, default=Path(f"plans_run_{time.strftime('%Y%m%d-%H%M%S')}"))
    args = p.parse_args(argv)
    if args.close:
        close_session(args.close)
        print(f"Closed {args.close}")
        return
    config = make_config(args.run_dir, smoke=args.smoke)
    print(f"{BASE_MODEL}, {TIER} tier: {config.max_rows} practice notes x {config.completions_per_prompt} plans each, "
          f"{config.max_rows // config.prompt_groups_per_step} training steps.")
    if args.check:
        print("\n" + row(TRAIN_FROM)["messages"][0]["content"])
        return
    if not args.smoke and not args.model_id:
        p.error("--model-id is required for the real run, or the trained model would be lost")
    if not os.environ.get("FIREWORKS_API_KEY"):
        p.error("FIREWORKS_API_KEY is not set")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    result = train(args.run_dir, smoke=args.smoke)
    print(json.dumps(result, indent=2))
    if args.model_id:
        print(f"Model kept as {promote(result, args.model_id)}")
    close_session(result["training_session"])


if __name__ == "__main__":
    main()
