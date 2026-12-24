"""How often does GLM 5.3 Flash get a long project plan fully right? (plans.py makes and grades the plans.)

    uv run python experiments/long_proposal.py --plan        # show one example and the limits; spends nothing
    uv run python experiments/long_proposal.py               # 8 plans at default, high and low
    uv run python experiments/long_proposal.py --before      # the "before" score: 100 other plans, default and low
    uv run python experiments/long_proposal.py --before --trained accounts/ME/models/ID    # the "after" score, on the 80 plans scored before
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import replace
from datetime import datetime

import proposal_check as pc
from arena.config import load_config
from arena.race import RUNS_DIR
from plans import build_prompt, grade, make_case

FIRST_LOOK = range(1, 9)
BEFORE_AFTER = range(101, 201)  # not looked at while the test or the training was being built
SCORED_BEFORE = BEFORE_AFTER[:80]  # the "before" run reached its spending limit after 80, so "after" uses those


def main() -> None:
    p = argparse.ArgumentParser(description="Check how well GLM 5.3 Flash writes a long plan from messy notes.")
    p.add_argument("--before", action="store_true", help="100 plans at the default and low settings, instead of 8 at all three")
    p.add_argument("--trained", help="test this trained model at low instead of the base model")
    p.add_argument("--budget", type=float, default=0.5, help="stop before spending could pass this many dollars (0.50)")
    p.add_argument("--plan", action="store_true", help="show one prompt and stop; spends nothing")
    p.add_argument("--yes", action="store_true", help="don't ask before starting")
    args = p.parse_args()
    cfg = load_config()
    specs = pc.variants(cfg)
    if args.trained:
        specs = [replace(s, label="trained, low", model=args.trained) for s in specs if s.label == "low"]
    elif args.before:
        specs = [s for s in specs if s.label != "high"]
    seeds = FIRST_LOOK if not args.before else SCORED_BEFORE if args.trained else BEFORE_AFTER
    cases = [make_case(seed) for seed in seeds]
    print(f"{args.trained or pc.MODEL}: {len(cases)} long plans at {', '.join(s.label for s in specs)} = "
          f"{len(cases) * len(specs)} answers. Spending limit: ${args.budget:.2f}.")
    if args.plan:
        print("\n" + build_prompt(cases[0]))
        return
    if not cfg.provider_for(specs[0]).api_key:
        p.error("FIREWORKS_API_KEY is not set: copy your .env into this folder")
    if not args.yes and input("This uses Fireworks credit. Start? [y/N] ").strip().lower() != "y":
        return
    asyncio.run(pc.run(cfg, cases, RUNS_DIR / f"{datetime.now():%Y-%m-%d_%H%M%S}_long-plans",
                       build=build_prompt, check=grade, specs=specs, budget=args.budget))


if __name__ == "__main__":
    main()
