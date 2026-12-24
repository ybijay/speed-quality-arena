"""Did training on project plans make GLM 5.3 Flash worse at anything else?

Races the base model against the trained one, both at the low setting, on the arena's 14 GenBench tests.

    uv run python experiments/side_effects.py accounts/ME/models/ID --plan    # show the tests; spends nothing
    uv run python experiments/side_effects.py accounts/ME/models/ID
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
from collections import Counter
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import httpx
import thinking_test as tt

from arena.config import Config, ModelSpec, load_config
from arena.race import RUNS_DIR, race
from arena.tasks import Task, load_tasks, suite_tasks

BASE, TRAINED = "base, low", "trained, low"


def pair(cfg: Config, model: str) -> list[ModelSpec]:
    low = next(s for s in tt.variants(cfg) if s.label == "low")
    return [replace(low, label=BASE), replace(low, label=TRAINED, model=model)]


def report(rows: list[tt.Row], spent: float, note: str = "") -> str:
    tests: dict[str, dict[str, tt.Row]] = {}
    for r in rows:
        tests.setdefault(r.test, {})[r.setting] = r
    both = [t for t in tests.values() if len(t) == 2 and all(r.quality is not None for r in t.values())]
    lines = ["# What else changed? Base against trained, both at low", "",
             "| Test | Base quality | Trained quality | Base seconds | Trained seconds |", "|---|---:|---:|---:|---:|"]
    cell = lambda r: "error" if r.error else "judge failed" if r.quality is None else f"{r.quality:.0f}"  # noqa: E731
    for name, t in tests.items():
        b, a = t[BASE], t[TRAINED]
        lines.append(f"| {name} | {cell(b)} | {cell(a)} | {b.total_s:.1f} | {a.total_s:.1f} |")
    if both:
        mean = lambda key, field: statistics.mean(getattr(t[key], field) for t in both)  # noqa: E731
        lines.append(f"| **Average of {len(both)}** | {mean(BASE, 'quality'):.1f} | {mean(TRAINED, 'quality'):.1f} "
                     f"| {mean(BASE, 'total_s'):.1f} | {mean(TRAINED, 'total_s'):.1f} |")
    lines += ["", "The average covers tests where both got a score. One run each, so a few points either way is noise.",
              f"Spent at most ${spent:.2f} (failed calls are counted at their worst case)."]
    return "\n".join(lines + (["", note] if note else [])) + "\n"


async def run(cfg: Config, tasks: list[Task], specs: list[ModelSpec], *, budget: float, folder: Path,
              transport: httpx.AsyncBaseTransport | None = None) -> str:
    folder.mkdir(parents=True, exist_ok=True)
    rows: list[tt.Row] = []
    spent, note = 0.0, ""
    for n, task in enumerate(tasks, 1):
        if spent + tt.race_ceiling(cfg, specs, task, True) > budget:
            note = f"Stopped after {n - 1} of {len(tasks)} tests: the next could have passed the ${budget:.2f} limit."
            break
        print(f"{n}/{len(tasks)} {task.key} ...", flush=True)
        judge_calls: Counter[str] = Counter()

        def on_event(label: str, kind: str, payload: object) -> None:
            judge_calls[label] += kind == "judging"

        result = await race(cfg, task, specs, on_event=on_event, transport=transport, folder=folder / task.key)
        new = [tt.make_row(cfg, s, task, 1, e, judge_calls[s.label]) for s, e in zip(specs, result.entries)]
        rows += new
        spent += sum(r.cost_usd for r in new)
        (folder / "rows.json").write_text(json.dumps([vars(r) for r in rows], indent=2), encoding="utf-8")
        (folder / "summary.md").write_text(report(rows, spent), encoding="utf-8")
    text = report(rows, spent, note)
    (folder / "summary.md").write_text(text, encoding="utf-8")
    print(f"\n{text}\nSaved to {folder}")
    return text


def main() -> None:
    p = argparse.ArgumentParser(description="Compare the base and trained models on the 14 GenBench tests.")
    p.add_argument("model", help="the trained model, accounts/ME/models/ID")
    p.add_argument("--budget", type=float, default=1.0, help="stop before spending could pass this many dollars (1.00)")
    p.add_argument("--plan", action="store_true", help="show the tests and stop; spends nothing")
    p.add_argument("--yes", action="store_true", help="don't ask before starting")
    args = p.parse_args()
    cfg = load_config()
    tasks, specs = suite_tasks(load_tasks(), "genbench"), pair(cfg, args.model)
    print(f"{len(tasks)} tests x {len(specs)} models. Spending limit: ${args.budget:.2f}.")
    if args.plan:
        for t in tasks:
            print(f"  {t.key}: at most ${tt.race_ceiling(cfg, specs, t, True):.2f}")
        return
    if not cfg.provider_for(specs[0]).api_key:
        p.error("FIREWORKS_API_KEY is not set: copy your .env into this folder")
    if not args.yes and input("This uses Fireworks credit. Start? [y/N] ").strip().lower() != "y":
        return
    asyncio.run(run(cfg, tasks, specs, budget=args.budget, folder=RUNS_DIR / f"{datetime.now():%Y-%m-%d_%H%M%S}_side-effects"))


if __name__ == "__main__":
    main()
