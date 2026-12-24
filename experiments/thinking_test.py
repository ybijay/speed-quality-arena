"""Does lowering GLM 5.3 Flash's thinking setting already make it fast enough?

Races the same model against itself at three settings (its default, "high" and "low") on the arena's
tests, and totals up speed, tokens, cost and quality.

    uv run python experiments/thinking_test.py --plan     # show what would run; spends nothing
    uv run python experiments/thinking_test.py            # quick look: 2 tests x 3 repeats
    uv run python experiments/thinking_test.py --full     # all 14 GenBench tests, once each

It stops before any race that could push spending past --budget, counting that race at its worst case.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
from collections import Counter
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

import httpx

from arena.config import Config, ConfigError, ModelSpec, load_config
from arena.race import RUNS_DIR, Entry, race
from arena.tasks import Task, load_tasks, suite_tasks

MODEL = "GLM 5.3 Flash"
DEFAULT = "default"
# None sends no reasoning_effort, as the arena always has; Fireworks documents that as maximum effort.
SETTINGS: dict[str, str | None] = {DEFAULT: None, "high": "high", "low": "low"}
QUICK_TESTS = ["python_streamlit_job_parser", "code_trace_python"]

# The rule for calling a setting good enough, fixed before any results came in.
MAX_QUALITY_DROP = 5.0  # points out of 100, averaged over tests
MAX_TIME_SHARE = 0.35  # of the default's time

# The most one judge call can use: judge.py cuts its prompt to about 28,000 characters and its reply to 16,384 tokens.
JUDGE_MAX_IN, JUDGE_MAX_OUT = 10_000, 16_384


@dataclass
class Row:
    test: str
    repeat: int
    setting: str
    total_s: float
    tokens: int
    thinking_share: float  # by characters: the API reports one token count for thinking and answer together
    quality: float | None  # None when it errored, or when the judge was asked and failed
    rubric: float | None
    judge: float | None
    ran_out: bool
    error: str | None
    cost_usd: float  # racer and judge; a failed call is counted at its worst case


def variants(cfg: Config) -> list[ModelSpec]:
    base = cfg.find(MODEL)
    if base is None:
        raise ConfigError(f"arena.toml has no model labelled {MODEL!r}")
    return [replace(base, label=name, reasoning_effort=effort) for name, effort in SETTINGS.items()]


def racer_ceiling(cfg: Config, spec: ModelSpec, task: Task) -> float:
    """The most one try can cost. The prompt estimate is doubled, since it's only a rough count."""
    out = spec.max_tokens or cfg.run.max_tokens
    return (2 * task.prompt_tokens * spec.price_in + out * spec.price_out) / 1e6


def judge_ceiling(cfg: Config, use_judge: bool, task: Task) -> float:
    if not (use_judge and task.judged and cfg.judge):
        return 0.0
    return (JUDGE_MAX_IN * cfg.judge.price_in + JUDGE_MAX_OUT * cfg.judge.price_out) / 1e6


def race_ceiling(cfg: Config, specs: list[ModelSpec], task: Task, use_judge: bool) -> float:
    """Every racer and every judge call may be tried twice."""
    return 2 * sum(racer_ceiling(cfg, s, task) + judge_ceiling(cfg, use_judge, task) for s in specs)


def make_row(cfg: Config, spec: ModelSpec, task: Task, repeat: int, entry: Entry, judge_calls: int) -> Row:
    c = entry.completion
    cost = c.cost_usd + entry.judge_cost_usd
    # A call that failed or timed out reports no usage but may still be billed, so count it in full.
    cost += racer_ceiling(cfg, spec, task) * (bool(c.error) + bool(c.retried))
    judge_failed = entry.judged and entry.judge_score is None
    cost += judge_ceiling(cfg, True, task) * (max(0, judge_calls - 1) + judge_failed)
    chars = len(c.reasoning) + len(c.answer)
    return Row(task.key, repeat, spec.label, c.total_s, c.completion_tokens,
               len(c.reasoning) / chars if chars else 0.0,
               None if c.error or judge_failed else entry.quality,
               None if c.error else entry.auto_score, entry.judge_score, c.truncated, c.error, cost)


def summarize(rows: list[Row]) -> dict[str, dict]:
    """Averages per setting. Each test counts once, however many of its repeats worked, and only races
    that every setting finished with a score count, so no setting is flattered by missing a hard one."""
    scored = Counter((r.test, r.repeat) for r in rows if r.quality is not None)
    usable = {key for key, n in scored.items() if n == len(SETTINGS)}
    out: dict[str, dict] = {}
    for setting in SETTINGS:
        mine = [r for r in rows if r.setting == setting]
        per_test: dict[str, dict] = {}
        for test in dict.fromkeys(r.test for r in mine):
            runs = [r for r in mine if r.test == test and (r.test, r.repeat) in usable]
            if runs:
                per_test[test] = {
                    "runs": len(runs),
                    "quality": statistics.mean(r.quality for r in runs),
                    "lowest": min(r.quality for r in runs),
                    "highest": max(r.quality for r in runs),
                    "seconds": statistics.mean(r.total_s for r in runs),
                    "tokens": statistics.mean(r.tokens for r in runs),
                    "thinking_share": statistics.mean(r.thinking_share for r in runs),
                }
        summary: dict = {"tests": per_test, "ran_out": sum(r.ran_out for r in mine),
                         "errors": sum(bool(r.error) for r in mine),
                         "judge_failed": sum(r.quality is None and not r.error for r in mine)}
        for key in ("quality", "seconds", "tokens", "thinking_share"):
            summary[key] = statistics.mean(t[key] for t in per_test.values()) if per_test else None
        out[setting] = summary
    return out


def verdict(summary: dict[str, dict], full: bool) -> str:
    base = summary[DEFAULT]
    if base["quality"] is None:
        return "No race finished with a score for every setting, so there is nothing to compare."
    passing = [s for s in SETTINGS if s != DEFAULT
               and base["quality"] - summary[s]["quality"] <= MAX_QUALITY_DROP
               and summary[s]["seconds"] <= MAX_TIME_SHARE * base["seconds"]]
    rule = f"within {MAX_QUALITY_DROP:g} quality points of the default, in at most {MAX_TIME_SHARE:.0%} of its time"
    if passing:
        fastest = min(passing, key=lambda s: summary[s]["seconds"])
        text = f'"{fastest}" passes the rule ({rule}). Changing the setting may be enough, without training.'
    else:
        text = f"No setting passes the rule ({rule}). Training has a gap to close."
    return text if full else f"First look only, on a few tests: {text}"


def report(rows: list[Row], full: bool, spent: float, note: str = "") -> str:
    summary = summarize(rows)
    num = lambda v, spec: "-" if v is None else format(v, spec)  # noqa: E731
    lines = ["# GLM 5.3 Flash: does the thinking setting solve it?", "", verdict(summary, full), "",
             "| Setting | Quality | Seconds | Tokens | Thinking | Ran out of tokens | Errors | Judge failed |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, s in summary.items():
        lines.append(f"| {name} | {num(s['quality'], '.1f')} | {num(s['seconds'], '.1f')} | {num(s['tokens'], ',.0f')} "
                     f"| {num(s['thinking_share'], '.0%')} | {s['ran_out']} | {s['errors']} | {s['judge_failed']} |")
    lines += ["", "Average quality per test, with the lowest and highest run, then average seconds:", "",
              "| Test | Runs | " + " | ".join(SETTINGS) + " |", "|---|---:|" + "---:|" * len(SETTINGS)]
    for test in summary[DEFAULT]["tests"]:
        cells = [summary[s]["tests"][test] for s in SETTINGS]
        lines.append(f"| {test} | {cells[0]['runs']} | " + " | ".join(
            f"{c['quality']:.0f} ({c['lowest']:.0f}-{c['highest']:.0f}), {c['seconds']:.0f}s" for c in cells) + " |")
    lines += ["", "Averages use only the races where every setting got a score. Running out of tokens counts as "
              "the score it earned.", f"Spent at most ${spent:.2f} (failed calls are counted at their worst case)."]
    return "\n".join(lines + (["", note] if note else [])) + "\n"


async def run(cfg: Config, tasks: list[Task], *, repeats: int, budget: float, full: bool, use_judge: bool = True,
              folder: Path | None = None, transport: httpx.AsyncBaseTransport | None = None) -> tuple[list[Row], str]:
    specs = variants(cfg)
    folder = folder or RUNS_DIR / f"{datetime.now():%Y-%m-%d_%H%M%S}_thinking"
    folder.mkdir(parents=True, exist_ok=True)
    rows: list[Row] = []
    spent, text = 0.0, ""
    total = repeats * len(tasks)
    # Repeats go on the outside, so stopping early still leaves every test with about as many runs.
    plan = [(r, t) for r in range(1, repeats + 1) for t in tasks]
    for n, (repeat, task) in enumerate(plan, 1):
        ceiling = race_ceiling(cfg, specs, task, use_judge)
        if spent + ceiling > budget:
            note = (f"Stopped after {n - 1} of {total} races: the next could cost up to ${ceiling:.2f}, "
                    f"which would pass the ${budget:.2f} limit.")
            print(note)
            text = report(rows, full, spent, note)
            break
        print(f"{n}/{total} {task.key}, repeat {repeat} ...", flush=True)
        judge_calls: Counter[str] = Counter()

        def on_event(label: str, kind: str, payload: object) -> None:
            if kind == "judging":
                judge_calls[label] += 1

        result = await race(cfg, task, specs, use_judge=use_judge, on_event=on_event, transport=transport,
                            folder=folder / f"{repeat:02d}_{task.key}")
        new = [make_row(cfg, spec, task, repeat, entry, judge_calls[spec.label])
               for spec, entry in zip(specs, result.entries)]
        rows += new
        spent += sum(r.cost_usd for r in new)
        for r in new:
            score = "error: " + r.error if r.error else "judge failed" if r.quality is None else f"quality {r.quality:.0f}"
            print(f"    {r.setting:8} {r.total_s:6.1f}s {r.tokens:7,} tokens  {score}")
        text = report(rows, full, spent)
        # Saved after every race, so stopping with Ctrl+C keeps what finished.
        (folder / "rows.json").write_text(json.dumps([vars(r) for r in rows], indent=2), encoding="utf-8")
        (folder / "summary.md").write_text(text, encoding="utf-8")
    (folder / "summary.md").write_text(text, encoding="utf-8")
    print(f"\n{text}\nSaved to {folder}")
    return rows, text


def main() -> None:
    p = argparse.ArgumentParser(description="Race GLM 5.3 Flash against itself at three thinking settings.")
    p.add_argument("--full", action="store_true", help="all 14 GenBench tests instead of the quick two")
    p.add_argument("--repeats", type=int, help="default 3 quick, 1 full: at temperature 0 the high and low settings "
                   "often repeat the same answer word for word, so more tests tell you more than more repeats")
    p.add_argument("--budget", type=float, help="stop before spending could pass this many dollars (1.50 quick, 3 full)")
    p.add_argument("--no-judge", action="store_true", help="rubric scores only; much cheaper, but coarser")
    p.add_argument("--plan", action="store_true", help="show what would run and stop; spends nothing")
    p.add_argument("--yes", action="store_true", help="don't ask before starting")
    args = p.parse_args()
    if args.repeats is None:
        args.repeats = 1 if args.full else 3
    if args.repeats < 1:
        p.error("--repeats must be at least 1")
    budget = args.budget if args.budget is not None else (3.0 if args.full else 1.5)
    try:
        cfg, tasks = load_config(), load_tasks()
        specs = variants(cfg)
    except ConfigError as exc:
        p.error(str(exc))
    chosen = suite_tasks(tasks, "genbench") if args.full else [tasks[k] for k in QUICK_TESTS]
    print(f"{MODEL} at {len(specs)} settings ({', '.join(SETTINGS)}): {len(chosen)} tests x {args.repeats} = "
          f"{len(chosen) * args.repeats * len(specs)} answers. Spending limit: ${budget:.2f}.")
    if args.plan:
        for t in chosen:
            print(f"  {t.key}")
        return
    if not cfg.provider_for(specs[0]).api_key:
        p.error("FIREWORKS_API_KEY is not set: copy your .env into this folder")
    if not args.yes and input("This uses Fireworks credit. Start? [y/N] ").strip().lower() != "y":
        return
    try:
        asyncio.run(run(cfg, chosen, repeats=args.repeats, budget=budget, full=args.full, use_judge=not args.no_judge))
    except KeyboardInterrupt:
        print("\nStopped. The races that finished are saved in the newest *_thinking folder under runs.")


if __name__ == "__main__":
    main()
