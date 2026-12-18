"""Run many tasks one after another (each a race across the models) and total them up per model.

Tests run in sequence so every model gets the same conditions (a local GPU racing two tests at once
would slow itself down). Within a test the models race in parallel, as in a single race.

Suite scores are fair comparisons: a test any model skipped (its prompt didn't fit that model's context
window) or failed to answer for a technical reason is left out of everyone's averages, the way GenBench
does it. Each model's numbers are still shown per test.
"""

from __future__ import annotations

import asyncio
import json
import statistics
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import httpx

from arena import race as race_mod
from arena.config import Config, ModelSpec
from arena.race import GOOD_ENOUGH, RaceResult
from arena.tasks import Task

SuiteEvent = Callable[[str, object], Awaitable[None] | None]


@dataclass
class ModelTotals:
    label: str
    tests_scored: int = 0  # tests its averages use: the ones it answered (running out of tokens counts, as 0)
    tests_answered: int = 0  # same as tests_scored; kept for saved runs
    tests_failed: int = 0  # errors (after a retry), not counted
    tests_skipped: int = 0  # prompt too long for its context window, not counted
    quality: float | None = None  # mean quality over the tests it answered
    mean_s: float | None = None  # mean time per answered test: comparable when models answered different counts
    total_s: float = 0.0  # sum of time over the tests it answered
    median_s: float | None = None
    ttft_median_s: float | None = None
    tps_median: float | None = None
    cost_usd: float = 0.0  # every test it ran, common set or not
    truncated: int = 0  # tests where it ran out of tokens


@dataclass
class SuiteResult:
    suite: str
    title: str
    started_at: str
    models: list[str]
    tests: list[dict]  # one per test: key, title, best, folder, and each entry's summary
    common: list[str]  # test keys every model answered, which the averages use
    totals: list[ModelTotals]
    best: str | None
    judge_cost_usd: float = 0.0
    folder: str | None = None
    stopped: bool = False  # stopped partway; tests holds only the tests that finished
    planned: int = 0       # how many tests the suite was meant to run
    judge: str | None = None  # who judged: a name, "" when judging was off; None in suites saved before this

    def to_dict(self) -> dict:
        return asdict(self)


def _summary(result: RaceResult) -> dict:
    return {
        "key": result.task,
        "title": result.title,
        "best": result.best,
        "folder": result.folder,
        "entries": [
            {"label": e.completion.label, "quality": e.quality, "auto_score": e.auto_score,
             "judge_score": e.judge_score, "ttft_s": e.completion.ttft_s, "total_s": e.completion.total_s,
             "tokens_per_sec": e.completion.tokens_per_sec, "cost_usd": e.completion.cost_usd,
             "truncated": e.completion.truncated, "skipped": e.completion.skipped, "retried": e.completion.retried,
             "error": e.completion.error}
            for e in result.entries
        ],
    }


def total_up(labels: list[str], tests: list[dict]) -> tuple[list[str], list[ModelTotals], str | None]:
    """Per-model totals and the suite's best pick.

    Each model is averaged over the tests it answered, so one model's error doesn't drop a test from
    everyone's averages. Running out of tokens counts (as the 0 it scored); an error or a skip doesn't,
    and the page shows how many tests each average covers. Speed is the mean time per test, so a model
    with fewer tests isn't made to look faster. common still lists the tests every model answered."""
    def answered(entry: dict) -> bool:
        return not entry["error"] and entry["quality"] is not None

    # A model that answered nothing (say, a local server that wasn't up) would empty the common set
    # for everyone, so it's left out of it; its row shows 0 tests answered.
    live = [label for label in labels
            if any(answered(e) for t in tests for e in t["entries"] if e["label"] == label)]
    common = [t["key"] for t in tests
              if all(answered(e) for e in t["entries"] if e["label"] in live)
              and {e["label"] for e in t["entries"]} >= set(live)]
    totals = []
    for label in labels:
        mine = [(t["key"], next(e for e in t["entries"] if e["label"] == label))
                for t in tests if any(e["label"] == label for e in t["entries"])]
        scored = [e for _, e in mine if answered(e)]
        tot = ModelTotals(label)
        tot.tests_answered = tot.tests_scored = len(scored)
        tot.tests_skipped = sum(bool(e.get("skipped")) for _, e in mine)
        tot.tests_failed = sum(bool(e["error"]) and not e.get("skipped") for _, e in mine)
        tot.cost_usd = round(sum(e["cost_usd"] or 0 for _, e in mine), 6)
        tot.truncated = sum(bool(e["truncated"]) for _, e in mine)
        if scored:
            tot.quality = round(statistics.mean(e["quality"] for e in scored), 1)
            tot.total_s = round(sum(e["total_s"] for e in scored), 1)
            tot.mean_s = round(tot.total_s / len(scored), 1)
            tot.median_s = round(statistics.median(e["total_s"] for e in scored), 1)
            ttfts = [e["ttft_s"] for e in scored if e["ttft_s"] is not None]
            tot.ttft_median_s = round(statistics.median(ttfts), 2) if ttfts else None
            tot.tps_median = round(statistics.median(e["tokens_per_sec"] for e in scored), 1)
        totals.append(tot)
    scored = [t for t in totals if t.quality is not None]
    best = None
    if scored and max(t.quality for t in scored) > 0:
        top = max(t.quality for t in scored)
        best = min((t for t in scored if t.quality >= GOOD_ENOUGH * top), key=lambda t: t.mean_s).label
    return common, totals, best


async def run_suite(
    cfg: Config,
    suite: str,
    tasks: list[Task],
    models: list[ModelSpec],
    *,
    use_judge: bool = True,
    on_event: SuiteEvent | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    stop: asyncio.Event | None = None,
) -> SuiteResult:
    """on_event(kind, payload): "test_begin", "race" (label, kind, payload) for each race event, "test_done".
    stop: set it to end the suite early; the test that was running is dropped, the finished ones kept."""
    started = datetime.now()
    folder = race_mod.RUNS_DIR / f"{started:%Y-%m-%d_%H%M%S}_suite-{suite}"
    labels = [m.label for m in models]
    tests: list[dict] = []
    judge_cost = 0.0

    async def emit(kind: str, payload: object) -> None:
        if on_event is not None:
            result = on_event(kind, payload)
            if result is not None:
                await result

    stopped = False
    for index, task in enumerate(tasks):
        if stop is not None and stop.is_set():
            stopped = True
            break
        await emit("test_begin", {"index": index, "total": len(tasks), "key": task.key, "title": task.title,
                                  "judged": use_judge and task.judged})

        async def race_event(label: str, kind: str, payload: object) -> None:
            await emit("race", (label, kind, payload))

        result = await race_mod.race(cfg, task, models, use_judge=use_judge, on_event=race_event,
                                     transport=transport, folder=folder / f"{index + 1:02d}_{task.key}", stop=stop)
        judge_cost += result.judge_cost_usd
        if result.stopped:  # a half-run test would skew the averages
            stopped = True
            break
        tests.append(_summary(result))
        await emit("test_done", tests[-1])

    common, totals, best = total_up(labels, tests)
    title = f"Full {suite} suite ({len(tasks)} tests)"
    if stopped:
        title += f", stopped after {len(tests)}"
    out = SuiteResult(suite, title, started.isoformat(timespec="seconds"),
                      labels, tests, common, totals, best, round(judge_cost, 6), str(folder),
                      stopped=stopped, planned=len(tasks),
                      judge=race_mod.judge_name(cfg) if use_judge else "")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "suite.json").write_text(json.dumps(out.to_dict(), indent=2), encoding="utf-8")
    return out
