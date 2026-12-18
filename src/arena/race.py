"""Run one task on every model at once, then grade, judge and rank the answers."""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from pathlib import Path

import httpx

from arena.client import Completion, stream_chat
from arena.config import ROOT, Config, ModelSpec
from arena.judge import judge
from arena.warmup import needs_warmup, warm_up
from arena.tasks import Task, auto_grade

RUNS_DIR = ROOT / "runs"
AUTO_WEIGHT = 0.5  # quality = AUTO_WEIGHT * rubric score + (1 - AUTO_WEIGHT) * judge score; rubric alone without a judge
GOOD_ENOUGH = 0.9  # "best pick" = fastest model scoring at least this share of the top quality

# on_event(label, kind, payload): kind is "start", "reasoning", "answer", "done", "graded"
RaceEvent = Callable[[str, str, object], Awaitable[None] | None]


@dataclass
class Entry:
    completion: Completion
    auto_score: float | None = None
    judge_score: float | None = None  # 0-10
    judge_reason: str = ""
    quality: float | None = None  # 0-100
    judge_cost_usd: float = 0.0
    checks: list[dict] = field(default_factory=list)
    judge_retry_pending: bool = False
    # How the rubric score was made, for the page's explanation: GenBench scores the accuracy and quality
    # sections of the checklist separately, and the test says whether the rubric is their mean or one alone.
    rubric_accuracy: float | None = None
    rubric_quality: float | None = None
    rubric_mode: str = ""
    judged: bool = False  # the judge was asked (False: judging off, long-context test, or no answer)  # the judge failed once; it gets one more try after everyone else


@dataclass
class RaceResult:
    task: str
    title: str
    started_at: str
    entries: list[Entry]
    best: str | None
    judge_cost_usd: float = 0.0
    folder: str | None = None
    stopped: bool = False  # someone stopped the race before every model finished
    prompt: str = ""  # a custom prompt, kept so the saved run and its report show what was asked
    goal: str = ""
    judge: str | None = None  # who judged: a name, "" when judging was off; None in runs saved before this

    def to_dict(self) -> dict:
        return asdict(self)


STOPPED = "stopped before it finished"


def judge_name(cfg: Config) -> str:
    """The judge as results show it: its label in arena.toml, else the last part of its model id."""
    if not cfg.judge:
        return ""
    return cfg.judge.label if cfg.judge.label != "judge" else cfg.judge.model.rsplit("/", 1)[-1]


async def _until_done_or_stopped(jobs: list[asyncio.Task], stop: asyncio.Event | None) -> None:
    """Wait for every job, or until stop is set; then cancel whatever is still running."""
    if stop is None:
        await asyncio.gather(*jobs)
        return
    stopper = asyncio.create_task(stop.wait())
    try:
        while not stop.is_set() and (left := [j for j in jobs if not j.done()]):
            await asyncio.wait([*left, stopper], return_when=asyncio.FIRST_COMPLETED)
    finally:
        stopper.cancel()
        for job in jobs:
            job.cancel()
        await asyncio.gather(*jobs, return_exceptions=True)
    for job in jobs:  # a job that failed on its own still raises, as gather would
        if job.done() and not job.cancelled() and job.exception():
            raise job.exception()


def combine(auto: float | None, judge_score: float | None) -> float | None:
    if auto is None and judge_score is None:
        return None
    if judge_score is None:
        return auto
    if auto is None:
        return judge_score * 10
    return round(AUTO_WEIGHT * auto + (1 - AUTO_WEIGHT) * judge_score * 10, 1)


def pick_best(entries: list[Entry]) -> str | None:
    """Fastest model (total time) whose quality is within GOOD_ENOUGH of the best quality."""
    scored = [e for e in entries if e.quality is not None and not e.completion.error]
    if not scored:
        return None
    top = max(e.quality for e in scored)
    if top <= 0:
        return None
    contenders = [e for e in scored if e.quality >= GOOD_ENOUGH * top]
    return min(contenders, key=lambda e: e.completion.total_s).completion.label


async def _emit(cb: RaceEvent | None, label: str, kind: str, payload: object) -> None:
    if cb is not None:
        result = cb(label, kind, payload)
        if result is not None:
            await result


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60]


async def race(
    cfg: Config,
    task: Task,
    models: list[ModelSpec],
    *,
    use_judge: bool = True,
    on_event: RaceEvent | None = None,
    save: bool = True,
    transport: httpx.AsyncBaseTransport | None = None,
    folder: Path | None = None,
    stop: asyncio.Event | None = None,
) -> RaceResult:
    """stop: set it to end the race early. Models still running are cancelled and recorded as stopped;
    the result says stopped=True, and the best pick is chosen among the models that finished."""
    started = datetime.now()
    folder = folder or RUNS_DIR / f"{started:%Y-%m-%d_%H%M%S}_{task.key}"
    messages = task.messages()
    limits = httpx.Limits(max_connections=len(models) + 4)
    async with httpx.AsyncClient(limits=limits, timeout=cfg.run.timeout_s, transport=transport) as client:

        loads: dict[str, float | None] = {}
        not_ready: dict[str, str] = {}

        async def warm(spec: ModelSpec) -> None:
            await _emit(on_event, spec.label, "warmup", None)
            result = await warm_up(client, cfg.provider_for(spec), spec, cfg.run.timeout_s)
            loads[spec.label] = result.load_s
            if result.error and cfg.provider_for(spec).warmup == "health":
                not_ready[spec.label] = result.error
            await _emit(on_event, spec.label, "warmed", {"load_s": result.load_s, "error": result.error})

        # Local models load first, all together, so every racer starts the race at the same moment.
        if cfg.run.warmup:
            await _until_done_or_stopped(
                [asyncio.create_task(warm(s)) for s in models if needs_warmup(cfg.provider_for(s))], stop)
        starts: dict[str, float] = {}
        rubric_only: dict[str, Entry] = {}  # finished and rubric-graded, while the judge is still out
        judge_again: list[Entry] = []  # failed verdicts, retried once all the first verdicts are in

        async def run_one(spec: ModelSpec) -> Entry:
            if spec.label in not_ready:  # a server that isn't up would only time out; say why instead
                completion = Completion(spec.label, spec.model, spec.provider,
                                        error=f"not ready: {not_ready[spec.label]}")
                await _emit(on_event, spec.label, "done", completion)
                entry = Entry(completion)
                await _emit(on_event, spec.label, "graded", entry)
                return entry
            if spec.context_window and task.prompt_tokens > spec.context_window:
                completion = Completion(spec.label, spec.model, spec.provider, skipped=True,
                                        error=f"skipped: needs a ~{task.prompt_tokens // 1000}k-token context window, "
                                              f"this model has {spec.context_window // 1000}k")
                await _emit(on_event, spec.label, "done", completion)
                entry = Entry(completion)
                await _emit(on_event, spec.label, "graded", entry)
                return entry
            async def attempt() -> Completion:
                """One try. Gives up early if no token arrives within the first-token limit."""
                starts[spec.label] = time.perf_counter()
                await _emit(on_event, spec.label, "start", starts[spec.label])
                first = asyncio.Event()

                async def stream_cb(kind: str, text: str) -> None:
                    first.set()
                    await _emit(on_event, spec.label, kind, text)

                job = asyncio.create_task(stream_chat(
                    client, cfg.provider_for(spec), spec, messages,
                    max_tokens=cfg.run.max_tokens, temperature=cfg.run.temperature,
                    timeout_s=cfg.run.timeout_s, on_event=stream_cb))
                limit = spec.first_token_timeout_s or cfg.run.first_token_timeout_s
                try:
                    if limit:
                        waiter = asyncio.create_task(first.wait())
                        await asyncio.wait([job, waiter], timeout=limit, return_when=asyncio.FIRST_COMPLETED)
                        waiter.cancel()
                        if not job.done() and not first.is_set():
                            job.cancel()
                            await asyncio.gather(job, return_exceptions=True)
                            return Completion(spec.label, spec.model, spec.provider,
                                              total_s=round(time.perf_counter() - starts[spec.label], 2),
                                              error=f"no first token after {limit:g}s")
                    return await job
                finally:
                    job.cancel()  # only matters when Stop cancels us mid-try

            completion = await attempt()
            # One retry for a try that failed (an HTTP or network error, or stuck before its first token).
            # Running out of tokens isn't a failure: at temperature 0 it would just happen again.
            if completion.error:
                first_error = completion.error
                await _emit(on_event, spec.label, "retry", first_error)
                completion = await attempt()
                completion.retried = first_error
                if completion.error:
                    completion.error = f"{completion.error} (failed twice; first try: {first_error})"
            completion.load_s = loads.get(spec.label)
            await _emit(on_event, spec.label, "done", completion)
            entry = Entry(completion)
            if not completion.error:
                if task.has_rubric:  # a custom prompt has no checklist: the judge alone scores it
                    grade = auto_grade(task, completion.answer, folder / _slug(spec.label), completion.reasoning)
                    entry.auto_score, entry.checks = grade.score, grade.checks
                    entry.rubric_accuracy, entry.rubric_quality = grade.accuracy, grade.quality
                    entry.rubric_mode = task.test.rubric.category_score
                # No answer (say, it ran out of tokens while still thinking) means nothing to judge; the
                # card says why instead of showing a judge's 0 for an "empty answer".
                if use_judge and task.judged and completion.answer.strip():
                    entry.judged = True
                    rubric_only[spec.label] = replace(entry, quality=entry.auto_score, judge_reason="judge stopped")
                    await _emit(on_event, spec.label, "judging", cfg.run.judge_timeout_s)
                    verdict = await judge(client, cfg, task, completion.answer)
                    entry.judge_score, entry.judge_reason = verdict.score, verdict.reason
                    entry.judge_cost_usd = verdict.cost_usd
                    if verdict.score is None:
                        entry.judge_retry_pending = True
                        judge_again.append(entry)
                entry.quality = combine(entry.auto_score, entry.judge_score)
            await _emit(on_event, spec.label, "graded", entry)
            return entry

        jobs = [asyncio.create_task(run_one(spec)) for spec in models] if not (stop and stop.is_set()) else []
        await _until_done_or_stopped(jobs, stop)
        entries = []
        for i, spec in enumerate(models):
            job = jobs[i] if jobs else None
            if job is not None and not job.cancelled():
                entries.append(job.result())
                continue
            if spec.label in rubric_only:  # it finished; Stop only cut off its judge, so keep the rubric score
                entry = rubric_only[spec.label]
                await _emit(on_event, spec.label, "graded", entry)
                entries.append(entry)
                continue
            started_at = starts.get(spec.label)
            completion = Completion(spec.label, spec.model, spec.provider, error=STOPPED)
            if started_at is not None:
                completion.total_s = round(time.perf_counter() - started_at, 2)
            entry = Entry(completion)
            await _emit(on_event, spec.label, "done", completion)
            await _emit(on_event, spec.label, "graded", entry)
            entries.append(entry)

        # The retry queue: a judge that failed (an error, a reply without a score, or the deadline) gets
        # one more try now, when every other model has been graded and the judge isn't busy with them.
        async def judge_once_more(entry: Entry) -> None:
            label = entry.completion.label
            await _emit(on_event, label, "judging", cfg.run.judge_timeout_s)
            verdict = await judge(client, cfg, task, entry.completion.answer)
            entry.judge_cost_usd += verdict.cost_usd
            if verdict.score is not None:
                entry.judge_score, entry.judge_reason = verdict.score, verdict.reason
            else:
                entry.judge_reason = f"{verdict.reason} (failed twice)"
            entry.quality = combine(entry.auto_score, entry.judge_score)
            entry.judge_retry_pending = False
            await _emit(on_event, label, "graded", entry)

        if judge_again and not (stop and stop.is_set()):
            await _until_done_or_stopped([asyncio.create_task(judge_once_more(e)) for e in judge_again], stop)
        for entry in judge_again:  # stopped before the retry finished: keep the first verdict
            if entry.judge_retry_pending:
                entry.judge_retry_pending = False
                await _emit(on_event, entry.completion.label, "graded", entry)

    judge_cost = round(sum(e.judge_cost_usd for e in entries), 6)
    result = RaceResult(task.key, task.title, started.isoformat(timespec="seconds"), list(entries),
                        pick_best(list(entries)), judge_cost, stopped=bool(stop and stop.is_set()),
                        prompt=task.prompt if not task.has_rubric else "", goal=task.goal if not task.has_rubric else "",
                        judge=judge_name(cfg) if use_judge else "")
    if save:
        folder.mkdir(parents=True, exist_ok=True)
        result.folder = str(folder)
        (folder / "results.json").write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    return result
