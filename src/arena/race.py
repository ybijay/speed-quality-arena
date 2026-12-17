"""Run one task on every model at once, then grade, judge and rank the answers."""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field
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


@dataclass
class RaceResult:
    task: str
    title: str
    started_at: str
    entries: list[Entry]
    best: str | None
    judge_cost_usd: float = 0.0
    folder: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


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
) -> RaceResult:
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
            await asyncio.gather(*(warm(s) for s in models if needs_warmup(cfg.provider_for(s))))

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
            await _emit(on_event, spec.label, "start", time.perf_counter())

            async def stream_cb(kind: str, text: str) -> None:
                await _emit(on_event, spec.label, kind, text)

            completion = await stream_chat(
                client,
                cfg.provider_for(spec),
                spec,
                messages,
                max_tokens=cfg.run.max_tokens,
                temperature=cfg.run.temperature,
                timeout_s=cfg.run.timeout_s,
                on_event=stream_cb,
            )
            completion.load_s = loads.get(spec.label)
            await _emit(on_event, spec.label, "done", completion)
            entry = Entry(completion)
            if not completion.error:
                grade = auto_grade(task, completion.answer, folder / _slug(spec.label), completion.reasoning)
                entry.auto_score, entry.checks = grade.score, grade.checks
                if use_judge and task.judged:
                    verdict = await judge(client, cfg, task, completion.answer)
                    entry.judge_score, entry.judge_reason = verdict.score, verdict.reason
                    entry.judge_cost_usd = verdict.cost_usd
                entry.quality = combine(entry.auto_score, entry.judge_score)
            await _emit(on_event, spec.label, "graded", entry)
            return entry

        entries = await asyncio.gather(*(run_one(spec) for spec in models))

    judge_cost = round(sum(e.judge_cost_usd for e in entries), 6)
    result = RaceResult(task.key, task.title, started.isoformat(timespec="seconds"), list(entries),
                        pick_best(list(entries)), judge_cost)
    if save:
        folder.mkdir(parents=True, exist_ok=True)
        result.folder = str(folder)
        (folder / "results.json").write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    return result
