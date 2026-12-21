"""The web page's backend: task and model lists, a live race streamed as server-sent events, past runs."""

from __future__ import annotations

import asyncio
import json
import uuid
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import httpx
from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse

from arena import race as race_mod
from arena.config import Config, ConfigError, group_conflict, load_config
from arena import report as report_mod
from arena import suite as suite_mod
from arena.tasks import MAX_CUSTOM_GOAL, MAX_CUSTOM_PROMPT, CustomTask, load_tasks, suite_tasks

WEB_DIR = Path(__file__).parent / "web"
SHOWN_TEXT = 20000  # most characters of an answer sent to the page in the final results
SHOWN_PROMPT = 6000  # most characters of a prompt shown on the page (long-context logs are far longer)


def _plain(value: Any) -> Any:
    return asdict(value) if is_dataclass(value) and not isinstance(value, type) else value


def _model_status(cfg: Config, spec) -> str:
    provider = cfg.provider_for(spec)
    if provider.api_key_env and not provider.api_key:
        return f"needs {provider.api_key_env}"
    return "ready"


def _sse(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _failed(error: str) -> StreamingResponse:
    async def one():
        yield _sse("failed", {"error": error})

    return StreamingResponse(one(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


def _race_event(label: str, kind: str, payload: Any, at: float) -> str | None:
    if kind in ("start", "warmup"):
        return _sse(kind, {"label": label, "at": at})
    if kind == "retry":
        return _sse("retry", {"label": label, "at": at, "reason": payload})
    if kind == "judging":
        return _sse("judging", {"label": label, "at": at, "limit_s": payload})
    if kind == "warmed":
        return _sse("warmed", {"label": label, "at": at, **payload})
    if kind in ("reasoning", "answer"):
        return _sse("delta", {"label": label, "kind": kind, "text": payload, "at": at})
    if kind == "done":
        data = _plain(payload)
        data["answer_chars"] = len(data.pop("answer", "").strip())
        data.pop("reasoning", None)
        return _sse("done", {"label": label, "at": at, "completion": data})
    if kind == "graded":
        entry = _plain(payload)
        entry["completion"].pop("reasoning", None)
        entry["completion"]["answer"] = entry["completion"]["answer"][:SHOWN_TEXT]
        return _sse("graded", {"label": label, "at": at, "entry": entry})
    return None


def create_app(transport: httpx.AsyncBaseTransport | None = None) -> FastAPI:
    """transport: only for tests, to answer model calls with a fake server."""
    app = FastAPI(title="Speed vs Quality Arena")
    running: dict[str, asyncio.Event] = {}  # run id -> its stop signal, while a race or suite runs
    custom: dict[str, CustomTask] = {}  # prompts typed on the page, by id; too long for a URL, so posted first

    @app.get("/")
    def index() -> FileResponse:
        # no-cache: the browser checks for a newer page on every load, so after a `git pull` a plain
        # refresh shows the new page instead of a stale cached copy.
        return FileResponse(WEB_DIR / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/api/tasks")
    def tasks() -> list[dict]:
        out = []
        for t in load_tasks().values():
            prompt = t.prompt
            if len(prompt) > SHOWN_PROMPT:
                prompt = prompt[:SHOWN_PROMPT] + f"\n\n… ({len(prompt):,} characters in all)"
            out.append({"key": t.key, "title": t.title, "goal": t.test.goal, "prompt": prompt,
                        "suite": t.suite, "category": t.test.category, "judged": t.judged})
        return out

    @app.get("/api/models")
    def models() -> list[dict]:
        cfg = load_config()
        return [
            {"label": s.label, "provider": s.provider, "model": s.model, "enabled": s.enabled, "group": s.group,
             "price_in": s.price_in, "price_out": s.price_out, "status": _model_status(cfg, s)}
            for s in cfg.models
        ]

    def _setup(models: list[str]) -> tuple[Config, dict, list] | StreamingResponse:
        try:
            cfg = load_config()
            all_tasks = load_tasks()
        except ConfigError as exc:
            return _failed(str(exc))
        wanted = [m for m in models if m.strip()]
        specs = [cfg.find(m) for m in wanted] if wanted else [s for s in cfg.models if s.enabled]
        unknown = [m for m, s in zip(wanted, specs) if s is None]
        if unknown:
            return _failed("no model named " + ", ".join(repr(m) for m in unknown) + " in arena.toml")
        if not specs:
            return _failed("no models chosen")
        if conflict := group_conflict(specs):  # the page prevents this; a hand-made request might not
            return _failed(conflict)
        return cfg, all_tasks, specs

    def _stream(begin: dict, work, final) -> StreamingResponse:
        """Run work(put, stop) in the background, turning what it puts on the queue into SSE events.
        POST /api/stop/{run_id} sets stop; so does the page going away, so nothing races unwatched."""
        queue: asyncio.Queue[tuple[str, Any] | None] = asyncio.Queue()
        run_id = uuid.uuid4().hex[:12]
        stop = asyncio.Event()

        async def produce():
            try:
                return await work(queue.put_nowait, stop)
            finally:
                queue.put_nowait(None)

        async def stream():
            running[run_id] = stop
            try:
                async for event in events():
                    yield event
            finally:
                running.pop(run_id, None)
                stop.set()

        async def events():
            yield _sse("begin", {**begin, "run_id": run_id})
            runner = asyncio.create_task(produce())
            loop = asyncio.get_running_loop()
            t0 = loop.time()
            while (item := await queue.get()) is not None:
                kind, payload = item
                if kind == "race":
                    event = _race_event(*payload, at=round(loop.time() - t0, 3))
                    if event:
                        yield event
                else:
                    yield _sse(kind, payload)
            try:
                result = await runner
            except Exception as exc:  # report it on the page rather than drop the stream
                yield _sse("failed", {"error": f"{type(exc).__name__}: {exc}"})
                return
            yield _sse("result", final(result))

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.post("/api/custom")
    def add_custom(body: dict = Body(...)) -> dict:
        """Hold a typed prompt for the race that follows. The page posts it, then races "custom:<id>"."""
        try:
            task = CustomTask(str(body.get("prompt", "")), str(body.get("goal", "")))
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        if len(custom) > 200:  # a long session: forget the oldest
            custom.pop(next(iter(custom)))
        task_id = uuid.uuid4().hex[:12]
        custom[task_id] = task
        return {"id": f"custom:{task_id}", "title": task.title,
                "limits": {"prompt": MAX_CUSTOM_PROMPT, "goal": MAX_CUSTOM_GOAL}}

    @app.get("/api/race")
    async def run_race(
        task: str,
        models: list[str] = Query([], description="Model labels, one parameter each; none = every enabled model"),
        judge: bool = True,
    ) -> StreamingResponse:
        # A browser's EventSource can't read an error response's body, so problems with the request
        # are sent as a "failed" event the page can show.
        setup = _setup(models)
        if isinstance(setup, StreamingResponse):
            return setup
        cfg, all_tasks, specs = setup
        if task.startswith("custom:"):
            if task[7:] not in custom:
                return _failed("that prompt isn't on the server any more (it restarted?): press Start race again")
            all_tasks = {task: custom[task[7:]]}
            judge = True  # no rubric: without the judge there'd be no score at all
        elif task not in all_tasks:
            return _failed(f"unknown task '{task}'")

        async def work(put, stop):
            return await race_mod.race(cfg, all_tasks[task], specs, use_judge=judge, transport=transport, stop=stop,
                                       on_event=lambda label, kind, payload: put(("race", (label, kind, payload))))

        return _stream({"task": task, "title": all_tasks[task].title, "models": [s.label for s in specs], "judge": judge}, work,
                       lambda r: {"best": r.best, "folder": r.folder, "judge_cost_usd": r.judge_cost_usd,
                                  "stopped": r.stopped, "judge": r.judge})

    @app.get("/api/suite")
    async def run_suite_route(
        suite: str = "genbench",
        models: list[str] = Query([]),
        judge: bool = True,
    ) -> StreamingResponse:
        setup = _setup(models)
        if isinstance(setup, StreamingResponse):
            return setup
        cfg, all_tasks, specs = setup
        chosen = suite_tasks(all_tasks, suite)
        if not chosen:
            return _failed(f"no tests in suite '{suite}'")

        async def work(put, stop):
            return await suite_mod.run_suite(cfg, suite, chosen, specs, use_judge=judge, transport=transport, stop=stop,
                                             on_event=lambda kind, payload: put((kind, payload)))

        begin = {"suite": suite, "models": [s.label for s in specs], "judge": judge,
                 "tests": [{"key": t.key, "title": t.title} for t in chosen]}
        return _stream(begin, work, lambda r: r.to_dict())

    @app.post("/api/stop/{run_id}")
    def stop_run(run_id: str) -> dict:
        """Stop a running race or suite. Models still answering are cancelled; what finished is kept,
        and the saved run is marked stopped."""
        stop = running.get(run_id)
        if stop is None:
            raise HTTPException(404, "that run isn't running")
        stop.set()
        return {"stopping": run_id}

    @app.get("/api/runs")
    def runs() -> list[dict]:
        """Saved races and suites, newest first."""
        out = []
        found = [*race_mod.RUNS_DIR.glob("*/results.json"), *race_mod.RUNS_DIR.glob("*/suite.json")]
        for path in sorted(found, key=lambda p: p.parent.name, reverse=True)[:60]:
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if path.name == "suite.json":
                out.append({"id": path.parent.name, "kind": "suite", "task": data.get("suite"),
                            "title": data.get("title"), "started_at": data.get("started_at"),
                            "best": data.get("best"), "models": len(data.get("models", [])),
                            "tests": len(data.get("tests", [])), "planned": data.get("planned"),
                            "stopped": data.get("stopped", False)})
            else:
                out.append({"id": path.parent.name, "kind": "race", "task": data.get("task"),
                            "title": data.get("title"), "started_at": data.get("started_at"),
                            "best": data.get("best"), "models": len(data.get("entries", [])),
                            "stopped": data.get("stopped", False)})
        return out

    @app.get("/api/runs/{run_id}")
    def run(run_id: str) -> dict:
        try:
            return report_mod.load_run(run_id)
        except report_mod.RunNotFound:
            raise HTTPException(404, "no such run") from None

    @app.get("/api/runs/{run_id}/report.html")
    def report(run_id: str) -> HTMLResponse:
        """The run as one self-contained HTML file, downloaded."""
        try:
            page = report_mod.build_report(run_id)
        except report_mod.RunNotFound:
            raise HTTPException(404, "no such run") from None
        return HTMLResponse(page, headers={"Content-Disposition": f'attachment; filename="arena-{run_id}.html"'})

    return app
