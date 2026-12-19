"""The web page's backend: task and model lists, a live race streamed as server-sent events, past runs."""

from __future__ import annotations

import asyncio
import hmac
import json
import time
import uuid
from collections import deque
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse

from arena import race as race_mod
from arena.config import Config, ConfigError, load_config
from arena import report as report_mod
from arena.report import folder_name
from arena import suite as suite_mod
from arena.tasks import DEFAULT_CUSTOM_GOAL, MAX_CUSTOM_GOAL, MAX_CUSTOM_PROMPT, CustomTask, load_tasks, suite_tasks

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


@dataclass
class PublicMode:
    """Settings for serving the arena to the public (`arena web --public`).

    One race at a time for everyone: whoever starts it can stop it, every other visitor watches it live.
    The full suite is off, races are capped per hour and per day, and each race has a time limit.
    admin_token: whoever opens the page with ?admin=<token> skips the caps and can stop any race."""

    admin_token: str
    races_per_hour: int = 10
    races_per_day: int = 60
    custom_limit: int = 2000  # most characters in a typed prompt; 0 turns "Your own prompt" off
    max_race_s: float = 420.0  # a race still running after this is stopped, so nobody holds the lock forever


class LiveRun:
    """The one race running in public mode. Every event is kept, so a visitor who arrives late gets the
    race so far and then follows along with everyone else."""

    def __init__(self, run_id: str, owner_token: str, begin: dict):
        self.run_id = run_id
        self.owner_token = owner_token
        self.begin = begin
        self.events: list[str] = []
        self.done = False
        self.stop = asyncio.Event()
        self.t0 = asyncio.get_running_loop().time()
        self.started = time.time()
        self.task: asyncio.Task | None = None
        self._wake = asyncio.Event()

    def elapsed(self) -> float:
        return round(asyncio.get_running_loop().time() - self.t0, 3)

    def push(self, event: str) -> None:
        self.events.append(event)
        self._wake.set()
        self._wake = asyncio.Event()

    def finish(self) -> None:
        self.done = True
        self._wake.set()

    async def follow(self) -> AsyncIterator[str]:
        # elapsed lets a late visitor's page set its clocks to where the race is now
        yield _sse("begin", {**self.begin, "elapsed": self.elapsed()})
        i = 0
        while True:
            wake = self._wake
            while i < len(self.events):
                yield self.events[i]
                i += 1
            if self.done:
                return
            await wake.wait()

    def status(self) -> dict:
        return {"run_id": self.run_id, "title": self.begin.get("title"), "models": self.begin.get("models"),
                "elapsed_s": round(time.time() - self.started)}


def _same(a: str | None, b: str | None) -> bool:
    return bool(a) and bool(b) and hmac.compare_digest(a.encode(), b.encode())


def create_app(transport: httpx.AsyncBaseTransport | None = None, public: PublicMode | None = None) -> FastAPI:
    """transport: only for tests, to answer model calls with a fake server.
    public: serve it to the public (see PublicMode); None = the normal private page."""
    hidden = {"docs_url": None, "redoc_url": None, "openapi_url": None} if public else {}
    app = FastAPI(title="Speed vs Quality Arena", **hidden)
    running: dict[str, asyncio.Event] = {}  # run id -> its stop signal, while a race or suite runs
    custom: dict[str, CustomTask] = {}  # prompts typed on the page, by id; too long for a URL, so posted first
    live: dict[str, LiveRun] = {}  # public mode: "now" -> the race everyone is watching, while it runs
    started: deque[float] = deque()  # public mode: when each visitor race began, for the hourly/daily caps
    public_custom: set[str] = set()  # public mode: run folders of typed-prompt races made since it started

    def is_admin(token: str | None) -> bool:
        return public is not None and _same(token, public.admin_token)

    def current() -> LiveRun | None:
        run = live.get("now")
        return run if run and not run.done else None

    def races_left() -> tuple[int, int]:
        now = time.time()
        while started and now - started[0] > 86400:
            started.popleft()
        hour = sum(1 for t in started if now - t <= 3600)
        return public.races_per_hour - hour, public.races_per_day - len(started)

    @app.get("/api/status")
    def status(admin: str | None = None) -> dict:
        """What the page needs to know before showing its controls: public or not, and in public mode
        whether a race is running now and how many races are left."""
        if public is None:
            return {"public": False}
        hour, day = races_left()
        run = current()
        return {"public": True, "admin": is_admin(admin), "custom_limit": public.custom_limit,
                "suite": False, "max_race_s": public.max_race_s, "live": run.status() if run else None,
                "races_left_hour": max(hour, 0), "races_left_day": max(day, 0),
                "races_per_hour": public.races_per_hour, "races_per_day": public.races_per_day}

    @app.get("/api/live")
    async def watch() -> StreamingResponse:
        """Public mode: follow the race that is running now, from its start. "idle" if none is."""
        run = current()
        if run is None:
            async def idle():
                yield _sse("idle", {})
            return StreamingResponse(idle(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})
        return StreamingResponse(run.follow(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    def _public_race(begin: dict, work, final, admin: str | None, folder_of=None) -> StreamingResponse:
        """Public mode: one race for everyone. It runs on the server whether or not anyone still watches
        (others may be), up to max_race_s. The visitor who started it gets a stop token; others watch."""
        run = current()
        if run is not None:  # someone else's race is on: watch it instead
            async def busy():
                yield _sse("busy", run.status())
                async for event in run.follow():
                    yield event
            return StreamingResponse(busy(), media_type="text/event-stream",
                                     headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
        if not is_admin(admin):
            hour, day = races_left()
            if hour <= 0 or day <= 0:
                which = (f"{public.races_per_hour} races an hour" if hour <= 0 else f"{public.races_per_day} races a day")
                return _failed(f"The public demo is capped at {which}, and that's used up. "
                               "Past runs below has saved races to look at; please try again later.")
            started.append(time.time())
        run_id = uuid.uuid4().hex[:12]
        run = LiveRun(run_id, uuid.uuid4().hex, {**begin, "run_id": run_id, "public": True})
        live["now"] = run
        queue_put = run.push

        def out_of_time():
            if not run.stop.is_set():
                run.push(_sse("notice", {"text": f"The public demo stops a race after {public.max_race_s / 60:.0f} "
                                                 "minutes. This one ran out of time, so the models still answering were stopped."}))
                run.stop.set()

        async def produce():
            limit = asyncio.get_running_loop().call_later(public.max_race_s, out_of_time)

            def put(item):
                kind, payload = item
                if kind == "race":
                    event = _race_event(*payload, at=run.elapsed())
                    if event:
                        queue_put(event)
                else:
                    queue_put(_sse(kind, payload))
            try:
                result = await work(put, run.stop)
            except Exception as exc:  # report it on the page rather than drop the stream
                queue_put(_sse("failed", {"error": f"{type(exc).__name__}: {exc}"}))
            else:
                if folder_of:
                    folder_of(result)
                queue_put(_sse("result", final(result)))
            finally:
                limit.cancel()
                run.finish()

        run.task = asyncio.create_task(produce())

        async def owner():
            yield _sse("owner", {"token": run.owner_token})
            async for event in run.follow():
                yield event

        return StreamingResponse(owner(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    if public:
        @app.middleware("http")
        async def safe_headers(request, call_next):
            response = await call_next(request)
            response.headers["X-Content-Type-Options"] = "nosniff"
            response.headers["Referrer-Policy"] = "no-referrer"  # the admin link carries its token
            return response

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
            {"label": s.label, "provider": s.provider, "model": s.model, "enabled": s.enabled,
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
        if public and not public.custom_limit:
            raise HTTPException(403, "Your own prompt is turned off on the public demo")
        if public and len(str(body.get("prompt", "")).strip()) > public.custom_limit:
            raise HTTPException(400, f"on the public demo a prompt can be at most {public.custom_limit:,} characters")
        try:
            task = CustomTask(str(body.get("prompt", "")), str(body.get("goal", "")))
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        if len(custom) > 200:  # a long session: forget the oldest
            custom.pop(next(iter(custom)))
        task_id = uuid.uuid4().hex[:12]
        custom[task_id] = task
        limit = public.custom_limit if public else MAX_CUSTOM_PROMPT
        return {"id": f"custom:{task_id}", "title": task.title, "limits": {"prompt": limit, "goal": MAX_CUSTOM_GOAL}}

    @app.get("/api/race")
    async def run_race(
        task: str,
        models: list[str] = Query([], description="Model labels, one parameter each; none = every enabled model"),
        judge: bool = True,
        admin: str | None = None,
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

        begin = {"task": task, "title": all_tasks[task].title, "models": [s.label for s in specs], "judge": judge}
        chosen = all_tasks[task]
        if isinstance(chosen, CustomTask):  # so people watching see what was asked
            begin["prompt"] = chosen.prompt
            begin["goal"] = "" if chosen.goal == DEFAULT_CUSTOM_GOAL else chosen.goal
        if public:
            def remember(r):
                if isinstance(chosen, CustomTask) and r.folder:
                    public_custom.add(folder_name(r.folder))
            # only the run's folder name: the page needs no more, and the full path is on Bijay's disk
            return _public_race(begin, work, lambda r: {
                "best": r.best, "folder": folder_name(r.folder) if r.folder else None,
                "judge_cost_usd": r.judge_cost_usd, "stopped": r.stopped, "judge": r.judge}, admin, remember)
        return _stream(begin, work,
                       lambda r: {"best": r.best, "folder": r.folder, "judge_cost_usd": r.judge_cost_usd,
                                  "stopped": r.stopped, "judge": r.judge})

    @app.get("/api/suite")
    async def run_suite_route(
        suite: str = "genbench",
        models: list[str] = Query([]),
        judge: bool = True,
    ) -> StreamingResponse:
        if public:
            return _failed("The full suite is off on the public demo: it takes over an hour. "
                           "Pick a saved suite in Past runs to see its results and the Router check.")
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
    def stop_run(run_id: str, token: str | None = None) -> dict:
        """Stop a running race or suite. Models still answering are cancelled; what finished is kept,
        and the saved run is marked stopped. In public mode only whoever started it (or the admin) can."""
        if public:
            run = current()
            if run is None or run.run_id != run_id:
                raise HTTPException(404, "that run isn't running")
            if not (_same(token, run.owner_token) or is_admin(token)):
                raise HTTPException(403, "only the person who started this race can stop it")
            run.stop.set()
            return {"stopping": run_id}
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
                if public and str(data.get("task") or "").startswith("custom") and path.parent.name not in public_custom:
                    continue  # typed prompts from before the public demo stay private
                out.append({"id": path.parent.name, "kind": "race", "task": data.get("task"),
                            "title": data.get("title"), "started_at": data.get("started_at"),
                            "best": data.get("best"), "models": len(data.get("entries", [])),
                            "stopped": data.get("stopped", False)})
        return out

    def visible(run_id: str) -> dict:
        data = report_mod.load_run(run_id)
        if public:
            if data.get("kind") == "race" and str(data.get("task", "")).startswith("custom") and run_id not in public_custom:
                raise report_mod.RunNotFound(run_id)
            if data.get("folder"):
                data["folder"] = folder_name(data["folder"])
        return data

    @app.get("/api/runs/{run_id}")
    def run(run_id: str) -> dict:
        try:
            return visible(run_id)
        except report_mod.RunNotFound:
            raise HTTPException(404, "no such run") from None

    @app.get("/api/runs/{run_id}/report.html")
    def report(run_id: str) -> HTMLResponse:
        """The run as one self-contained HTML file, downloaded."""
        try:
            visible(run_id)
            page = report_mod.build_report(run_id, hide_folder=public is not None)
        except report_mod.RunNotFound:
            raise HTTPException(404, "no such run") from None
        return HTMLResponse(page, headers={"Content-Disposition": f'attachment; filename="arena-{run_id}.html"'})

    return app
