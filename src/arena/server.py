"""The web page's backend: task and model lists, a live race streamed as server-sent events, past runs."""

from __future__ import annotations

import asyncio
import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse

from arena import race as race_mod
from arena.config import Config, ConfigError, load_config
from arena.tasks import load_tasks

WEB_DIR = Path(__file__).parent / "web"
SHOWN_TEXT = 20000  # most characters of an answer sent to the page in the final results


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


def create_app(transport: httpx.AsyncBaseTransport | None = None) -> FastAPI:
    """transport: only for tests, to answer model calls with a fake server."""
    app = FastAPI(title="Speed vs Quality Arena")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")

    @app.get("/api/tasks")
    def tasks() -> list[dict]:
        return [
            {"key": t.key, "title": t.title, "goal": t.test.goal, "prompt": t.prompt}
            for t in load_tasks().values()
        ]

    @app.get("/api/models")
    def models() -> list[dict]:
        cfg = load_config()
        return [
            {"label": s.label, "provider": s.provider, "model": s.model, "enabled": s.enabled,
             "price_in": s.price_in, "price_out": s.price_out, "status": _model_status(cfg, s)}
            for s in cfg.models
        ]

    @app.get("/api/race")
    async def run_race(
        task: str,
        models: list[str] = Query([], description="Model labels, one parameter each; none = every enabled model"),
        judge: bool = True,
    ) -> StreamingResponse:
        # A browser's EventSource can't read an error response's body, so problems with the request
        # are sent as a "failed" event the page can show.
        try:
            cfg = load_config()
            all_tasks = load_tasks()
        except ConfigError as exc:
            return _failed(str(exc))
        if task not in all_tasks:
            return _failed(f"unknown task '{task}'")
        wanted = [m for m in models if m.strip()]
        specs = [cfg.find(m) for m in wanted] if wanted else [s for s in cfg.models if s.enabled]
        unknown = [m for m, s in zip(wanted, specs) if s is None]
        if unknown:
            return _failed("no model named " + ", ".join(repr(m) for m in unknown) + " in arena.toml")
        if not specs:
            return _failed("no models chosen")

        queue: asyncio.Queue[tuple[str, str, Any] | None] = asyncio.Queue()

        def on_event(label: str, kind: str, payload: Any) -> None:
            queue.put_nowait((label, kind, payload))

        async def produce() -> race_mod.RaceResult:
            try:
                return await race_mod.race(cfg, all_tasks[task], specs, use_judge=judge,
                                           on_event=on_event, transport=transport)
            finally:
                queue.put_nowait(None)

        async def stream():
            sse = _sse
            yield sse("begin", {"task": task, "models": [s.label for s in specs], "judge": judge})
            runner = asyncio.create_task(produce())
            loop = asyncio.get_running_loop()
            t0 = loop.time()
            while (item := await queue.get()) is not None:
                label, kind, payload = item
                at = round(loop.time() - t0, 3)
                if kind == "start":
                    yield sse("start", {"label": label, "at": at})
                elif kind == "warmup":
                    yield sse("warmup", {"label": label, "at": at})
                elif kind == "warmed":
                    yield sse("warmed", {"label": label, "at": at, **payload})
                elif kind in ("reasoning", "answer"):
                    yield sse("delta", {"label": label, "kind": kind, "text": payload, "at": at})
                elif kind == "done":
                    data = _plain(payload)
                    data.pop("answer", None), data.pop("reasoning", None)
                    yield sse("done", {"label": label, "at": at, "completion": data})
                elif kind == "graded":
                    entry = _plain(payload)
                    entry["completion"].pop("reasoning", None)
                    entry["completion"]["answer"] = entry["completion"]["answer"][:SHOWN_TEXT]
                    yield sse("graded", {"label": label, "at": at, "entry": entry})
            try:
                result = await runner
            except Exception as exc:  # report it on the page rather than drop the stream
                yield sse("failed", {"error": f"{type(exc).__name__}: {exc}"})
                return
            yield sse("result", {"best": result.best, "folder": result.folder,
                                 "judge_cost_usd": result.judge_cost_usd})

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.get("/api/runs")
    def runs() -> list[dict]:
        out = []
        for path in sorted(race_mod.RUNS_DIR.glob("*/results.json"), reverse=True)[:50]:
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            out.append({"id": path.parent.name, "task": data.get("task"), "title": data.get("title"),
                        "started_at": data.get("started_at"), "best": data.get("best"),
                        "models": len(data.get("entries", []))})
        return out

    @app.get("/api/runs/{run_id}")
    def run(run_id: str) -> dict:
        path = race_mod.RUNS_DIR / run_id / "results.json"
        if "/" in run_id or "\\" in run_id or ".." in run_id or not path.is_file():
            raise HTTPException(404, "no such run")
        return json.loads(path.read_text(encoding="utf-8"))

    return app
