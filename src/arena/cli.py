"""Command line: list tasks and models, and run a race with a live view in the terminal."""

from __future__ import annotations

import asyncio
import time

from pathlib import Path

import typer
from rich.console import Console
from rich.live import Live
from rich.table import Table

from arena.client import Completion
from arena.config import ConfigError, load_config
from arena.race import Entry, RaceResult, race
from arena.tasks import load_tasks

app = typer.Typer(add_completion=False, help="Speed vs Quality Arena: race one prompt across open-weight models.")
console = Console()


@app.command("tasks")
def list_tasks() -> None:
    """List the tasks you can race."""
    tasks = load_tasks()
    for suite in ("arena", "genbench"):
        console.print(f"\n[bold underline]{suite}[/]" + ("  (run them all: arena suite genbench)" if suite == "genbench" else ""))
        for key, task in tasks.items():
            if task.suite == suite:
                note = "" if task.judged else "  [dim](rubric only)[/]"
                console.print(f"[bold]{key}[/]  {task.title}{note}\n    [dim]{task.test.goal}[/]")


@app.command("models")
def list_models() -> None:
    """List configured models, and whether each one's provider is ready."""
    cfg = load_config()
    table = Table("label", "provider", "model", "$/1M in", "$/1M out", "status")
    for spec in cfg.models:
        provider = cfg.provider_for(spec)
        if not spec.enabled:
            status = "[dim]disabled[/]"
        elif provider.api_key_env and not provider.api_key:
            status = f"[red]needs {provider.api_key_env}[/]"
        else:
            status = "[green]ready[/]"
        table.add_row(spec.label, spec.provider, spec.model, f"{spec.price_in:g}", f"{spec.price_out:g}", status)
    console.print(table)


def _fmt(value: float | None, unit: str = "", digits: int = 2) -> str:
    return "-" if value is None else f"{value:.{digits}f}{unit}"


class LiveBoard:
    def __init__(self, labels: list[str]):
        self.state = {label: {"status": "waiting", "chars": 0, "start": None} for label in labels}
        self.done: dict[str, Completion] = {}
        self.graded: dict[str, Entry] = {}

    def on_event(self, label: str, kind: str, payload: object) -> None:
        row = self.state[label]
        if kind == "warmup":
            row["status"] = "loading model"
        elif kind == "warmed":
            info = payload if isinstance(payload, dict) else {}
            row["status"] = (f"[red]load failed[/]" if info.get("error")
                             else f"loaded in {info.get('load_s', 0):.1f}s")
        elif kind == "start":
            row["status"], row["start"] = "sending", payload
        elif kind in ("reasoning", "answer"):
            row["status"] = "thinking" if kind == "reasoning" else "answering"
            row["chars"] += len(str(payload))
        elif kind == "done":
            assert isinstance(payload, Completion)
            self.done[label] = payload
            row["status"] = "[red]error[/]" if payload.error else "grading"
        elif kind == "retry":
            row["status"], row["chars"] = "[yellow]retrying[/]", 0
        elif kind == "judging":
            row["status"] = "judging"
        elif kind == "graded":
            assert isinstance(payload, Entry)
            self.graded[label] = payload
            if not payload.completion.error:
                row["status"] = "[green]done[/]"

    def render(self) -> Table:
        table = Table("model", "status", "chars", "TTFT", "tok/s", "total", title="Race")
        for label, row in self.state.items():
            c = self.done.get(label)
            elapsed = time.perf_counter() - row["start"] if row["start"] and not c else None
            table.add_row(
                label, row["status"], str(row["chars"]),
                _fmt(c.ttft_s if c else None, "s"),
                _fmt(c.tokens_per_sec if c else None, "", 1),
                _fmt(c.total_s if c else elapsed, "s", 1),
            )
        return table


def rank_key(e: Entry) -> tuple:
    """Quality first, then total time; failed, skipped or cut-off runs last whatever they scored."""
    c = e.completion
    unfinished = bool(c.error) or c.truncated or e.quality is None
    return (unfinished, -(e.quality or 0), c.total_s)


def scoreboard(result: RaceResult) -> Table:
    table = Table("model", "quality", "rubric", "judge", "TTFT", "tok/s", "total", "cost", title=f"Results: {result.title}")
    ordered = sorted(result.entries, key=rank_key)
    for e in ordered:
        c = e.completion
        label = c.label
        if c.served_model and c.served_model.rsplit("/", 1)[-1] != c.model.rsplit("/", 1)[-1]:
            label += f" → {c.served_model.rsplit('/', 1)[-1]}"  # a router (Nexus Auto) picked this model
        name = f"[bold green]{label} ★[/]" if c.label == result.best else label
        if c.error:
            table.add_row(name, f"[red]{c.error[:60]}[/]", "", "", "", "", "", "")
            continue
        if c.load_s and c.load_s > 1:
            name += f" [dim](+{c.load_s:.0f}s load)[/]"
        if c.truncated:
            name += " [yellow](hit max_tokens)[/]"
        table.add_row(
            name, _fmt(e.quality, "", 1), _fmt(e.auto_score, "", 1), _fmt(e.judge_score, "/10", 1),
            _fmt(c.ttft_s, "s"), _fmt(c.tokens_per_sec, "", 1) + ("~" if c.tokens_estimated else ""),
            _fmt(c.total_s, "s", 1), f"${c.cost_usd:.4f}",
        )
    return table


@app.command("race")
def run_race(
    task: str = typer.Argument(..., help="Task key, see `arena tasks`"),
    model: list[str] = typer.Option(None, "--model", "-m", help="Only these models (label or id); repeatable"),
    no_judge: bool = typer.Option(False, "--no-judge", help="Skip the LLM judge; use the rubric score alone"),
) -> None:
    """Race one task across the configured models."""
    try:
        cfg = load_config()
        tasks = load_tasks()
    except ConfigError as exc:
        raise typer.BadParameter(str(exc))
    if task not in tasks:
        raise typer.BadParameter(f"unknown task '{task}'; choose from {', '.join(tasks)}")
    if model:
        specs = []
        for key in model:
            spec = cfg.find(key)
            if spec is None:
                raise typer.BadParameter(f"no model matches '{key}'")
            specs.append(spec)
    else:
        specs = [s for s in cfg.models if s.enabled]

    board = LiveBoard([s.label for s in specs])
    with Live(board.render(), console=console, refresh_per_second=8) as live:

        def on_event(label: str, kind: str, payload: object) -> None:
            board.on_event(label, kind, payload)
            live.update(board.render())

        result = asyncio.run(race(cfg, tasks[task], specs, use_judge=not no_judge, on_event=on_event))

    console.print(scoreboard(result))
    if result.best:
        console.print(f"Best pick for this task: [bold green]{result.best}[/] (fastest within "
                      f"90% of the top quality score)")
    if result.judge_cost_usd:
        console.print(f"Judge cost: ${result.judge_cost_usd:.4f}")
    console.print(f"Saved to {result.folder}")


def _pick_models(cfg, model: list[str] | None):
    if not model:
        return [s for s in cfg.models if s.enabled]
    specs = []
    for key in model:
        spec = cfg.find(key)
        if spec is None:
            raise typer.BadParameter(f"no model matches '{key}'")
        specs.append(spec)
    return specs


@app.command("suite")
def run_suite_cmd(
    suite: str = typer.Argument("genbench", help="Which tasks: genbench (its 14 tests) or arena (tasks.toml)"),
    model: list[str] = typer.Option(None, "--model", "-m", help="Only these models (label or id); repeatable"),
    no_judge: bool = typer.Option(False, "--no-judge", help="Skip the LLM judge; use rubric scores alone"),
) -> None:
    """Run every test in a suite, one race after another, and total up each model."""
    from arena.suite import run_suite
    from arena.tasks import suite_tasks

    cfg = load_config()
    tasks = suite_tasks(load_tasks(), suite)
    if not tasks:
        raise typer.BadParameter(f"no tests in suite '{suite}'")
    specs = _pick_models(cfg, model)
    console.print(f"Running {len(tasks)} tests on {len(specs)} models, one test at a time.")

    def on_event(kind: str, payload) -> None:
        if kind == "test_begin":
            console.print(f"[bold]{payload['index'] + 1}/{payload['total']}[/] {payload['title']} …")
        elif kind == "test_done":
            parts = []
            for e in payload["entries"]:
                value = "skip" if e["skipped"] else "err" if e["error"] else _fmt(e["quality"], "", 0)
                parts.append(f"{e['label']} {value} ({_fmt(e['total_s'], 's', 0)})")
            console.print("    " + " · ".join(parts) + (f"  best: [green]{payload['best']}[/]" if payload["best"] else ""))

    result = asyncio.run(run_suite(cfg, suite, tasks, specs, use_judge=not no_judge, on_event=on_event))
    table = Table("model", "quality", "tests", "total time", "median", "TTFT", "tok/s", "cost",
                  title=f"{result.title}: averages over the {len(result.common)} tests every model answered")
    for t in sorted(result.totals, key=lambda t: (t.quality is None, -(t.quality or 0), t.total_s)):
        name = f"[bold green]{t.label} ★[/]" if t.label == result.best else t.label
        if t.truncated:
            name += f" [yellow]({t.truncated} ran out of tokens)[/]"
        table.add_row(name, _fmt(t.quality, "", 1), f"{t.tests_answered}/{len(result.tests)}", _fmt(t.total_s, "s", 0),
                      _fmt(t.median_s, "s", 1), _fmt(t.ttft_median_s, "s"), _fmt(t.tps_median, "", 0),
                      f"${t.cost_usd:.3f}")
    console.print(table)
    if result.best:
        console.print(f"Best pick for this suite: [bold green]{result.best}[/]")
    console.print(f"Judge cost: ${result.judge_cost_usd:.3f}. Saved to {result.folder}")


@app.command("report")
def report(
    run_id: str = typer.Argument(None, help="A folder name under runs/ (see Past runs); default: the latest run"),
    out: Path = typer.Option(None, "--out", "-o", help="Where to write it; default: report.html in the run's folder"),
) -> None:
    """Save a race or suite as one self-contained HTML file you can open anywhere or send."""
    from arena import report as report_mod
    from arena.race import RUNS_DIR

    run_id = run_id or report_mod.latest_run_id()
    if not run_id:
        console.print("[red]No saved runs yet.[/]")
        raise typer.Exit(1)
    try:
        page = report_mod.build_report(run_id)
    except report_mod.RunNotFound:
        console.print(f"[red]No run named {run_id!r} in {RUNS_DIR}.[/]")
        raise typer.Exit(1) from None
    out = out or RUNS_DIR / run_id / "report.html"
    out.write_text(page, encoding="utf-8")
    console.print(f"Report saved: [bold]{out}[/] ({len(page) // 1024} KB). Open it in any browser.")


@app.command("web")
def web(
    port: int = typer.Option(8000, help="Port to listen on"),
    host: str = typer.Option("127.0.0.1", help="Use 0.0.0.0 to let other machines on your network open it"),
    open_browser: bool = typer.Option(True, "--open/--no-open", help="Open the page in your browser"),
    public: bool = typer.Option(False, "--public", help="Public demo: one race at a time for everyone, others watch live"),
    races_per_hour: int = typer.Option(10, help="Public demo: most races visitors can start in an hour"),
    races_per_day: int = typer.Option(60, help="Public demo: most races visitors can start in a day"),
    custom_limit: int = typer.Option(2000, help="Public demo: most characters in a typed prompt; 0 turns it off"),
    max_race_min: float = typer.Option(7, help="Public demo: stop a race still running after this many minutes"),
) -> None:
    """Serve the arena's web page. With --public, it's safe to put on a public link (see README)."""
    import os
    import secrets
    import threading
    import webbrowser

    import uvicorn

    from arena.server import PublicMode, create_app
    from arena.tasks import MAX_CUSTOM_PROMPT

    url = f"http://{'localhost' if host in ('127.0.0.1', '0.0.0.0') else host}:{port}"
    mode = None
    if public:
        if host != "127.0.0.1":
            console.print("[yellow]Public mode is meant to listen on 127.0.0.1 only, behind the tunnel. "
                          f"You asked for {host}.[/]")
        from dotenv import load_dotenv

        from arena.config import ROOT

        load_dotenv(ROOT / ".env")  # ARENA_ADMIN_TOKEN may be there, to keep the same admin link across restarts
        token = os.environ.get("ARENA_ADMIN_TOKEN") or secrets.token_urlsafe(18)
        mode = PublicMode(admin_token=token, races_per_hour=races_per_hour, races_per_day=races_per_day,
                          custom_limit=max(0, min(custom_limit, MAX_CUSTOM_PROMPT)), max_race_s=max_race_min * 60)
        console.print(f"[bold]Public demo mode[/]: one race at a time, {races_per_hour}/hour and {races_per_day}/day, "
                      f"races stop after {max_race_min:g} min, own prompt "
                      + (f"up to {mode.custom_limit:,} characters" if mode.custom_limit else "off") + ", no full suite.")
        console.print(f"Your admin link (skips the caps, can stop any race; don't share it):\n  {url}/?admin={token}")
        url = f"{url}/?admin={token}"
    console.print(f"Arena running at [bold]{url.split('/?')[0]}[/]  (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(1.0, webbrowser.open, args=(url,)).start()
    uvicorn.run(create_app(public=mode), host=host, port=port, log_level="warning")


if __name__ == "__main__":
    app()
