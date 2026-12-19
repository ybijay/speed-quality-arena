"""A saved race or suite as one self-contained HTML file: the web page with the run's data inside it.

The file needs no server and no network: its CSS, script, chart (drawn as SVG when it opens) and score
popups are all inline. Open it in any browser, or send it to someone.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

from arena import race as race_mod

WEB_DIR = Path(__file__).parent / "web"
MAIN_SCRIPT = "<script>\nconst $ = "  # where the page's own script starts; the data goes just before it


def folder_name(folder: str) -> str:
    """The last part of a run folder's path, whichever machine wrote it (Windows or not)."""
    return re.split(r"[\\/]", folder.rstrip("\\/"))[-1]


class RunNotFound(LookupError):
    pass


def load_run(run_id: str) -> dict:
    """A saved run by its folder name, with "kind" set to "race" or "suite"."""
    if not run_id or "/" in run_id or "\\" in run_id or ".." in run_id:
        raise RunNotFound(run_id)
    for name, kind in (("results.json", "race"), ("suite.json", "suite")):
        path = race_mod.RUNS_DIR / run_id / name
        if path.is_file():
            return {"kind": kind, **json.loads(path.read_text(encoding="utf-8"))}
    raise RunNotFound(run_id)


def latest_run_id() -> str | None:
    found = [*race_mod.RUNS_DIR.glob("*/results.json"), *race_mod.RUNS_DIR.glob("*/suite.json")]
    return max((p.parent.name for p in found), default=None)


def build_report(run_id: str, hide_folder: bool = False) -> str:
    """hide_folder: keep only the run folder's name, not where it is on disk (for the public demo)."""
    data = load_run(run_id)
    if hide_folder and data.get("folder"):
        data["folder"] = folder_name(data["folder"])
    for entry in data.get("entries", []):  # thinking can be tens of thousands of tokens; the answer is kept
        entry.get("completion", {}).pop("reasoning", None)
    data["run_id"] = run_id
    data["exported_at"] = datetime.now().isoformat(timespec="minutes")
    page = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    if MAIN_SCRIPT not in page:
        raise RuntimeError("index.html changed shape: can't find where to put the report data")
    # "</" would end the script element early if a model's answer contains "</script>".
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    title = f"{data.get('title') or run_id} · Speed vs Quality Arena"
    page = page.replace("<title>Speed vs Quality Arena</title>", f"<title>{_escape(title)}</title>", 1)
    return page.replace(MAIN_SCRIPT, f"<script>window.ARENA_REPORT = {payload};</script>\n{MAIN_SCRIPT}", 1)


def _escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
