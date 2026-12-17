"""Arena tasks: GenBench-format tests (prompt + rubric), and their automatic grading via GenBench."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from functools import cached_property
from importlib.resources import files
from pathlib import Path

from genbench.config import PassMark, ValidatorSettings
from genbench.grade.engine import Grade, GradeContext, grade_test
from genbench.grade.validators import ValidatorRunner
from genbench.pack.loader import LoadedPack, LoadedTest, load_pack
from genbench.runner import build_messages, context_needed
from genbench.pack.models import BenchTest

from arena.config import ROOT, ConfigError

TASKS_DIR = ROOT / "tasks"
DEFAULT_PASS = PassMark(accuracy=70)
BUILTIN_PACKS = Path(str(files("genbench") / "builtin_packs"))


@dataclass
class Task:
    key: str
    title: str
    loaded: LoadedTest
    suite: str = "arena"  # "arena" for tasks.toml entries, "genbench" for GenBench's built-in tests

    @property
    def test(self) -> BenchTest:
        return self.loaded.test

    @property
    def pack_dir(self) -> Path:
        return self.loaded.pack.dir

    @cached_property
    def _messages(self) -> list[dict]:
        # GenBench builds the prompt: {{vars}}, generated long-context logs, system and multi-turn messages.
        return build_messages(self.loaded)

    def messages(self) -> list[dict]:
        return [dict(m) for m in self._messages]

    @property
    def prompt(self) -> str:
        """The last user message, as shown on the page and given to the judge."""
        users = [m["content"] for m in self._messages if m.get("role") == "user"]
        return users[-1] if users else ""

    @property
    def judged(self) -> bool:
        """Long-context tests hide facts in a generated log too big to hand the judge, and their rubrics
        check the exact answers, so they're graded by rubric alone."""
        return self.test.context is None

    @property
    def prompt_tokens(self) -> int:
        """Rough prompt size, for skipping models whose context window is too small."""
        return context_needed(self._messages)


def _pack_path(ref: str) -> Path:
    if ref.startswith("genbench:"):
        return BUILTIN_PACKS / ref.split(":", 1)[1] / "pack.json"
    return TASKS_DIR / ref / "pack.json"


def _load(path: Path) -> LoadedPack:
    loaded, issues = load_pack(path)
    if loaded is None:
        raise ConfigError(f"can't load {path}: " + "; ".join(i.message for i in issues))
    return loaded


def load_tasks(tasks_file: Path | None = None) -> dict[str, Task]:
    """The tasks in tasks.toml, then every GenBench built-in test under its own id."""
    data = tomllib.loads((tasks_file or TASKS_DIR / "tasks.toml").read_text(encoding="utf-8"))
    tasks: dict[str, Task] = {}
    for key, raw in data.items():
        pack = _load(_pack_path(raw["pack"]))
        test = next((t for t in pack.pack.tests if t.id == raw["test"]), None)
        if test is None:
            raise ConfigError(f"task '{key}': pack {raw['pack']} has no test '{raw['test']}'")
        tasks[key] = Task(key, raw.get("title", test.name), LoadedTest(test, pack))
    for path in sorted(BUILTIN_PACKS.glob("*/pack.json")):
        pack = _load(path)
        for test in pack.pack.tests:
            tasks.setdefault(test.id, Task(test.id, test.name, LoadedTest(test, pack), suite="genbench"))
    return tasks


def suite_tasks(tasks: dict[str, Task], suite: str) -> list[Task]:
    return [t for t in tasks.values() if t.suite == suite]


@dataclass
class AutoScore:
    score: float  # 0-100, what the task's rubric says this test contributes
    accuracy: float
    quality: float
    passed: bool | None
    checks: list[dict]


def auto_grade(task: Task, answer: str, workdir: Path, thinking: str = "") -> AutoScore:
    """Grade with the task's rubric. Never runs generated code (GenBench only syntax-checks it)."""
    ctx = GradeContext(
        validators=ValidatorRunner(ValidatorSettings.model_validate({})),
        workdir=workdir,
        pack_dir=task.pack_dir,
        default_pass_mark=DEFAULT_PASS,
    )
    grade: Grade = grade_test(task.test, answer, ctx, thinking=thinking)
    checks = [
        {"section": c.section, "expect": c.expect, "met": c.met, "points": c.points, "max": c.max_points, "note": c.note}
        for c in grade.checks
    ]
    return AutoScore(grade.category_score, grade.accuracy, grade.quality, grade.passed, checks)
