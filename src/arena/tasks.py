"""Arena tasks: GenBench-format tests (prompt + rubric), and their automatic grading via GenBench."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

from genbench.config import PassMark, ValidatorSettings
from genbench.grade.engine import Grade, GradeContext, grade_test
from genbench.grade.validators import ValidatorRunner
from genbench.pack.loader import load_pack
from genbench.pack.models import BenchTest

from arena.config import ROOT, ConfigError

TASKS_DIR = ROOT / "tasks"
DEFAULT_PASS = PassMark(accuracy=70)


@dataclass
class Task:
    key: str
    title: str
    test: BenchTest
    pack_dir: Path

    @property
    def prompt(self) -> str:
        text = self.test.prompt_text(self.pack_dir)
        if text is None:
            raise ConfigError(f"task '{self.key}' uses a multi-message test, which the arena doesn't support yet")
        return text

    def messages(self) -> list[dict]:
        msgs = [{"role": "system", "content": self.test.system}] if self.test.system else []
        return msgs + [{"role": "user", "content": self.prompt}]


def _pack_path(ref: str) -> Path:
    if ref.startswith("genbench:"):
        return Path(str(files("genbench") / "builtin_packs" / ref.split(":", 1)[1] / "pack.json"))
    return TASKS_DIR / ref / "pack.json"


def load_tasks(tasks_file: Path | None = None) -> dict[str, Task]:
    data = tomllib.loads((tasks_file or TASKS_DIR / "tasks.toml").read_text(encoding="utf-8"))
    tasks: dict[str, Task] = {}
    for key, raw in data.items():
        path = _pack_path(raw["pack"])
        loaded, issues = load_pack(path)
        if loaded is None:
            raise ConfigError(f"task '{key}': can't load {path}: " + "; ".join(i.message for i in issues))
        test = next((t for t in loaded.pack.tests if t.id == raw["test"]), None)
        if test is None:
            raise ConfigError(f"task '{key}': pack {raw['pack']} has no test '{raw['test']}'")
        tasks[key] = Task(key, raw.get("title", test.name), test, path.parent)
    return tasks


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
