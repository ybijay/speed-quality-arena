import asyncio
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import proposal_check as pc  # noqa: E402
from fake_server import make_transport  # noqa: E402
from test_thinking import config  # noqa: E402

CASE = pc.CASES[0]
GOOD = """# Check-in Kiosks for Maple Street Clinic

## Summary
Dana Ortiz asks for 3 kiosks to cut a 14 minute wait to under 5.

## Goals
Shorter waits.

## Timeline
1. Start on Mar 2
2. Pilot on Mar 23
3. All live on Apr 13

## Budget
| Item | Cost |
|---|---:|
| Hardware | $7,200 |
| Software setup | $4,500 |
| Training | $1,300 |
| **Total** | **$13,000** |

## Risks
- **Screens:** some patients may prefer the desk
- Lobby wifi is flaky

## Next Steps
- [ ] Approve budget
- [ ] Order kiosks
- [ ] Fix wifi
- [ ] Book training
"""


def missed(text):
    return {k for k, ok in pc.grade(CASE, text).items() if not ok}


def test_good_proposal_passes():
    assert missed(GOOD) == set()


@pytest.mark.parametrize("old,new,check", [
    ("# Check-in", "Here is your proposal:\n\n# Check-in", "title"),
    ("## Goals", "## Our Goals", "sections"),
    ("## Goals", "**Goals**", "sections"),
    ("|---|---:|\n", "", "table"),
    ("| Training | $1,300 |\n", "", "table"),
    ("- [ ] Fix wifi", "- [] Fix wifi", "checklist"),
    ("- [ ] Fix wifi", "☐ Fix wifi", "checklist"),
    ("- [ ] Fix wifi\n", "", "checklist"),
    ("- [ ] Fix wifi", "- [x] Fix wifi", "checklist"),
    ("- Lobby", "• Lobby", "clean marks"),
    ("**Screens:**", "**Screens:", "clean marks"),
    ("2. Pilot", "Pilot", "numbered list"),
    ("Dana Ortiz", "The sponsor", "facts kept"),
    ("Shorter waits.", "Shorter waits, saving $90,000.", "no invented costs"),
    ("Shorter waits.", "Contact [Your Name].", "no placeholders"),
    ("Shorter waits.", "word " * 460, "length"),
])
def test_each_fault_is_caught(old, new, check):
    assert old in GOOD
    assert check in missed(GOOD.replace(old, new, 1))


def test_whole_answer_in_a_code_fence_fails():
    assert "title" in missed("```markdown\n" + GOOD + "```")


def test_every_case_is_consistent():
    for case in pc.CASES:
        for part in ("table", "bullets", "checklist", "numbered"):
            assert case[part] is None or case[part]["section"] in case["sections"], case["id"]
        assert case["table"]["section"] != case["checklist"]["section"]


def test_run_grades_every_setting(tmp_path):
    text = asyncio.run(pc.run(config(), [CASE], tmp_path, make_transport({"flash": GOOD})))
    assert text.count("| 1/1 |") == 3
    assert (tmp_path / "summary.md").exists() and (tmp_path / "clinic_kiosk_low.json").exists()
