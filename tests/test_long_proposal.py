import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import plans as lp  # noqa: E402

CASE = lp.make_case(1)


def perfect(case):
    day = lambda d: f"{d:%b} {d.day}"  # noqa: E731
    out = ["# Project Plan", "", "## Summary", "A plan.", "", "## Schedule", "| Date | Task | Owner |", "|---|---|---|"]
    out += [f"| {day(t['date'])} | {t['task']} | {case['owners'][t['stream']]} |"
            for t in sorted(case["tasks"], key=lambda t: t["date"])]
    out += ["", "## Budget", "| Workstream | Cost |", "|---|---:|"]
    sums = {s: sum(t["cost"] for t in case["tasks"] if t["stream"] == s) for s in case["owners"]}
    out += [f"| {s} | ${c:,} |" for s, c in sums.items()] + [f"| **Total** | **${sum(sums.values()):,}** |"]
    out += ["", "## Checklist"]
    for s in case["owners"]:
        out += [f"- **{s}**"] + [f"  - [ ] {t['task']}" for t in case["tasks"] if t["stream"] == s]
    return "\n".join(out + ["", "## Risks"] + [f"- {r}" for r in case["risks"]]) + "\n"


def missed(text, case=CASE):
    return {k for k, ok in lp.grade(case, text).items() if not ok}


def test_perfect_plans_pass():
    for seed in [*range(1, 60), *range(lp.TRAIN_FROM, lp.TRAIN_FROM + 200)]:
        case = lp.make_case(seed)
        assert missed(perfect(case), case) == set()


def test_cases_repeat_exactly_and_differ():
    assert lp.make_case(3) == lp.make_case(3)
    assert lp.make_case(3)["notes"] != lp.make_case(4)["notes"]


def test_notes_hold_everything_needed():
    for seed in [*range(1, 60), *range(lp.TRAIN_FROM, lp.TRAIN_FROM + 200)]:
        case = lp.make_case(seed)
        for t in case["tasks"]:
            assert t["task"].lower() in case["notes"].lower()
            assert f"${t['cost']:,}" in case["notes"] and f"{t['date']:%b} {t['date'].day}" in case["notes"]
        assert all(o in case["notes"] for o in case["owners"].values()) and all(r in case["notes"] for r in case["risks"])


GOOD = perfect(CASE)
ROWS = re.findall(r"^\| [A-Z][a-z]{2} \d+ .*\n", GOOD, re.MULTILINE)


@pytest.mark.parametrize("text,check", [
    (GOOD.replace(ROWS[0] + ROWS[1], ROWS[1] + ROWS[0]), "schedule in order"),
    (GOOD.replace(ROWS[0], ""), "schedule right"),
    (GOOD.replace("  - [ ]", "- [ ]"), "checklist"),
    (GOOD.replace("  - [ ]", "  -"), "checklist"),
    (GOOD.replace("**Total** | **$", "**Total** | **$1"), "total right"),
    (GOOD.replace(f"- {CASE['risks'][0]}\n", ""), "risks"),
    ("Sure!\n\n" + GOOD, "title"),
    (re.sub(r"^\| (\w+) \| \$", r"| \1 | $1", GOOD, count=1, flags=re.MULTILINE), "sums right"),
])
def test_each_fault_is_caught(text, check):
    assert text != GOOD
    assert check in missed(text)


def test_shortened_task_names_are_forgiven():
    names = [lp.norm(t) for ts in [*lp.STREAMS.values(), *lp.TRAIN_STREAMS.values()] for t in ts]
    assert len(set(names)) == len(names) and {lp.task_name(t) for t in names} == set(names)
    assert lp.task_name("Security scan") == "run a security scan"
    assert lp.task_name("Shift rota") == "plan shift rota"
    assert lp.task_name("Open project account") == "open a project account"
    assert lp.task_name("Buy a boat") == "buy a boat"
    shorter = GOOD.replace("Run a security scan", "Security scan")
    assert shorter != GOOD and missed(shorter) == set()


def test_test_plans_have_not_changed_since_the_first_run():
    import hashlib

    text = "".join(lp.build_prompt(lp.make_case(seed)) for seed in range(1, 9))
    assert hashlib.sha256(text.encode()).hexdigest() == "fcb5ec71a7e6762804ad82ab5d17ccabe6bde707a83484a222d9611a33922038"


def test_practice_shares_nothing_with_the_tests():
    flat = lambda streams: {t for ts in streams.values() for t in ts}  # noqa: E731
    for test, train in [(lp.PROJECTS, lp.TRAIN_PROJECTS), (lp.PEOPLE, lp.TRAIN_PEOPLE), (lp.STREAMS, lp.TRAIN_STREAMS),
                        (flat(lp.STREAMS), flat(lp.TRAIN_STREAMS)), (lp.TEST_LINES, lp.TRAIN_LINES), (lp.RISKS, lp.TRAIN_RISKS)]:
        assert not set(test) & set(train)


def test_reward_prefers_right_plans():
    assert lp.reward(CASE, GOOD) == 1.0
    assert 0 < lp.reward(CASE, GOOD.replace("- [ ]", "-")) < 0.5
    assert lp.reward(CASE, "") <= 0.1


def test_spending_limit_stops_the_run(tmp_path):
    import asyncio

    import proposal_check as pc
    from fake_server import make_transport
    from test_thinking import config

    text = asyncio.run(pc.run(config(), [CASE], tmp_path, make_transport({"flash": GOOD}),
                              build=lp.build_prompt, check=lp.grade, budget=0.01))
    assert "Stopped after 0 of 1" in text
