"""Long project plans from messy notes, made and graded by script.

make_case(seed) invents a project (workstreams, tasks, owners, dates, costs, a few corrections), scatters it
through messy notes, and keeps the right answer. grade() reads the model's Markdown back and compares.

    uv run python experiments/long_proposal.py --plan    # show one example; spends nothing
    uv run python experiments/long_proposal.py           # 8 plans x 3 thinking settings

Seeds below TRAIN_FROM are for testing only. Practice examples for training must use seeds from TRAIN_FROM up.
"""

from __future__ import annotations

import argparse
import asyncio
import random
from datetime import date, datetime, timedelta

import proposal_check as pc
from arena.config import load_config
from arena.race import RUNS_DIR

TEST_SEEDS = range(1, 9)
TRAIN_FROM = 10_000
SECTIONS = ["Summary", "Schedule", "Budget", "Checklist", "Risks"]

PROJECTS = ["new branch office", "customer portal", "annual conference", "warehouse refit", "clinic expansion",
            "staff training program", "museum exhibit", "community kitchen"]
PEOPLE = ["Ana Reyes", "Ben Osei", "Carla Voss", "Dev Patel", "Ellen Park", "Farid Aziz", "Gita Rao", "Hugo Lind",
          "Ines Costa", "Jon Baker", "Kofi Mensah", "Lara Novak"]
STREAMS = {
    "Facilities": ["Sign the lease", "Paint the main hall", "Install lighting", "Fix the loading door", "Test fire alarms"],
    "Technology": ["Order laptops", "Set up the network", "Install printers", "Migrate shared files", "Run a security scan"],
    "Staffing": ["Post job ads", "Interview candidates", "Send offers", "Plan shift rota", "Run first-day orientation"],
    "Marketing": ["Design the logo", "Print flyers", "Launch the web page", "Book radio spots", "Email past customers"],
    "Legal": ["Review contracts", "File permits", "Update insurance", "Register the trademark", "Check data policy"],
    "Finance": ["Open a project account", "Collect vendor quotes", "Set up invoicing", "Audit first expenses", "Approve travel budget"],
}
RISKS = ["supplier might be late", "permit office is slow in summer", "two key people are on leave in the same week",
         "the power supply may not be enough", "prices could go up before we order", "nobody has tested the backup plan"]


def make_case(seed: int, streams: int = 5, tasks_each: int = 4) -> dict:
    rng = random.Random(seed)
    start = date(2027, rng.randint(1, 6), rng.randint(1, 28))
    names = rng.sample(sorted(STREAMS), streams)
    owners = dict(zip(names, rng.sample(PEOPLE, streams)))
    days = rng.sample(range(120), streams * tasks_each)  # all different, so the sorted order has no ties
    tasks = [{"stream": s, "task": t, "date": start + timedelta(days=days.pop()), "cost": rng.randrange(150, 9900, 50)}
             for s in names for t in rng.sample(STREAMS[s], tasks_each)]
    risks = rng.sample(RISKS, 4)

    day = lambda d: f"{d:%b} {d.day}"  # noqa: E731
    lines, late = [f"{owners[s]} runs {s.lower()}" for s in names], []
    changed = rng.sample(range(len(tasks)), 4)
    for i, t in enumerate(tasks):
        when, cost = t["date"], t["cost"]
        name = t["task"][0].lower() + t["task"][1:]
        if i in changed[:2]:  # the notes give an old cost first, and correct it further down
            cost = cost + rng.choice([200, 350, 600])
            late.append(f"correction: {name} is ${t['cost']:,} not ${cost:,}")
        elif i in changed[2:]:
            when = when - timedelta(days=rng.randint(121, 140))
            late.append(f"{name} moved from {day(when)} to {day(t['date'])}")
        lines.append(rng.choice([
            f"{name} ({t['stream'].lower()}) {day(when)}, ${cost:,}",
            f"{t['stream'].lower()}: {name} - ${cost:,} - by {day(when)}",
            f"by {day(when)} we {name}, thats {t['stream'].lower()}, cost ${cost:,}"]))
    lines += [f"worry: {r}" for r in risks]
    rng.shuffle(lines)
    rng.shuffle(late)
    # Three notes to a line, the way someone types during a meeting; corrections come last, as they would.
    notes = "\n".join(". ".join(lines[i:i + 3]) for i in range(0, len(lines), 3)) + "\n" + ". ".join(late)
    return {"id": f"plan_{seed:05d}", "notes": f"{rng.choice(PROJECTS)} notes, all dates {start.year}\n" + notes,
            "tasks": tasks, "owners": owners, "risks": risks}


def build_prompt(case: dict) -> str:
    return f"""Turn these messy meeting notes into a project plan in Markdown. Later notes correct earlier ones.

Notes:
{case['notes']}

Format:
- Start with one title line using a single #, then these ## sections in this order: {', '.join(SECTIONS)}. Write nothing else before or after.
- Summary: one short paragraph.
- Schedule: one table with the columns Date, Task, Owner. One row per task, named as in the notes, earliest first, dates like "Mar 5".
- Budget: one table with the columns Workstream, Cost. One row per workstream with the sum of its tasks, then a Total row.
- Checklist: one bullet per workstream with just its name, and under it a nested, unticked Markdown checkbox for each of its tasks, named the same way.
- Risks: one bullet for each worry in the notes."""


def norm(text: str) -> str:
    return " ".join(text.replace("*", "").strip(" .:").lower().split())


def task_key(text: str) -> str:
    return " ".join(w for w in norm(text).split() if w not in ("a", "an", "the"))


# "Security scan" for "Run a security scan" is the same task, so articles and a dropped first verb are forgiven.
TASK_NAMES = {key: norm(t) for ts in STREAMS.values() for t in ts
              for key in (task_key(t), task_key(t).split(" ", 1)[1])}


def task_name(text: str) -> str:
    return TASK_NAMES.get(task_key(text), norm(text))


def nested(tokens: list) -> list[tuple[int, str]]:
    """Every bullet as (depth, text)."""
    out, depth = [], 0
    for i, tok in enumerate(tokens):
        depth += (tok.type == "bullet_list_open") - (tok.type == "bullet_list_close")
        if tok.type == "list_item_open":
            inline = next((t for t in tokens[i + 1:] if t.type in ("inline", "list_item_close")), None)
            out.append((depth, inline.content if inline is not None and inline.type == "inline" else ""))
    return out


def grade(case: dict, answer: str) -> dict[str, bool]:
    text = answer.strip()
    headings, sections = pc.parse_sections(text)
    under = lambda name: sections.get(name, [])  # noqa: E731
    schedule, budget = pc.tables(under("Schedule")), pc.tables(under("Budget"))
    ordered = sorted(case["tasks"], key=lambda t: t["date"])
    want_rows = [[f"{t['date']:%b} {t['date'].day}".lower(), norm(t["task"]), norm(case["owners"][t["stream"]])] for t in ordered]
    got_rows = [[task_name(c) if i == 1 else norm(c) for i, c in enumerate(row)]
                for row in schedule[0][1:]] if len(schedule) == 1 else []
    sums = {s: sum(t["cost"] for t in case["tasks"] if t["stream"] == s) for s in case["owners"]}
    got_costs = {}
    if len(budget) == 1:
        for row in budget[0][1:]:
            digits = "".join(ch for ch in row[-1].split(".")[0] if ch.isdigit())
            got_costs[norm(row[0])] = int(digits) if digits else None
    want_costs = {norm(s): c for s, c in sums.items()}
    boxes = nested(under("Checklist"))
    groups: dict[str, list[str]] = {}
    current = None
    for depth, item in boxes:
        if depth == 1:
            current = groups.setdefault(norm(item), [])
        elif depth == 2 and current is not None:
            current.append(task_name(item[3:]) if item.startswith("[ ] ") else "not a checkbox")
        else:
            groups["nested too deep"] = []
    want_groups = {norm(s): sorted(norm(t["task"]) for t in case["tasks"] if t["stream"] == s) for s in case["owners"]}
    header = lambda found: [norm(c) for c in found[0][0]] if len(found) == 1 else []  # noqa: E731
    return {
        "title": [h for h in headings if h[0] == 1] == headings[:1] and text.startswith("# "),
        "sections": [h[1] for h in headings if h[0] == 2] == SECTIONS,
        "tables": header(schedule) == ["date", "task", "owner"] and header(budget) == ["workstream", "cost"],
        "schedule right": sorted(got_rows) == sorted(want_rows),
        "schedule in order": [r[0] for r in got_rows] == [r[0] for r in want_rows],
        "sums right": {k: v for k, v in got_costs.items() if k != "total"} == want_costs,
        "total right": got_costs.get("total") == sum(sums.values()),
        "checklist": {k: sorted(v) for k, v in groups.items()} == want_groups,
        "risks": len(nested(under("Risks"))) == len(case["risks"]),
        "clean marks": not pc.FAKE_MARKS.search(text),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Check how well GLM 5.3 Flash writes a long plan from messy notes.")
    p.add_argument("--plan", action="store_true", help="show one prompt and the worst-case cost; spends nothing")
    p.add_argument("--yes", action="store_true", help="don't ask before starting")
    args = p.parse_args()
    cfg = load_config()
    specs = pc.variants(cfg)
    cases = [make_case(seed) for seed in TEST_SEEDS]
    ceiling = sum(len(cases) * (4_000 * s.price_in + cfg.run.max_tokens * s.price_out) / 1e6 for s in specs)
    print(f"{pc.MODEL}: {len(cases)} long plans x {len(specs)} settings = {len(cases) * len(specs)} answers, at most ${ceiling:.2f}.")
    if args.plan:
        print("\n" + build_prompt(cases[0]))
        return
    if not cfg.provider_for(specs[0]).api_key:
        p.error("FIREWORKS_API_KEY is not set: copy your .env into this folder")
    if not args.yes and input("This uses Fireworks credit. Start? [y/N] ").strip().lower() != "y":
        return
    asyncio.run(pc.run(cfg, cases, RUNS_DIR / f"{datetime.now():%Y-%m-%d_%H%M%S}_long-plans",
                       build=build_prompt, check=grade))


if __name__ == "__main__":
    main()
