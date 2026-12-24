"""Long project plans from messy notes, made and graded by script. Needs only markdown-it-py, so the training
environment can use it too.

make_case(seed) invents a project (workstreams, tasks, owners, dates, costs, a few corrections), scatters it
through messy notes, and keeps the right answer. grade() reads the model's Markdown back and compares.

Seeds from TRAIN_FROM up are practice. They draw on different projects, people, tasks, risks and phrasing than
the test seeds below it, so a better test score can't come from having seen the same tasks in training.
"""

from __future__ import annotations

import random
from datetime import date, timedelta

from md_read import FAKE_MARKS, parse_sections, tables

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
TEST_LINES = ["{name} ({stream}) {when}, ${cost:,}", "{stream}: {name} - ${cost:,} - by {when}",
              "by {when} we {name}, thats {stream}, cost ${cost:,}"]
RISKS = ["supplier might be late", "permit office is slow in summer", "two key people are on leave in the same week",
         "the power supply may not be enough", "prices could go up before we order", "nobody has tested the backup plan"]


TRAIN_PROJECTS = ["bakery relaunch", "youth football league", "hotel renovation", "mobile app release", "charity gala",
                  "farm store", "dental office merger", "film festival", "bike share pilot", "school theater season"]
TRAIN_PEOPLE = ["Maya Stone", "Omar Farouk", "Petra Klein", "Quinn Doyle", "Rosa Jimenez", "Sven Holm", "Tara Singh",
                "Uma Iyer", "Victor Hale", "Wendy Cho", "Yusuf Kaya", "Zoe Martin", "Andre Dupont", "Bella Moreno"]
TRAIN_STREAMS = {
    "Operations": ["Map the delivery route", "Buy safety gear", "Label the storage room", "Rent a forklift", "Schedule deep cleaning", "Order uniforms"],
    "Design": ["Sketch the floor plan", "Pick paint colors", "Build a prototype", "Photograph the site", "Finalize the menu", "Draft signage"],
    "Outreach": ["Call local schools", "Invite the mayor", "Host an open house", "Recruit volunteers", "Mail thank-you cards", "Survey neighbors"],
    "Security": ["Change the locks", "Hire night guards", "Mount cameras", "Write the visitor policy", "Rehearse the evacuation", "Issue key cards"],
    "Catering": ["Taste sample dishes", "Reserve folding tables", "Order drinks", "Confirm allergies", "Rent dishware", "Hire servers"],
    "Transport": ["Lease two vans", "Renew parking passes", "Train the drivers", "Book the shuttle", "Service the trucks", "Publish the bus timetable"],
    "Quality": ["Inspect the wiring", "Calibrate the scales", "Collect feedback forms", "Fix reported defects", "Repeat the load test", "Archive old records"],
}
TRAIN_LINES = ["{name}: due {when}, budget ${cost:,}, team {stream}", "{stream} team will {name} on {when} for ${cost:,}",
               "${cost:,} to {name}, {stream}, {when}", "{when} - {name} [{stream}] ${cost:,}",
               "need to {name} before {when} ends ({stream}, ${cost:,})"]
TRAIN_RISKS = ["rain could cancel the outdoor part", "the grant is not confirmed yet", "one vendor has bad reviews",
               "parking is limited on weekends", "our insurance quote expires soon", "volunteers may drop out",
               "the old software might not export cleanly", "holiday shipping is slow"]


def make_case(seed: int) -> dict:
    rng = random.Random(seed)
    practice = seed >= TRAIN_FROM
    if practice:
        projects, people, all_streams, templates, all_risks = (
            TRAIN_PROJECTS, TRAIN_PEOPLE, TRAIN_STREAMS, TRAIN_LINES, TRAIN_RISKS)
        streams, tasks_each = rng.choice([(4, 4), (4, 5), (5, 4), (5, 5), (6, 4)])
    else:
        projects, people, all_streams, templates, all_risks = PROJECTS, PEOPLE, STREAMS, TEST_LINES, RISKS
        streams, tasks_each = 5, 4
    start = date(2027, rng.randint(1, 6), rng.randint(1, 28))
    names = rng.sample(sorted(all_streams), streams)
    owners = dict(zip(names, rng.sample(people, streams)))
    days = rng.sample(range(120), streams * tasks_each)  # all different, so the sorted order has no ties
    tasks = [{"stream": s, "task": t, "date": start + timedelta(days=days.pop()), "cost": rng.randrange(150, 9900, 50)}
             for s in names for t in rng.sample(all_streams[s], tasks_each)]
    risks = rng.sample(all_risks, 4)

    day = lambda d: f"{d:%b} {d.day}"  # noqa: E731
    lines, late = [f"{owners[s]} runs {s.lower()}" for s in names], []
    changed = rng.sample(range(len(tasks)), 4)
    for i, t in enumerate(tasks):
        when, cost = t["date"], t["cost"]
        name = t["task"][0].lower() + t["task"][1:]
        if i in changed[:2]:  # the notes give an old cost first, and correct it further down
            cost = cost + rng.choice([200, 350, 600])
            late.append(f"{name} now costs ${t['cost']:,}, forget the ${cost:,}" if practice
                        else f"correction: {name} is ${t['cost']:,} not ${cost:,}")
        elif i in changed[2:]:
            when = when - timedelta(days=rng.randint(121, 140))
            late.append(f"new date to {name}: {day(t['date'])} instead of {day(when)}" if practice
                        else f"{name} moved from {day(when)} to {day(t['date'])}")
        lines.append(rng.choice(templates).format(name=name, stream=t["stream"].lower(), when=day(when), cost=cost))
    lines += [f"worry: {r}" for r in risks]
    rng.shuffle(lines)
    rng.shuffle(late)
    # Three notes to a line, the way someone types during a meeting; corrections come last, as they would.
    notes = "\n".join(". ".join(lines[i:i + 3]) for i in range(0, len(lines), 3)) + "\n" + ". ".join(late)
    return {"id": f"plan_{seed:05d}", "notes": f"{rng.choice(projects)} notes, all dates {start.year}\n" + notes,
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
TASK_NAMES = {key: norm(t) for ts in [*STREAMS.values(), *TRAIN_STREAMS.values()] for t in ts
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
    headings, sections = parse_sections(text)
    under = lambda name: sections.get(name, [])  # noqa: E731
    schedule, budget = tables(under("Schedule")), tables(under("Budget"))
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
        "clean marks": not FAKE_MARKS.search(text),
    }


def reward(case: dict, answer: str) -> float:
    """What training aims for: 1 for a fully right plan, and up to 0.5 for how close a wrong one came."""
    checks = grade(case, answer)
    return 1.0 if all(checks.values()) else 0.5 * sum(checks.values()) / len(checks)
