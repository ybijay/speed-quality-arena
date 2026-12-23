"""Can GLM 5.3 Flash turn messy notes into a cleanly formatted one-page proposal?

A script grades every answer, so there's no judge. Formatting is read with a real Markdown parser: a table or
checklist counts only if it would display as one.

    uv run python experiments/proposal_check.py --plan   # show the first prompt; spends nothing
    uv run python experiments/proposal_check.py          # 8 proposals x 3 thinking settings
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
from collections import Counter
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import httpx

from arena.client import stream_chat
from arena.config import Config, ModelSpec, load_config
from arena.race import RUNS_DIR
from md_read import FAKE_MARKS, MD, lists, parse_sections, tables
from thinking_test import MODEL, variants

CASES = json.loads((Path(__file__).parent / "proposal_cases.json").read_text(encoding="utf-8"))
TASK = re.compile(r"\[[ xX]\]\s+\S")
PLACEHOLDER = re.compile(r"\[(?:your|insert|name|date|company|amount|tbd|x+)\b[^\]]*\](?!\()|\bTBD\b|\blorem ipsum\b", re.IGNORECASE)
MONEY = re.compile(r"\$\s?(\d[\d,]*(?:\.\d+)?)(\s?[kK]\b)?")


def build_prompt(case: dict) -> str:
    rules = ["Start with one title line using a single #. Write nothing before it and nothing after the proposal.",
             "Use exactly these section headings, in this order, each with ##: " + ", ".join(case["sections"]) + "."]
    t = case["table"]
    rules.append(f"In {t['section']}, include one table with exactly these columns: {', '.join(t['columns'])}. "
                 f"It must have {t['rows']} rows below the header"
                 + (", the last one a total." if has_total(case) else "."))
    if case["numbered"]:
        rules.append(f"In {case['numbered']['section']}, include one numbered list with exactly {case['numbered']['items']} steps.")
    rules.append(f"In {case['bullets']['section']}, include a bulleted list with at least {case['bullets']['min']} bullets.")
    rules.append(f"In {case['checklist']['section']}, include a checklist of exactly {case['checklist']['items']} unticked "
                 "checkboxes in Markdown.")
    rules.append(f"Keep it under {case['limit']} words. Keep every name, number and date from the notes. "
                 "Don't make up any costs, and leave no placeholders.")
    return ("Turn these messy notes into a one-page project proposal in Markdown.\n\nNotes:\n" + case["notes"]
            + "\n\nFormat:\n" + "\n".join(f"- {r}" for r in rules))


def has_total(case: dict) -> bool:
    return case["table"]["columns"] in (["Item", "Cost"], ["Site", "Racks"])


def money(text: str) -> set[float]:
    return {float(n.replace(",", "")) * (1000 if k else 1) for n, k in MONEY.findall(text)}


def grade(case: dict, answer: str) -> dict[str, bool]:
    """Each check's result. The first group is formatting, the second is content."""
    text = answer.strip()
    headings, sections = parse_sections(text)
    under = lambda name: sections.get(name, [])  # noqa: E731
    t = case["table"]
    found_tables = tables(under(t["section"]))
    table = found_tables[0] if len(found_tables) == 1 else []
    boxes = lists(under(case["checklist"]["section"]), "bullet")
    checks = {
        "title": [h for h in headings if h[0] == 1] == headings[:1] and text.startswith("# "),
        "sections": [h[1] for h in headings if h[0] == 2] == case["sections"],
        "table": bool(table) and [c.lower() for c in table[0]] == [c.lower() for c in t["columns"]]
        and len(table) - 1 == t["rows"] and all(all(cell for cell in row) for row in table),
        "bullets": any(len(items) >= case["bullets"]["min"] for items in lists(under(case["bullets"]["section"]), "bullet")),
        "checklist": len(boxes) == 1 and len(boxes[0]) == case["checklist"]["items"]
        and all(TASK.match(item) and item.startswith("[ ]") for item in boxes[0]),
        "clean marks": not FAKE_MARKS.search(text) and "**" not in "".join(
            c.content for tok in MD.parse(text) for c in (tok.children or []) if c.type == "text"),
    }
    if case["numbered"]:
        numbered = lists(under(case["numbered"]["section"]), "ordered")
        checks["numbered list"] = len(numbered) == 1 and len(numbered[0]) == case["numbered"]["items"]
    # Costs may come from the notes, with or without a $ sign there, and nowhere else. Simple sums and
    # differences of those are allowed, since a proposal may well work out a saving.
    known = {float(n.replace(",", "")) for n in re.findall(r"\d[\d,]*(?:\.\d+)?", case["notes"])}
    derived = known | {abs(a - b) for a in known for b in known} | {a + b for a in known for b in known} | {
        12 * abs(a - b) for a in known for b in known}
    checks["facts kept"] = all(any(re.search(rf"(?<![\d,.]){re.escape(v)}(?!\d)", text, re.IGNORECASE)
                                   for v in fact.split("|")) for fact in case["facts"])
    checks["no invented costs"] = money(text) <= derived
    checks["no placeholders"] = not PLACEHOLDER.search(text)
    checks["length"] = len(re.findall(r"[A-Za-z0-9$%][\w$%,.'’-]*", text)) <= case["limit"]
    return checks


def report(rows: list[dict], cost: float) -> str:
    lines = ["# Document check: GLM 5.3 Flash", "",
             "A document passes only if every check passes.", "",
             "| Setting | Passed | Seconds | Tokens | Failed checks |", "|---|---:|---:|---:|---|"]
    for setting in dict.fromkeys(r["setting"] for r in rows):
        mine = [r for r in rows if r["setting"] == setting and not r["error"]]
        errors = sum(bool(r["error"]) for r in rows if r["setting"] == setting)
        misses = Counter(name for r in mine for name, ok in r["checks"].items() if not ok)
        n = max(1, len(mine))
        detail = ", ".join(f"{k} {v}" for k, v in misses.most_common()) or "none"
        lines.append(f"| {setting} | {sum(all(r['checks'].values()) for r in mine)}/{len(mine)} "
                     f"| {sum(r['total_s'] for r in mine) / n:.1f} | {sum(r['tokens'] for r in mine) / n:,.0f} "
                     f"| {detail}{f'; {errors} errors' if errors else ''} |")
    return "\n".join(lines + ["", f"Cost of the answers received: ${cost:.3f}."]) + "\n"


def answer_ceiling(cfg: Config, spec: ModelSpec, messages: list[dict]) -> float:
    """The most one answer can cost. A token is at least about two characters in these prompts."""
    chars = sum(len(m["content"]) for m in messages)
    return (chars / 2 * spec.price_in + (spec.max_tokens or cfg.run.max_tokens) * spec.price_out) / 1e6


async def run(cfg: Config, cases: list[dict], folder: Path, transport: httpx.AsyncBaseTransport | None = None,
              build=build_prompt, check=grade, specs: list[ModelSpec] | None = None, budget: float | None = None) -> str:
    folder.mkdir(parents=True, exist_ok=True)
    specs = specs or variants(cfg)
    rows: list[dict] = []
    cost, spent, text = 0.0, 0.0, ""  # spent counts a failed answer at its worst case, since it may be billed
    async with httpx.AsyncClient(timeout=cfg.run.timeout_s, transport=transport) as client:
        for n, case in enumerate(cases, 1):
            messages = [{"role": "user", "content": build(case)}]
            ceilings = [answer_ceiling(cfg, s, messages) for s in specs]
            if budget is not None and spent + sum(ceilings) > budget:
                note = f"Stopped after {n - 1} of {len(cases)}: the next could have passed the ${budget:.2f} limit."
                text = report(rows, cost) + "\n" + note + "\n"
                break
            print(f"{n}/{len(cases)} {case['id']} ...", flush=True)
            done = await asyncio.gather(*(stream_chat(
                client, cfg.provider_for(s), s, messages, max_tokens=cfg.run.max_tokens,
                temperature=cfg.run.temperature, timeout_s=cfg.run.timeout_s) for s in specs))
            for c, ceiling in zip(done, ceilings):
                checks = {} if c.error else check(case, c.answer)
                missed = [k for k, ok in checks.items() if not ok]
                print(f"    {c.label:8} {c.total_s:6.1f}s  " + (c.error or ("missed: " + ", ".join(missed) if missed else "passed")))
                rows.append({"case": case["id"], "setting": c.label, "total_s": c.total_s, "tokens": c.completion_tokens,
                             "error": c.error, "checks": checks})
                cost += c.cost_usd
                spent += ceiling if c.error else c.cost_usd
                (folder / f"{case['id']}_{c.label}.json").write_text(json.dumps(asdict(c), indent=2), encoding="utf-8")
            text = report(rows, cost)
            (folder / "rows.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
            (folder / "summary.md").write_text(text, encoding="utf-8")
    (folder / "summary.md").write_text(text, encoding="utf-8")
    print(f"\n{text}\nSaved to {folder}")
    return text


def main() -> None:
    p = argparse.ArgumentParser(description="Check how well GLM 5.3 Flash formats a project proposal.")
    p.add_argument("--plan", action="store_true", help="show the first prompt and the worst-case cost; spends nothing")
    p.add_argument("--yes", action="store_true", help="don't ask before starting")
    args = p.parse_args()
    cfg = load_config()
    specs = variants(cfg)
    ceiling = sum(len(CASES) * (2_000 * s.price_in + cfg.run.max_tokens * s.price_out) / 1e6 for s in specs)
    print(f"{MODEL}: {len(CASES)} proposals x {len(specs)} settings = {len(CASES) * len(specs)} answers, at most ${ceiling:.2f}.")
    if args.plan:
        print("\n" + build_prompt(CASES[0]))
        return
    if not cfg.provider_for(specs[0]).api_key:
        p.error("FIREWORKS_API_KEY is not set: copy your .env into this folder")
    if not args.yes and input("This uses Fireworks credit. Start? [y/N] ").strip().lower() != "y":
        return
    asyncio.run(run(cfg, CASES, RUNS_DIR / f"{datetime.now():%Y-%m-%d_%H%M%S}_proposals"))


if __name__ == "__main__":
    main()
