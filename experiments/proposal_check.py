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
from markdown_it import MarkdownIt

from arena.client import stream_chat
from arena.config import Config, load_config
from arena.race import RUNS_DIR
from thinking_test import MODEL, SETTINGS, variants

CASES = json.loads((Path(__file__).parent / "proposal_cases.json").read_text(encoding="utf-8"))
MD = MarkdownIt("commonmark").enable("table")
TASK = re.compile(r"\[[ xX]\]\s+\S")
FAKE_MARKS = re.compile(r"^\s*(?:[•●▪◦‣·☐☑✓✔□]|[-*+]\s*(?:[•●▪◦‣☐☑□]|\[\](?!\()))", re.MULTILINE)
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


def parse_sections(text: str) -> tuple[list[tuple[int, str]], dict[str, list]]:
    """Every heading as (level, text), and the tokens found under each ## heading."""
    tokens = MD.parse(text)
    headings, sections, current = [], {}, None
    for i, tok in enumerate(tokens):
        if tok.type == "heading_open":
            title = tokens[i + 1].content.strip().strip("*").strip()
            headings.append((int(tok.tag[1]), title))
            if tok.tag == "h2":
                current = sections.setdefault(title, [])
        elif current is not None:
            current.append(tok)
    return headings, sections


def lists(tokens: list, kind: str) -> list[list[str]]:
    """The top-level lists of one kind ("bullet" or "ordered"), each as its items' first lines."""
    found, depth, items = [], 0, []
    for i, tok in enumerate(tokens):
        if tok.type in ("bullet_list_open", "ordered_list_open"):
            depth += 1
            if depth == 1:
                items, wanted = [], tok.type.startswith(kind)
        elif tok.type in ("bullet_list_close", "ordered_list_close"):
            depth -= 1
            if depth == 0 and wanted:
                found.append(items)
        elif tok.type == "list_item_open" and depth == 1:
            following = next((t for t in tokens[i + 1:] if t.type in ("inline", "list_item_close")), None)
            items.append(following.content if following is not None and following.type == "inline" else "")
    return found


def tables(tokens: list) -> list[list[list[str]]]:
    out, row = [], []
    for i, tok in enumerate(tokens):
        if tok.type == "table_open":
            out.append([])
        elif tok.type == "tr_open":
            row = []
        elif tok.type in ("th_open", "td_open"):
            row.append(tokens[i + 1].content.strip().strip("*").strip())
        elif tok.type == "tr_close":
            out[-1].append(row)
    return out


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
    for setting in SETTINGS:
        mine = [r for r in rows if r["setting"] == setting and not r["error"]]
        errors = sum(bool(r["error"]) for r in rows if r["setting"] == setting)
        misses = Counter(name for r in mine for name, ok in r["checks"].items() if not ok)
        n = max(1, len(mine))
        detail = ", ".join(f"{k} {v}" for k, v in misses.most_common()) or "none"
        lines.append(f"| {setting} | {sum(all(r['checks'].values()) for r in mine)}/{len(mine)} "
                     f"| {sum(r['total_s'] for r in mine) / n:.1f} | {sum(r['tokens'] for r in mine) / n:,.0f} "
                     f"| {detail}{f'; {errors} errors' if errors else ''} |")
    return "\n".join(lines + ["", f"Cost of the answers received: ${cost:.3f}."]) + "\n"


async def run(cfg: Config, cases: list[dict], folder: Path, transport: httpx.AsyncBaseTransport | None = None,
              build=build_prompt, check=grade) -> str:
    folder.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    cost = 0.0
    async with httpx.AsyncClient(timeout=cfg.run.timeout_s, transport=transport) as client:
        for n, case in enumerate(cases, 1):
            print(f"{n}/{len(cases)} {case['id']} ...", flush=True)
            messages = [{"role": "user", "content": build(case)}]
            done = await asyncio.gather(*(stream_chat(
                client, cfg.provider_for(s), s, messages, max_tokens=cfg.run.max_tokens,
                temperature=cfg.run.temperature, timeout_s=cfg.run.timeout_s) for s in variants(cfg)))
            for c in done:
                checks = {} if c.error else check(case, c.answer)
                missed = [k for k, ok in checks.items() if not ok]
                print(f"    {c.label:8} {c.total_s:6.1f}s  " + (c.error or ("missed: " + ", ".join(missed) if missed else "passed")))
                rows.append({"case": case["id"], "setting": c.label, "total_s": c.total_s, "tokens": c.completion_tokens,
                             "error": c.error, "checks": checks})
                cost += c.cost_usd
                (folder / f"{case['id']}_{c.label}.json").write_text(json.dumps(asdict(c), indent=2), encoding="utf-8")
            text = report(rows, cost)
            (folder / "rows.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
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
