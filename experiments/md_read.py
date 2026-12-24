"""Read a model's Markdown the way a page would show it. Needs only markdown-it-py."""

from __future__ import annotations

import re

from markdown_it import MarkdownIt

MD = MarkdownIt("commonmark").enable("table")
FAKE_MARKS = re.compile(r"^\s*(?:[•●▪◦‣·☐☑✓✔□]|[-*+]\s*(?:[•●▪◦‣☐☑□]|\[\](?!\()))", re.MULTILINE)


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
