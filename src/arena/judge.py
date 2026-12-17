"""LLM-as-judge with an open-weight model: one 0-10 score per answer, against the task's stated goal."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass

import httpx

from arena.client import stream_chat
from arena.config import Config
from arena.tasks import Task

JUDGE_PROMPT = """You are grading one answer to a task. Be strict and consistent.

TASK GIVEN TO THE MODEL:
<<<
{prompt}
>>>

WHAT A GOOD ANSWER DOES:
{goal}

THE ANSWER TO GRADE:
<<<
{answer}
>>>

Score it from 0 to 10: 10 = fully correct, follows every instruction, nothing to fix; 7 = correct with minor
issues; 4 = partly correct or ignores instructions; 0 = wrong, empty or off-task. Judge correctness and
instruction-following, not length or style.

Reply with only a JSON object: {{"score": <0-10>, "reason": "<one sentence>"}}"""

MAX_PROMPT_CHARS = 12000
MAX_ANSWER_CHARS = 16000


@dataclass
class Verdict:
    score: float | None  # 0-10, None when the judge failed
    reason: str
    cost_usd: float = 0.0


def parse_verdict(text: str) -> tuple[float | None, str]:
    """The last JSON object in the reply that has a numeric score. Parsed properly, so a reason that
    mentions braces (code like `{x}` or a dict) doesn't break it, and code shown earlier is skipped."""
    decoder = json.JSONDecoder()
    found: tuple[float, str] | None = None
    for start in [i for i, ch in enumerate(text) if ch == "{"]:
        try:
            data, _ = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict) and isinstance(data.get("score"), (int, float)) and not isinstance(data["score"], bool):
            found = max(0.0, min(10.0, float(data["score"]))), str(data.get("reason", ""))
    if found:
        return found
    return None, f"judge reply had no score: {text[:120]!r}"


async def judge(client: httpx.AsyncClient, cfg: Config, task: Task, answer: str) -> Verdict:
    if cfg.judge is None:
        return Verdict(None, "no judge configured")
    if not answer.strip():
        return Verdict(0.0, "empty answer")
    prompt = JUDGE_PROMPT.format(
        prompt=task.prompt[:MAX_PROMPT_CHARS], goal=task.test.goal, answer=answer[:MAX_ANSWER_CHARS]
    )
    # The judge gets one deadline for the whole verdict. httpx's timeout only fires when the stream goes
    # quiet, so a judge that keeps thinking (say, about a long answer) could otherwise run for many
    # minutes and leave the card at "grading" with no end in sight.
    deadline = cfg.run.judge_timeout_s
    loop = asyncio.get_running_loop()
    ends = loop.time() + deadline
    cost, problem = 0.0, ""
    # A quick failure (a network error, or a reply without the JSON) is worth one more try; running out
    # of time or tokens isn't, since at temperature 0 it would only happen again.
    for attempt in range(2):
        left = ends - loop.time()
        if attempt and left < 5:  # too little time left for a retry to finish
            break
        try:
            result = await asyncio.wait_for(stream_chat(
                client,
                cfg.provider_for(cfg.judge),
                cfg.judge,
                [{"role": "user", "content": prompt}],
                max_tokens=16384,
                temperature=0.0,
                timeout_s=min(cfg.run.timeout_s, left),
            ), timeout=left)
        except asyncio.TimeoutError:
            return Verdict(None, f"judge took longer than {deadline:g}s", cost)
        cost += result.cost_usd
        if result.error:
            problem = f"judge error: {result.error}"
            continue
        score, reason = parse_verdict(result.answer)
        if score is not None:
            return Verdict(score, reason, cost)
        problem = reason
        if result.truncated:
            return Verdict(None, problem + " (judge ran out of tokens)", cost)
    return Verdict(None, problem or f"judge took longer than {deadline:g}s", cost)
