"""One streamed chat completion against any OpenAI-compatible server (Fireworks, Ollama's /v1), timed.

Timing is measured on the client clock, the way a user feels it:
- ttft_s: request sent -> first token of any kind (reasoning or answer)
- first_answer_s: request sent -> first token of the visible answer
- tokens_per_sec: completion tokens / time from first token to the end
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, replace

import httpx

from arena.config import ModelSpec, Provider

THINK_BLOCK = re.compile(r"<think>.*?(</think>|\Z)", re.DOTALL)

# on_event(kind, text): kind is "reasoning" or "answer" for streamed text.
OnEvent = Callable[[str, str], Awaitable[None] | None]


@dataclass
class Completion:
    label: str
    model: str
    provider: str
    served_model: str | None = None  # the model the server says answered; differs from model for routers (auto)
    answer: str = ""
    reasoning: str = ""
    ttft_s: float | None = None
    first_answer_s: float | None = None
    total_s: float = 0.0
    tokens_per_sec: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    tokens_estimated: bool = False  # True when the server didn't report usage and we estimated from text
    cost_usd: float = 0.0
    finish_reason: str | None = None
    load_s: float | None = None  # local models: time to load before the race, not counted in ttft/total
    skipped: bool = False  # not run: the prompt doesn't fit the model's context window
    truncated: bool = False  # the server stopped at max_tokens ("length"), often mid-reasoning
    error: str | None = None
    retried: str = ""  # the first try failed with this, and this is the second try

    def to_dict(self) -> dict:
        return asdict(self)


def split_think(text: str) -> tuple[str, str]:
    """Some models put their reasoning in <think>...</think> inside the answer; separate it.

    Chat templates often open the <think> tag in the prompt, so the reply carries only the closing
    tag: then everything before the last </think> is reasoning."""
    thoughts = "".join(m.group(0) for m in THINK_BLOCK.finditer(text))
    answer = THINK_BLOCK.sub("", text)
    if "</think>" in answer:
        before, _, answer = answer.rpartition("</think>")
        thoughts = before + "</think>" + thoughts
    return answer.strip(), thoughts


async def _emit(on_event: OnEvent | None, kind: str, text: str) -> None:
    if on_event is None or not text:
        return
    result = on_event(kind, text)
    if result is not None:
        await result


async def stream_chat(
    client: httpx.AsyncClient,
    provider: Provider,
    spec: ModelSpec,
    messages: list[dict],
    *,
    max_tokens: int,
    temperature: float,
    timeout_s: float,
    on_event: OnEvent | None = None,
) -> Completion:
    out = Completion(label=spec.label, model=spec.model, provider=provider.name)
    if provider.api_key_env and not provider.api_key:
        out.error = f"{provider.api_key_env} is not set (put it in .env)"
        return out

    body: dict = {
        "model": spec.model,
        "messages": messages,
        "stream": True,
        "max_tokens": spec.max_tokens or max_tokens,
        "temperature": temperature,
    }
    if spec.reasoning_effort is not None:
        body["reasoning_effort"] = spec.reasoning_effort
    body.update(spec.extra_body)
    if provider.stream_usage_option:
        body["stream_options"] = {"include_usage": True}
    headers = {"Accept": "text/event-stream"}
    if provider.api_key:
        headers["Authorization"] = f"Bearer {provider.api_key}"

    answer: list[str] = []
    reasoning: list[str] = []
    usage: dict | None = None
    start = time.perf_counter()
    first: float | None = None
    first_answer: float | None = None
    try:
        async with client.stream(
            "POST", f"{provider.base_url}/chat/completions", json=body, headers=headers, timeout=timeout_s
        ) as response:
            if response.status_code >= 400:
                detail = (await response.aread()).decode("utf-8", "replace")[:300]
                if response.status_code in (400, 422) and "stream_options" in body:
                    # Not every OpenAI-compatible server accepts stream_options; ask once more without it
                    # (token counts are then estimated from the text).
                    return await stream_chat(client, replace(provider, stream_usage_option=False), spec, messages,
                                             max_tokens=max_tokens, temperature=temperature,
                                             timeout_s=timeout_s, on_event=on_event)
                out.error = f"HTTP {response.status_code}: {detail}"
                return out
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if chunk.get("model") and out.served_model is None:
                    out.served_model = chunk["model"]
                if chunk.get("usage"):
                    usage = chunk["usage"]
                for choice in chunk.get("choices") or []:
                    delta = choice.get("delta") or {}
                    think = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    text = delta.get("content") or ""
                    now = time.perf_counter()
                    if (think or text) and first is None:
                        first = now
                    if think:
                        reasoning.append(think)
                        await _emit(on_event, "reasoning", think)
                    if text:
                        if first_answer is None:
                            first_answer = now
                        answer.append(text)
                        await _emit(on_event, "answer", text)
                    if choice.get("finish_reason"):
                        out.finish_reason = choice["finish_reason"]
    except httpx.TimeoutException:
        out.error = f"timed out after {timeout_s:g}s"
    except httpx.HTTPError as exc:
        out.error = f"{type(exc).__name__}: {exc}"

    end = time.perf_counter()
    out.total_s = round(end - start, 3)
    out.ttft_s = round(first - start, 3) if first is not None else None
    out.first_answer_s = round(first_answer - start, 3) if first_answer is not None else None
    out.truncated = out.finish_reason == "length"
    out.answer, inline_thoughts = split_think("".join(answer))
    out.reasoning = "".join(reasoning) + inline_thoughts

    if usage:
        out.prompt_tokens = int(usage.get("prompt_tokens") or 0)
        out.completion_tokens = int(usage.get("completion_tokens") or 0)
    else:
        out.tokens_estimated = True
        out.prompt_tokens = sum(len(str(m.get("content", ""))) for m in messages) // 4
        out.completion_tokens = (len("".join(answer)) + len(out.reasoning)) // 4
    if first is not None and out.completion_tokens:
        out.tokens_per_sec = round(out.completion_tokens / max(0.05, end - first), 1)
    price_in, price_out = spec.price_in, spec.price_out
    if out.served_model and spec.served_prices:
        served = out.served_model.rsplit("/", 1)[-1]
        # Longest listed id that the served id starts with, so "deepseek-v4p1-flash-1214-ultrafast"
        # is priced as "deepseek-v4p1-flash".
        matches = [k for k in spec.served_prices if served == k or served.startswith(k + "-")]
        if matches:
            price_in, price_out = spec.served_prices[max(matches, key=len)]
    out.cost_usd = round((out.prompt_tokens * price_in + out.completion_tokens * price_out) / 1e6, 6)
    return out
