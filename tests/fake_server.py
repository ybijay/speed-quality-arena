"""A fake OpenAI-compatible server for tests: streams a canned answer per model, as SSE."""

from __future__ import annotations

import json

import httpx


def sse(chunks: list[dict]) -> bytes:
    return "".join(f"data: {json.dumps(c)}\n\n" for c in chunks).encode() + b"data: [DONE]\n\n"


def make_transport(answers: dict[str, str], *, reasoning: str = "", usage: bool = True, judge_reply: str = "") -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        model = body["model"]
        if model not in answers:
            if judge_reply:
                text = judge_reply
            else:
                return httpx.Response(404, json={"error": f"model {model} not found"})
        else:
            text = answers[model]
        chunks: list[dict] = []
        if reasoning and model in answers:
            chunks.append({"choices": [{"index": 0, "delta": {"reasoning_content": reasoning}}]})
        words = text.split(" ")
        for i, word in enumerate(words):
            piece = word if i == 0 else " " + word
            chunks.append({"choices": [{"index": 0, "delta": {"content": piece}}]})
        final: dict = {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
        if usage:
            final["usage"] = {"prompt_tokens": 1000, "completion_tokens": 200, "total_tokens": 1200}
        chunks.append(final)
        return httpx.Response(200, content=sse(chunks), headers={"content-type": "text/event-stream"})

    return httpx.MockTransport(handler)
