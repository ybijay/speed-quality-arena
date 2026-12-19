"""A fake Fireworks that streams canned answers with per-model speeds, for trying the web page offline.

    uv run python tests/slow_fake.py            # then open http://localhost:8001
    uv run python tests/slow_fake.py --public   # the public demo mode; admin link: http://localhost:8001/?admin=demo

The page then races simulated models; nothing it shows is a real measurement.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).parent))
from test_arena import BAD_SUMMARY, GOOD_SUMMARY  # noqa: E402

# model id suffix -> (seconds to first token, tokens per second, answer)
SPEEDS = {
    "glm-5p3-flash": (0.4, 180, GOOD_SUMMARY),
    "deepseek-v4p1-flash-1214": (0.7, 120, GOOD_SUMMARY.replace("PgBouncer", "a connection proxy")),
    "kimi-k3p1-pro": (1.5, 45, GOOD_SUMMARY),
    "minimax-m3": (0.9, 90, GOOD_SUMMARY),
    "nemotron-lightning-3p5-30b-a3b": (0.2, 300, BAD_SUMMARY),
    "auto": (0.6, 140, GOOD_SUMMARY),
    "qwen3.6:35b-a3b-coding-mtp-q4_K_M": (1.0, 60, GOOD_SUMMARY),
    "qwen4-35b-a3b-q4_k_m": (0.8, 83, GOOD_SUMMARY),
}


LOADED: list[bool] = []
FLAKY: list[str] = []


async def handler(request: httpx.Request) -> httpx.Response:
    if request.url.path.endswith("/health"):  # Strata: loaded from the start in the demo
        return httpx.Response(200, json={"status": "ok", "loaded": True})
    if request.url.path.endswith("/api/generate"):  # Ollama loading the local model, slow only the first time
        await asyncio.sleep(0 if LOADED else 3)
        LOADED.append(True)
        return httpx.Response(200, json={"done": True})
    body = json.loads(request.content)
    model = body["model"].rsplit("/", 1)[-1]
    FLAKY.append(model)
    if model == "minimax-m3" and FLAKY.count(model) % 4 == 1:  # every 4th MiniMax call fails, to show the retry
        return httpx.Response(503, json={"error": "simulated overload"})
    if model not in SPEEDS:  # the judge
        good = "PgBouncer" in body["messages"][0]["content"]
        text = json.dumps({"score": 8.5 if good else 3, "reason": "simulated judge"})
        ttft, tps, served = 0.3, 400, model
    else:
        ttft, tps, text = SPEEDS[model]
        served = "accounts/fireworks/models/glm-5p3-flash" if model == "auto" else body["model"]

    async def stream():
        await asyncio.sleep(ttft)
        words = text.split(" ")
        for i, w in enumerate(words):
            chunk = {"model": served, "choices": [{"index": 0, "delta": {"content": (" " if i else "") + w}}]}
            yield f"data: {json.dumps(chunk)}\n\n".encode()
            await asyncio.sleep(random.uniform(0.6, 1.4) * 1.3 / tps)
        n = int(len(words) * 1.3)
        final = {"model": served, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                 "usage": {"prompt_tokens": 700, "completion_tokens": n, "total_tokens": 700 + n}}
        yield f"data: {json.dumps(final)}\n\ndata: [DONE]\n\n".encode()

    return httpx.Response(200, content=stream(), headers={"content-type": "text/event-stream"})


if __name__ == "__main__":
    import uvicorn

    os.environ.setdefault("FIREWORKS_API_KEY", "fake")
    os.environ.setdefault("NEXUS_API_KEY", "fake")
    from arena.server import PublicMode, create_app

    public = PublicMode(admin_token="demo") if "--public" in sys.argv else None
    uvicorn.run(create_app(transport=httpx.MockTransport(handler), public=public),
                host="127.0.0.1", port=8001, log_level="warning")
