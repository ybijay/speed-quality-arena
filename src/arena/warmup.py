"""Load local Ollama models before a race, so loading time isn't counted as time to first token.

Hosted models (Fireworks) are already loaded on the provider's servers; a local model that has been
idle has to be read from disk into GPU memory first, which can take tens of seconds. That is a real
cost, but it's a one-off, so the arena measures it separately and shows it next to the race.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import httpx

from arena.config import ModelSpec, Provider

KEEP_ALIVE = "30m"


@dataclass
class Warmup:
    load_s: float | None = None  # how long the load request took; ~0 when the model was already loaded
    error: str | None = None


def needs_warmup(provider: Provider) -> bool:
    return provider.warmup


def native_root(base_url: str) -> str:
    """Ollama's OpenAI-compatible API is under /v1; its native API (which can preload) is at the root."""
    return base_url[: -len("/v1")] if base_url.endswith("/v1") else base_url


async def warm_up(client: httpx.AsyncClient, provider: Provider, spec: ModelSpec, timeout_s: float) -> Warmup:
    """Ollama loads a model when it gets a generate request with no prompt, and keeps it for keep_alive."""
    started = time.perf_counter()
    try:
        response = await client.post(
            f"{native_root(provider.base_url)}/api/generate",
            json={"model": spec.model, "keep_alive": KEEP_ALIVE},
            timeout=timeout_s,
        )
        if response.status_code >= 400:
            return Warmup(error=f"HTTP {response.status_code}: {response.text[:200]}")
    except httpx.HTTPError as exc:
        return Warmup(error=f"{type(exc).__name__}: {exc}")
    return Warmup(load_s=round(time.perf_counter() - started, 2))
