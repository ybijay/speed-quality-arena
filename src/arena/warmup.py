"""Get local models ready before a race (Ollama: preload; Strata: wait for /health), so loading time
isn't counted as time to first token.

Hosted models (Fireworks) are already loaded on the provider's servers; a local model that has been
idle has to be read from disk into GPU memory first, which can take tens of seconds. That is a real
cost, but it's a one-off, so the arena measures it separately and shows it next to the race.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass

import httpx

from arena.config import ModelSpec, Provider

KEEP_ALIVE = "30m"
HEALTH_POLL_S = 2.0  # how often to ask Strata's /health while it loads


@dataclass
class Warmup:
    load_s: float | None = None  # how long the load request took; ~0 when the model was already loaded
    error: str | None = None


def needs_warmup(provider: Provider) -> bool:
    return provider.warmup is not None


def native_root(base_url: str) -> str:
    """The server's root: OpenAI-compatible APIs live under /v1, native endpoints (Ollama's preload,
    Strata's /health) at the root."""
    return base_url[: -len("/v1")] if base_url.endswith("/v1") else base_url


async def warm_up(client: httpx.AsyncClient, provider: Provider, spec: ModelSpec, timeout_s: float) -> Warmup:
    if provider.warmup == "health":
        return await _wait_for_health(client, provider, timeout_s)
    return await _ollama_preload(client, provider, spec, timeout_s)


async def _ollama_preload(client: httpx.AsyncClient, provider: Provider, spec: ModelSpec, timeout_s: float) -> Warmup:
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


async def _wait_for_health(client: httpx.AsyncClient, provider: Provider, timeout_s: float) -> Warmup:
    """Strata loads its model at start-up and reports {"loaded": true} on /health once it can serve.
    Wait for that; fail at once if nothing answers, since then the server or the tunnel isn't up."""
    url = f"{native_root(provider.base_url)}/health"
    started = time.perf_counter()
    while True:
        try:
            response = await client.get(url, timeout=10.0)
            data = response.json() if response.status_code < 400 else {}
        except httpx.HTTPError as exc:
            return Warmup(error=f"nothing answered at {url} ({type(exc).__name__}). Is the server running, "
                                "and for a remote one, is the SSH tunnel open?")
        except ValueError:
            data = {}
        if isinstance(data, dict) and data.get("loaded") is True:
            return Warmup(load_s=round(time.perf_counter() - started, 2))
        if time.perf_counter() - started > timeout_s:
            return Warmup(error=f"{url} still not loaded after {timeout_s:.0f}s")
        await asyncio.sleep(HEALTH_POLL_S)
