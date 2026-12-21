"""arena.toml (models, providers, judge) plus secrets from the environment or a gitignored .env."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]


class ConfigError(Exception):
    """A setting is missing or wrong; the message says which and how to fix it."""


@dataclass
class Provider:
    name: str
    base_url: str
    api_key: str | None = None
    api_key_env: str | None = None
    stream_usage_option: bool = False  # send stream_options.include_usage (Ollama needs it, Fireworks doesn't)
    # How to get a local model ready before a race, so loading isn't counted as time to first token:
    # "ollama" preloads it with an empty generate request; "health" waits for GET /health to say loaded
    # (Strata). None for hosted providers, whose models are always loaded.
    warmup: str | None = None


@dataclass
class ModelSpec:
    label: str
    provider: str
    model: str
    price_in: float = 0.0  # USD per 1M input tokens
    price_out: float = 0.0  # USD per 1M output tokens
    enabled: bool = True
    # Models with the same group share hardware (one GPU), so only one of them can be in a race.
    group: str | None = None
    max_tokens: int | None = None  # overrides [run] max_tokens for this model
    # Tokens the model can take in; tests with longer prompts are skipped for it (and left out of
    # everyone's suite averages). Unset = big enough for anything (hosted models).
    context_window: int | None = None
    # Longest wait for the first token before the try counts as stuck; None uses [run]'s. Local models
    # reading a long prompt (48K tokens) can take a minute before they say anything.
    first_token_timeout_s: float | None = None
    # Extra fields for this model's request body, e.g. { chat_template_kwargs = { enable_thinking = false } }
    extra_body: dict = field(default_factory=dict)
    # Fireworks' reasoning_effort for models that think: "low", "medium", "high", ... or a token cap.
    # Unset sends nothing, so the model uses its own default.
    reasoning_effort: str | int | None = None
    # For routers like Nexus Auto, whose response names the model that actually served the turn:
    # {served model id: [price_in, price_out]}. Unlisted served models cost price_in/price_out.
    served_prices: dict[str, list[float]] = field(default_factory=dict)


@dataclass
class RunSettings:
    max_tokens: int = 32768
    temperature: float = 0.0
    timeout_s: float = 600.0
    judge_timeout_s: float = 150.0
    first_token_timeout_s: float = 60.0  # a racer silent this long is stuck: give up that try and retry once  # longest the judge may take on one answer before it counts as failed
    warmup: bool = True  # preload local models before the race starts


@dataclass
class Config:
    providers: dict[str, Provider]
    models: list[ModelSpec]
    judge: ModelSpec | None
    run: RunSettings = field(default_factory=RunSettings)

    def provider_for(self, spec: ModelSpec) -> Provider:
        try:
            return self.providers[spec.provider]
        except KeyError:
            raise ConfigError(f"model '{spec.label}' uses provider '{spec.provider}', which arena.toml doesn't define")

    def find(self, key: str) -> ModelSpec | None:
        key = key.lower()
        for spec in self.models:
            if key in (spec.label.lower(), spec.model.lower()) or spec.model.lower().endswith("/" + key):
                return spec
        return None


def group_conflict(specs: list[ModelSpec]) -> str | None:
    """Why these models can't race together, or None if they can: at most one per group."""
    by_group: dict[str, list[str]] = {}
    for spec in specs:
        if spec.group:
            by_group.setdefault(spec.group, []).append(spec.label)
    for labels in by_group.values():
        if len(labels) > 1:
            return " and ".join(labels) + " run on the same GPU, so they can't race together: pick one"
    return None


def _warmup_kind(value) -> str | None:
    if value is True:
        return "ollama"
    if value in (False, None, "", "none"):
        return None
    if value not in ("ollama", "health"):
        raise ConfigError(f"warmup must be \"ollama\", \"health\" or false, not {value!r}")
    return value


def _provider(name: str, raw: dict) -> Provider:
    base_url = os.environ.get(raw.get("base_url_env", ""), "") or raw.get("base_url", "")
    if not base_url:
        raise ConfigError(f"provider '{name}' needs base_url (or base_url_env) in arena.toml")
    key_env = raw.get("api_key_env")
    return Provider(
        name=name,
        base_url=base_url.rstrip("/"),
        api_key=os.environ.get(key_env) or None if key_env else None,
        api_key_env=key_env,
        stream_usage_option=raw.get("stream_usage_option", name == "ollama"),
        warmup=_warmup_kind(raw.get("warmup", "ollama" if name == "ollama" else None)),
    )


def load_config(path: Path | None = None) -> Config:
    load_dotenv(ROOT / ".env")
    load_dotenv()  # a .env in the current folder too
    path = path or Path(os.environ.get("ARENA_CONFIG", ROOT / "arena.toml"))
    try:
        data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ConfigError(f"no config at {path}")
    providers = {name: _provider(name, raw) for name, raw in data.get("providers", {}).items()}
    models = [ModelSpec(**raw) for raw in data.get("models", [])]
    judge = ModelSpec(**{"label": "judge", **data["judge"]}) if data.get("judge") else None
    run = RunSettings(**data.get("run", {}))
    return Config(providers, models, judge, run)
