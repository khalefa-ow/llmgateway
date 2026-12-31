"""Price catalogs: OpenRouter endpoints and direct-provider prices (via LiteLLM's price map).

No direct provider (OpenAI, Anthropic, DeepSeek, ...) publishes a pricing API, so direct prices
come from LiteLLM's community-maintained ``model_prices_and_context_window.json``. OpenRouter
prices come from its public, unauthenticated models API. Both are disk-cached with a TTL.
"""

from __future__ import annotations

import json
import os
import time
import urllib.request
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import quote

from llmswitchboard.names import ModelName, parse_model_name

OPENROUTER_API = "https://openrouter.ai/api/v1"
LITELLM_PRICES_URL = (
    "https://raw.githubusercontent.com/BerriAI/litellm/main/model_prices_and_context_window.json"
)


@dataclass(frozen=True)
class ProviderSpec:
    name: str
    api_key_env: str
    api_base: str | None = None


PROVIDERS: dict[str, ProviderSpec] = {
    spec.name: spec
    for spec in [
        ProviderSpec("openrouter", "OPENROUTER_API_KEY"),
        ProviderSpec("openai", "OPENAI_API_KEY"),
        ProviderSpec("anthropic", "ANTHROPIC_API_KEY"),
        ProviderSpec("deepseek", "DEEPSEEK_API_KEY", "https://api.deepseek.com"),
        ProviderSpec("gemini", "GEMINI_API_KEY"),
        ProviderSpec("mistral", "MISTRAL_API_KEY"),
        ProviderSpec("groq", "GROQ_API_KEY"),
        ProviderSpec("xai", "XAI_API_KEY"),
        ProviderSpec("together_ai", "TOGETHERAI_API_KEY"),
        ProviderSpec("fireworks_ai", "FIREWORKS_AI_API_KEY"),
    ]
}


def provider_spec(name: str) -> ProviderSpec:
    return PROVIDERS.get(name) or ProviderSpec(name, f"{name.upper()}_API_KEY")


@dataclass(frozen=True)
class Offer:
    """One concrete way to call a model, with its per-token price."""

    route: str  # "openrouter" or "direct"
    provider: str  # direct provider name, or OpenRouter endpoint tag (e.g. "deepinfra/fp8")
    model_id: str  # provider-native model id
    litellm_model: str  # id to pass to litellm.completion
    key: str  # canonical model key
    input_cost_per_token: float
    output_cost_per_token: float
    api_key_env: str
    api_base: str | None = None
    extra_body: dict[str, Any] = field(default_factory=dict, compare=False, hash=False)
    quantization: str | None = None
    variant: str | None = None
    snapshot: str | None = None
    context_length: int | None = None
    cache_read_cost_per_token: float | None = None  # price of a prompt-cache hit, when the catalog lists one
    # API list prices of a route that is itself free (a subscription), to show what the call would have cost.
    list_input_cost_per_token: float | None = None
    list_output_cost_per_token: float | None = None
    list_cache_read_cost_per_token: float | None = None
    source: str = ""

    def estimate_cost(self, input_tokens: int, output_tokens: int, cached_tokens: int = 0) -> float:
        cached = min(max(cached_tokens, 0), input_tokens)
        prompt = ((input_tokens - cached) * self.input_cost_per_token
                  + cached * (self.cache_read_cost_per_token
                              if self.cache_read_cost_per_token is not None
                              else self.input_cost_per_token))
        return prompt + output_tokens * self.output_cost_per_token

    @property
    def label(self) -> str:
        return f"{self.route}:{self.provider}:{self.model_id}"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class PriceSource(Protocol):
    def find(self, query: ModelName) -> list[Offer]: ...


# --------------------------------------------------------------------------- fetching


def _default_cache_dir() -> Path:
    if env := os.environ.get("LLMSWITCHBOARD_CACHE_DIR"):
        return Path(env).expanduser()
    base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / "llmswitchboard"


def _urllib_get(url: str, timeout: float = 30.0) -> Any:
    request = urllib.request.Request(url, headers={"User-Agent": "llmswitchboard"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


class JsonFetcher:
    """GET JSON with a TTL disk cache; falls back to a stale cache entry when offline."""

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        ttl_seconds: float = 24 * 3600,
        get: Callable[[str], Any] = _urllib_get,
        use_disk_cache: bool = True,
    ) -> None:
        self.cache_dir = Path(cache_dir).expanduser() if cache_dir else _default_cache_dir() / "catalog"
        self.ttl_seconds = ttl_seconds
        self.get = get
        self.use_disk_cache = use_disk_cache
        self._memory: dict[str, Any] = {}

    def _path(self, url: str) -> Path:
        import hashlib

        return self.cache_dir / (hashlib.sha256(url.encode()).hexdigest()[:32] + ".json")

    def get_json(self, url: str) -> Any:
        if url in self._memory:
            return self._memory[url]
        path = self._path(url)
        fresh = (
            self.use_disk_cache
            and path.exists()
            and time.time() - path.stat().st_mtime < self.ttl_seconds
        )
        if fresh:
            data = json.loads(path.read_text(encoding="utf-8"))
        else:
            try:
                data = self.get(url)
            except Exception:
                if self.use_disk_cache and path.exists():
                    data = json.loads(path.read_text(encoding="utf-8"))  # stale but usable
                else:
                    raise
            else:
                if self.use_disk_cache:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    tmp = path.with_suffix(".tmp")
                    tmp.write_text(json.dumps(data), encoding="utf-8")
                    tmp.replace(path)
        self._memory[url] = data
        return data


def _price(value: Any) -> float | None:
    try:
        price = float(value)
    except (TypeError, ValueError):
        return None
    return price if price >= 0 else None  # OpenRouter uses -1 for variable pricing


# --------------------------------------------------------------------------- sources


class OpenRouterSource:
    """Offers from OpenRouter; with ``expand_endpoints`` one offer per hosting endpoint."""

    def __init__(
        self, fetcher: JsonFetcher, expand_endpoints: bool = True, max_regex_models: int = 40
    ) -> None:
        self.fetcher = fetcher
        self.expand_endpoints = expand_endpoints
        self.max_regex_models = max_regex_models

    def _models(self) -> list[dict[str, Any]]:
        return self.fetcher.get_json(f"{OPENROUTER_API}/models").get("data", [])

    def find(self, query: ModelName) -> list[Offer]:
        offers: list[Offer] = []
        spec = provider_spec("openrouter")
        matched = 0
        # cheapest listing price first, so a regex cap keeps the interesting models
        models = sorted(self._models(), key=lambda m: _price(m.get("pricing", {}).get("prompt")) or 0.0)
        for model in models:
            parsed = parse_model_name(model["id"])
            if not query.matches(model["id"], parsed.key):
                continue
            if query.pattern is not None:
                matched += 1
                if matched > self.max_regex_models:
                    break  # bound endpoint fetches (one HTTP call per model)
            snapshot = parse_model_name(model.get("canonical_slug") or model["id"]).snapshot
            base = {
                "route": "openrouter",
                "model_id": model["id"],
                "litellm_model": f"openrouter/{model['id']}",
                "key": parsed.key,
                "api_key_env": spec.api_key_env,
                "variant": parsed.variant,
                "snapshot": snapshot,
                "context_length": model.get("context_length"),
            }
            if not self.expand_endpoints:
                pricing = model.get("pricing", {})
                prompt, completion = _price(pricing.get("prompt")), _price(pricing.get("completion"))
                if prompt is not None and completion is not None:
                    offers.append(
                        Offer(
                            provider="openrouter",
                            input_cost_per_token=prompt,
                            output_cost_per_token=completion,
                            cache_read_cost_per_token=_price(pricing.get("input_cache_read")),
                            extra_body=_openrouter_body(None),
                            source="openrouter:models",
                            **base,
                        )
                    )
                continue
            url = f"{OPENROUTER_API}/models/{quote(model['id'], safe='/:')}/endpoints"
            endpoints = self.fetcher.get_json(url).get("data", {}).get("endpoints", [])
            for endpoint in endpoints:
                if endpoint.get("status") not in (0, None):
                    continue  # endpoint currently degraded/down
                pricing = endpoint.get("pricing", {})
                prompt, completion = _price(pricing.get("prompt")), _price(pricing.get("completion"))
                if prompt is None or completion is None:
                    continue
                tag = endpoint.get("tag") or endpoint.get("provider_name", "unknown")
                quant = endpoint.get("quantization")
                offers.append(
                    Offer(
                        provider=tag,
                        input_cost_per_token=prompt,
                        output_cost_per_token=completion,
                        cache_read_cost_per_token=_price(pricing.get("input_cache_read")),
                        quantization=None if quant in (None, "unknown") else quant,
                        extra_body=_openrouter_body(tag),
                        source="openrouter:endpoints",
                        **{**base, "context_length": endpoint.get("context_length") or base["context_length"]},
                    )
                )
        return offers


def _openrouter_body(endpoint_tag: str | None) -> dict[str, Any]:
    """Pin the exact endpoint so the quoted price is the price charged; deny data collection."""

    provider: dict[str, Any] = {"data_collection": "deny"}
    if endpoint_tag:
        provider.update(order=[endpoint_tag], allow_fallbacks=False)
    else:
        provider["sort"] = "price"
    return {"provider": provider, "usage": {"include": True}}


class LiteLLMPriceSource:
    """Direct-provider offers from LiteLLM's price map (remote JSON, else bundled litellm)."""

    def __init__(self, fetcher: JsonFetcher, url: str = LITELLM_PRICES_URL) -> None:
        self.fetcher = fetcher
        self.url = url
        self._index: dict[str, list[Offer]] | None = None

    def _load(self) -> dict[str, Any]:
        try:
            return self.fetcher.get_json(self.url)
        except Exception:  # noqa: BLE001 - offline: fall back to litellm's bundled price map
            import litellm  # optional; ImportError propagates if neither source is available

            return dict(litellm.model_cost)

    def _build(self) -> dict[str, list[Offer]]:
        index: dict[str, list[Offer]] = {}
        seen: set[tuple[str, str]] = set()
        for name, entry in self._load().items():
            # LiteLLM bridges Responses models through completion(); Codex models are catalogued
            # as "responses", while embeddings and other non-text-generation modes stay excluded.
            if not isinstance(entry, dict) or entry.get("mode", "chat") not in {"chat", "responses"}:
                continue
            provider = entry.get("litellm_provider")
            prompt = _price(entry.get("input_cost_per_token"))
            completion = _price(entry.get("output_cost_per_token"))
            if not provider or provider == "openrouter" or prompt is None or completion is None:
                continue  # OpenRouter has its own live source
            model_id = name[len(provider) + 1 :] if name.startswith(f"{provider}/") else name
            if (provider, model_id) in seen:
                continue
            seen.add((provider, model_id))
            parsed = parse_model_name(model_id)
            spec = provider_spec(provider)
            offer = Offer(
                route="direct",
                provider=provider,
                model_id=model_id,
                litellm_model=f"{provider}/{model_id}",
                key=parsed.key,
                input_cost_per_token=prompt,
                output_cost_per_token=completion,
                cache_read_cost_per_token=_price(entry.get("cache_read_input_token_cost")),
                api_key_env=spec.api_key_env,
                api_base=spec.api_base,
                variant=parsed.variant,
                snapshot=parsed.snapshot,
                context_length=entry.get("max_input_tokens"),
                source="litellm:prices",
            )
            index.setdefault(parsed.key, []).append(offer)
        return index

    def find(self, query: ModelName) -> list[Offer]:
        if self._index is None:
            self._index = self._build()
        if query.pattern is None:
            return list(self._index.get(query.key, []))
        return [
            offer
            for offers in self._index.values()
            for offer in offers
            if query.matches(offer.model_id, offer.key)
        ]


class StaticPriceSource:
    """Hand-maintained offers (per-project overrides, negotiated prices, private deployments)."""

    def __init__(self, offers: Iterable[Offer]) -> None:
        self.offers = list(offers)

    def find(self, query: ModelName) -> list[Offer]:
        return [o for o in self.offers if query.matches(o.model_id, o.key)]
