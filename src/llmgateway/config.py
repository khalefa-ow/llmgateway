"""YAML configuration for llmgateway.

The file holds settings only. Credentials are never read from YAML: providers use their
standard environment variables (e.g. OPENROUTER_API_KEY).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from llmgateway.cache import ResponseCache
from llmgateway.catalog import JsonFetcher
from llmgateway.client import LLMClient
from llmgateway.selector import RouteSelector, SelectionPolicy
from llmgateway.tracing import JsonlTraceSink, Tracer

_POLICY_KEYS = {
    "providers", "require_credentials", "excluded_quantizations", "allowed_variants",
    "excluded_providers", "min_context_length", "input_tokens", "output_tokens",
    "prefer_direct_on_tie", "allow_any_variant",
}
_FROZENSET_KEYS = {"excluded_quantizations", "allowed_variants", "excluded_providers"}
_SECTIONS = {"policy", "client", "cache", "trace", "catalog"}
_SECRET_KEYS = {"api_key", "apikey", "token", "access_token", "auth_token", "secret", "password"}
_SECRET_SUFFIXES = ("_api_key", "_secret", "_password", "_access_token", "_auth_token")


def _reject_unknown(section: str, data: dict[str, Any], allowed: set[str]) -> None:
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ValueError(f"unknown keys in {section!r}: {unknown}")


def _reject_secrets(data: Any, path: str = "") -> None:
    if isinstance(data, dict):
        for key, value in data.items():
            name = str(key).lower()
            if name in _SECRET_KEYS or name.endswith(_SECRET_SUFFIXES):
                raise ValueError(f"credentials must not be stored in config: {path}{key}")
            _reject_secrets(value, f"{path}{key}.")


def load_config(path: str | Path) -> dict[str, Any]:
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise TypeError(f"config must be a mapping: {path}")
    _reject_unknown("config", payload, _SECTIONS)
    _reject_secrets(payload)
    return payload


def policy_from_config(config: dict[str, Any]) -> SelectionPolicy:
    section = dict(config.get("policy") or {})
    _reject_unknown("policy", section, _POLICY_KEYS)
    providers = section.get("providers")
    if providers == "all":
        section["providers"] = None
    elif providers is not None:
        section["providers"] = tuple(providers)
    for key in _FROZENSET_KEYS & section.keys():
        section[key] = frozenset(section[key] or ())
    return SelectionPolicy(**section)


def build_client(config: dict[str, Any] | str | Path, **overrides: Any) -> LLMClient:
    """Build an ``LLMClient`` from a parsed config mapping or a YAML path."""

    if not isinstance(config, dict):
        config = load_config(config)
    catalog = dict(config.get("catalog") or {})
    _reject_unknown("catalog", catalog, {"cache_dir", "ttl_hours", "use_disk_cache"})
    fetcher = JsonFetcher(
        cache_dir=catalog.get("cache_dir"),
        ttl_seconds=float(catalog.get("ttl_hours", 24)) * 3600,
        use_disk_cache=catalog.get("use_disk_cache", True),
    )
    selector = RouteSelector(policy=policy_from_config(config), fetcher=fetcher)

    cache_cfg = dict(config.get("cache") or {})
    _reject_unknown("cache", cache_cfg, {"enabled", "path", "ttl_seconds", "scope"})
    cache = None
    if cache_cfg.get("enabled", False):
        if not cache_cfg.get("path"):
            raise ValueError("cache.path is required when cache.enabled is true")
        cache = ResponseCache(cache_cfg["path"], ttl_seconds=cache_cfg.get("ttl_seconds"))

    trace_cfg = dict(config.get("trace") or {})
    _reject_unknown("trace", trace_cfg, {"path", "keep_in_memory", "run_id"})
    sinks = [JsonlTraceSink(trace_cfg["path"])] if trace_cfg.get("path") else []
    tracer = Tracer(
        *sinks, keep_in_memory=trace_cfg.get("keep_in_memory", True), run_id=trace_cfg.get("run_id")
    )

    client_cfg = dict(config.get("client") or {})
    _reject_unknown("client", client_cfg, {"max_attempts"})
    kwargs: dict[str, Any] = {
        "selector": selector,
        "cache": cache,
        "cache_scope": cache_cfg.get("scope", "offer"),
        "tracer": tracer,
        "max_attempts": client_cfg.get("max_attempts", 3),
    }
    kwargs.update(overrides)
    return LLMClient(**kwargs)
