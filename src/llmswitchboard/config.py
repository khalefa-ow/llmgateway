"""YAML configuration for llmswitchboard.

The file holds settings only. Credentials are never read from YAML: providers use their
standard environment variables (e.g. OPENROUTER_API_KEY).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

from llmswitchboard.cache import ResponseCache
from llmswitchboard.catalog import JsonFetcher
from llmswitchboard.client import LiteLLMTransport, LLMClient, SubscriptionProxy, split_subscription_providers
from llmswitchboard.folders import LEGACY_STATE_DIR, STATE_DIR, state_folder
from llmswitchboard.legacy import user_file
from llmswitchboard.selector import RouteSelector, SelectionPolicy
from llmswitchboard.tracing import JsonlTraceSink, PrintTraceSink, SQLiteTraceSink, Tracer, WandbTraceSink, WeaveTraceSink

_POLICY_KEYS = {
    "providers", "require_credentials", "excluded_quantizations", "allowed_variants",
    "excluded_providers", "min_context_length", "input_tokens", "output_tokens",
    "prefer_direct_on_tie", "allow_any_variant",
}
_FROZENSET_KEYS = {"excluded_quantizations", "allowed_variants", "excluded_providers"}
# One user-level file, so `llmswitchboard project` works from any directory and every gateway shares it.
# Override with LLMSWITCHBOARD_PROJECT_FILE or `trace.project_file`.
DEFAULT_PROJECT_FILE = os.environ.get("LLMSWITCHBOARD_PROJECT_FILE") or (
    str(user_file((Path(os.environ["APPDATA"]) if os.name == "nt" and os.environ.get("APPDATA")
                   else Path.home() / ".config") / "llmswitchboard" / "project.json")))
LOCAL_PROJECT_NAME = "project.json"  # in the state folder of the gateway's working directory


STATE_DIR_ENV = "LLMSWITCHBOARD_STATE_DIR"  # set by the tray on each profile: that profile's own folder


def state_path(path: str | Path, state_dir: str | Path | None = None) -> Path:
    """Where a configured path lives. In a tray profile, ``gateway-data/<x>`` (or the older ``.llmgateway/<x>``)
    means ``<profile folder>/<x>``, so each profile keeps its files directly in its own folder; other paths
    are unchanged."""

    target = Path(path).expanduser()
    state_dir = state_dir or os.environ.get(STATE_DIR_ENV)
    if state_dir and not target.is_absolute() and target.parts[:1] in ((STATE_DIR,), (LEGACY_STATE_DIR,)):
        return Path(state_dir, *target.parts[1:])
    return target


def project_files(trace_cfg: dict[str, Any]) -> dict[str, str]:
    """Scope -> file, highest precedence first."""

    return {
        "local": str(state_path(trace_cfg.get("local_project_file") or state_folder() / LOCAL_PROJECT_NAME)),
        "global": trace_cfg.get("project_file") or DEFAULT_PROJECT_FILE,
    }


_SECTIONS = {"policy_file", "policy", "server", "client", "cache", "trace", "catalog", "subscription"}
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
    server = payload.get("server") or {}
    if not isinstance(server, dict):
        raise TypeError("server must be a mapping")
    _reject_unknown("server", server, {"host", "port", "policy_dir"})
    if "port" in server and (not isinstance(server["port"], int) or not 1 <= server["port"] <= 65535):
        raise ValueError("server.port must be an integer between 1 and 65535")
    policy_file = payload.get("policy_file")
    if policy_file:  # relative paths resolve against the config file; inline `policy:` keys override
        target = Path(policy_file).expanduser()
        if not target.is_absolute():
            target = Path(path).resolve().parent / target
        base = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
        if not isinstance(base, dict):
            raise TypeError(f"policy file must be a mapping: {target}")
        _reject_unknown(f"policy file {target.name}", base, _POLICY_KEYS)
        payload["policy"] = {**base, **(payload.get("policy") or {})}
    return payload


def policy_from_config(config: dict[str, Any]) -> SelectionPolicy:
    section = dict(config.get("policy") or {})
    _reject_unknown("policy", section, _POLICY_KEYS)
    providers = section.get("providers")
    if providers == "all":
        section["providers"] = None
    elif providers is not None:
        section["providers"] = tuple(providers)
        split_subscription_providers(section["providers"])  # validate sub/... entries early
    for key in _FROZENSET_KEYS & section.keys():
        section[key] = frozenset(section[key] or ())
    return SelectionPolicy(**section)


def build_client(
    config: dict[str, Any] | str | Path, *, env_file: str | Path | None = ".env",
    policy_file: str | Path | None = None, **overrides: Any
) -> LLMClient:
    """Build an ``LLMClient`` from a parsed config mapping or a YAML path.

    Loads ``env_file`` (default ``.env`` in the current directory, if present) into the
    environment first, so provider and W&B keys there are used. Existing variables win.
    Pass ``env_file=None`` to skip.
    """

    if env_file is not None:
        from llmswitchboard.cli import load_env_file

        load_env_file(env_file)

    if not isinstance(config, dict):
        config = load_config(config)
    if policy_file is not None:
        selected = yaml.safe_load(Path(policy_file).read_text(encoding="utf-8")) or {}
        if not isinstance(selected, dict):
            raise TypeError(f"policy file must be a mapping: {policy_file}")
        config = {**config, "policy": selected}
    catalog = dict(config.get("catalog") or {})
    _reject_unknown("catalog", catalog, {"cache_dir", "ttl_hours", "use_disk_cache"})
    fetcher = JsonFetcher(
        cache_dir=catalog.get("cache_dir"),
        ttl_seconds=float(catalog.get("ttl_hours", 24)) * 3600,
        use_disk_cache=catalog.get("use_disk_cache", True),
    )
    sub_cfg = dict(config.get("subscription") or {})
    _reject_unknown(
        "subscription", sub_cfg, {"enabled", "base_url", "proxy_key_env", "oauth_token_env", "identity_prompt"}
    )
    env: dict[str, str] | None = None
    transport = None
    if sub_cfg.get("enabled", False):
        if not sub_cfg.get("base_url"):
            raise ValueError("subscription.base_url is required when subscription.enabled is true")
        proxy = SubscriptionProxy(**{k: v for k, v in sub_cfg.items() if k != "enabled"})
        transport = LiteLLMTransport(subscription=proxy)
        # Anthropic routes are credentialed by the subscription, not ANTHROPIC_API_KEY.
        env = {**os.environ, "ANTHROPIC_API_KEY": os.environ.get("ANTHROPIC_API_KEY") or "subscription"}
    selector = RouteSelector(policy=policy_from_config(config), fetcher=fetcher, env=env)

    cache_cfg = dict(config.get("cache") or {})
    _reject_unknown("cache", cache_cfg, {"enabled", "path", "ttl_seconds", "scope"})
    cache = None
    if cache_cfg.get("enabled", False):
        if not cache_cfg.get("path"):
            raise ValueError("cache.path is required when cache.enabled is true")
        cache = ResponseCache(state_path(cache_cfg["path"]), ttl_seconds=cache_cfg.get("ttl_seconds"))

    trace_cfg = dict(config.get("trace") or {})
    _reject_unknown("trace", trace_cfg, {"enabled", "path", "sqlite", "keep_in_memory", "run_id", "print_cost", "wandb", "weave", "project_file", "local_project_file"})
    enabled = trace_cfg.get("enabled", True)  # master switch: false = no sinks, nothing recorded
    sinks: list = [JsonlTraceSink(state_path(trace_cfg["path"]))] if enabled and trace_cfg.get("path") else []
    sqlite_cfg = trace_cfg.get("sqlite", True) if enabled else False
    if sqlite_cfg:
        if sqlite_cfg is True:
            sqlite_cfg = {}
        elif isinstance(sqlite_cfg, str):
            sqlite_cfg = {"path": sqlite_cfg}
        else:
            sqlite_cfg = dict(sqlite_cfg)
        _reject_unknown("trace.sqlite", sqlite_cfg, {"path", "content"})
        sinks.append(SQLiteTraceSink(state_path(sqlite_cfg.get("path") or state_folder() / "traces.sqlite"),
                                     content=sqlite_cfg.get("content", True)))
    print_cfg = trace_cfg.get("print_cost") if enabled else None
    if print_cfg:
        sinks.append(PrintTraceSink(show_content=print_cfg == "content"))
    wandb_cfg = trace_cfg.get("wandb") if enabled else None
    if wandb_cfg:
        wandb_cfg = {} if wandb_cfg is True else dict(wandb_cfg)
        _reject_unknown("trace.wandb", wandb_cfg, {"project", "entity", "run_name", "dir"})
        if os.environ.get(STATE_DIR_ENV) and not os.environ.get("WANDB_DIR"):
            wandb_cfg["dir"] = str(state_path(wandb_cfg.get("dir") or STATE_DIR))
        sinks.append(WandbTraceSink(**wandb_cfg))
    weave_cfg = trace_cfg.get("weave") if enabled else None
    if weave_cfg:
        weave_cfg = {} if weave_cfg is True else dict(weave_cfg)
        _reject_unknown("trace.weave", weave_cfg, {"project", "entity", "content", "op_name", "name_tag"})
        sinks.append(WeaveTraceSink(**weave_cfg))
    tracer = Tracer(
        *sinks,
        keep_in_memory=enabled and trace_cfg.get("keep_in_memory", True),
        run_id=trace_cfg.get("run_id"),
        project_files=project_files(trace_cfg) if enabled else None,
    )
    tracer.sync_project()  # a project chosen earlier with `llmswitchboard project` / the API wins

    client_cfg = dict(config.get("client") or {})
    _reject_unknown("client", client_cfg, {"max_attempts"})
    kwargs: dict[str, Any] = {
        "selector": selector,
        "cache": cache,
        "cache_scope": cache_cfg.get("scope", "offer"),
        "tracer": tracer,
        "max_attempts": client_cfg.get("max_attempts", 3),
    }
    if transport is not None:
        kwargs["transport"] = transport
    kwargs.update(overrides)
    return LLMClient(**kwargs)
