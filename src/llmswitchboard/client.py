"""High-level client: pick the cheapest route, call it, fall back, cache, and trace."""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from llmswitchboard.cache import ResponseCache, stable_hash
from llmswitchboard.catalog import Offer
from llmswitchboard.selector import NoOfferError, RankedOffer, RouteSelector
from llmswitchboard.tracing import Tracer, TraceRecord

Messages = Sequence[dict[str, Any]]
SUBSCRIPTION_PREFIX = "sub/"  # e.g. sub/anthropic/<model> or sub/openai/<model>
SUBSCRIPTION_SOURCE = "subscription"


def parse_subscription(model: str) -> tuple[str | None, str]:
    """Return the catalog provider and model name without changing the request ID."""
    if not model.startswith(SUBSCRIPTION_PREFIX):
        return None, model
    provider, _, name = model.removeprefix(SUBSCRIPTION_PREFIX).partition("/")
    if provider == "chatgpt":
        provider = "openai"
    if provider not in {"anthropic", "openai"} or not name.strip():
        raise ValueError(f"expected sub/anthropic, sub/openai or sub/chatgpt followed by a model, got {model!r}")
    return provider, name


def split_subscription_providers(providers: Sequence[str] | None) -> tuple[list[str], Sequence[str] | None]:
    """Split ``sub``/``sub/<name>`` policy entries from ordinary providers.

    Returns (subscription providers in listed order, remaining providers; ``None`` means all).
    """

    if providers is None:
        return [], None
    subs: list[str] = []
    paid: list[str] = []
    for entry in providers:
        if entry != "sub" and not entry.startswith(SUBSCRIPTION_PREFIX):
            paid.append(entry)
            continue
        name = "" if entry == "sub" else entry.removeprefix(SUBSCRIPTION_PREFIX)
        name = "openai" if name == "chatgpt" else name
        if name not in {"", "openai", "anthropic"}:
            raise ValueError(f"unknown subscription provider {entry!r}: use sub, sub/openai, sub/chatgpt or sub/anthropic")
        for item in [name] if name else ["openai", "anthropic"]:
            if item not in subs:
                subs.append(item)
    return subs, tuple(paid)


@dataclass
class TransportResult:
    content: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    reported_cost: float | None = None
    request_id: str | None = None
    cached_tokens: int | None = None  # prompt tokens the provider says it served from its prompt cache


Transport = Callable[[Offer, Messages, dict[str, Any]], TransportResult]


@dataclass
class CompletionResult:
    content: str
    offer: Offer
    cached: bool
    input_tokens: int | None = None
    output_tokens: int | None = None
    priced_cost: float | None = None
    reported_cost: float | None = None
    request_id: str | None = None
    trace_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    cached_tokens: int | None = None
    cached_tokens_estimated: bool = False


CACHE_TTL_SECONDS = 30 * 60  # providers keep prompt prefixes cached for minutes to hours; assume 30 min
CACHE_MIN_TOKENS, CACHE_BLOCK = 1024, 128  # OpenAI/Anthropic cache prefixes of >= 1024 tokens, in 128-token steps
CACHE_READ_SHARE = 0.1  # cache-hit price as a share of input price, when the catalog lists none


class PromptPrefixes:
    """Recent prompts, to estimate how much of a new prompt a provider has cached when it doesn't say.

    Agents such as Codex resend the whole conversation each turn, so a request whose items start with
    an earlier request's items (within the cache lifetime) reuses that earlier prompt's cached tokens.
    """

    def __init__(self, ttl: float = CACHE_TTL_SECONDS, size: int = 256) -> None:
        import threading
        from collections import deque

        self.ttl = ttl
        self.entries: deque[tuple[tuple[str, ...], int, float]] = deque(maxlen=size)
        self.lock = threading.Lock()

    @staticmethod
    def hashes(messages: Messages) -> tuple[str, ...]:
        return tuple(stable_hash(item) for item in messages)

    def estimate(self, hashes: tuple[str, ...], input_tokens: int) -> int:
        now = time.time()
        with self.lock:
            best = max((tokens for prefix, tokens, at in self.entries
                        if now - at <= self.ttl and len(prefix) <= len(hashes) and hashes[: len(prefix)] == prefix),
                       default=0)
        best = min(best, input_tokens)
        return best - best % CACHE_BLOCK if best >= CACHE_MIN_TOKENS else 0

    def remember(self, hashes: tuple[str, ...], input_tokens: int) -> None:
        with self.lock:
            self.entries.append((hashes, input_tokens, time.time()))


# Anthropic only accepts subscription OAuth tokens for requests that identify as Claude Code;
# anything else gets a generic 429 rate_limit_error.
CLAUDE_CODE_IDENTITY = "You are Claude Code, Anthropic's official CLI for Claude."


@dataclass(frozen=True)
class SubscriptionProxy:
    """Send direct Anthropic calls through a LiteLLM proxy using a Claude subscription.

    Mirrors https://docs.litellm.ai/docs/tutorials/claude_code_max_subscription : the proxy
    (v1.81.14+, ``model_list`` containing ``anthropic/*``) is authenticated with a virtual key in
    ``x-litellm-api-key``, and the subscription OAuth token travels in ``Authorization`` and is
    forwarded to Anthropic. Only values' environment variable *names* live here, never secrets.
    """

    base_url: str
    proxy_key_env: str = "LITELLM_PROXY_API_KEY"
    oauth_token_env: str = "CLAUDE_CODE_OAUTH_TOKEN"  # e.g. from `claude setup-token`
    identity_prompt: str | None = CLAUDE_CODE_IDENTITY  # prepended as a system message; None disables

    def with_identity(self, messages: Messages) -> list[Any]:
        """Prepend the Claude Code identity system message (once) so the OAuth token is accepted."""

        messages = list(messages)
        if not self.identity_prompt:
            return messages
        first = messages[0] if messages else None
        if isinstance(first, dict) and first.get("role") == "system" and first.get("content") == self.identity_prompt:
            return messages
        return [{"role": "system", "content": self.identity_prompt}, *messages]

    def applies_to(self, offer: Offer) -> bool:
        return offer.route == "direct" and offer.provider == "anthropic"

    def call_kwargs(self, env: Mapping[str, str]) -> dict[str, Any]:
        proxy_key, oauth = env.get(self.proxy_key_env), env.get(self.oauth_token_env)
        missing = [n for n, v in ((self.proxy_key_env, proxy_key), (self.oauth_token_env, oauth)) if not v]
        if missing:
            raise RuntimeError(f"subscription proxy needs env vars: {', '.join(missing)}")
        return {
            "api_base": self.base_url.rstrip("/"),
            "api_key": "subscription",  # placeholder; real auth is in the headers below
            "extra_headers": {
                "x-litellm-api-key": f"Bearer {proxy_key}",
                "Authorization": f"Bearer {oauth}",
                "anthropic-beta": "oauth-2025-04-20",
            },
        }


class LiteLLMTransport:
    """Default transport. Requires the ``litellm`` extra."""

    def __init__(
        self,
        env: Mapping[str, str] | None = None,
        subscription: SubscriptionProxy | None = None,
        **defaults: Any,
    ) -> None:
        self.env = env if env is not None else os.environ
        if subscription is None and self.env.get("LITELLM_PROXY_URL"):
            subscription = SubscriptionProxy(self.env["LITELLM_PROXY_URL"])  # inferred from env
        self.subscription = subscription
        self.defaults = defaults

    def __call__(self, offer: Offer, messages: Messages, params: dict[str, Any]) -> TransportResult:
        try:
            import litellm
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise RuntimeError("install litellm to make live calls") from exc
        kwargs = {**self.defaults, **params}
        extra_body = {**offer.extra_body, **kwargs.pop("extra_body", {})}
        if extra_body:
            kwargs["extra_body"] = extra_body
        if offer.api_base:
            kwargs.setdefault("api_base", offer.api_base)
        auth: dict[str, Any] = {"api_key": self.env.get(offer.api_key_env)}
        subscription = self.subscription
        is_claude_subscription = offer.source == SUBSCRIPTION_SOURCE and offer.provider == "anthropic"
        is_codex_subscription = offer.source == SUBSCRIPTION_SOURCE and offer.provider == "openai"
        if is_claude_subscription and subscription is None:  # explicit sub/anthropic model
            subscription = SubscriptionProxy(self.env.get("LITELLM_PROXY_URL") or "http://localhost:4000")
        if subscription is not None and (is_claude_subscription or subscription.applies_to(offer)):
            if is_claude_subscription:  # explicit sub/anthropic model: start the proxy if needed
                from llmswitchboard.proxy import ensure_proxy

                ensure_proxy(subscription.base_url, self.env)
            sub = subscription.call_kwargs(self.env)
            kwargs.pop("api_base", None)
            headers = {**kwargs.pop("extra_headers", {}), **sub.pop("extra_headers")}
            auth = {**sub, "extra_headers": headers}
            messages = subscription.with_identity(messages)
        elif is_codex_subscription:
            # LiteLLM's chatgpt/ provider owns OAuth login and token refresh. Passing even a
            # placeholder API key would select API billing instead of the ChatGPT subscription.
            auth = {}
        if "_responses" in kwargs:
            from llmswitchboard.responses import request_response

            return request_response(
                litellm.responses, offer, messages, kwargs.pop("_responses"),
                kwargs.pop("_on_event", None), {**auth, **kwargs},
            )
        response = litellm.completion(
            model=offer.litellm_model,
            messages=list(messages),
            **auth,
            **kwargs,
        )
        usage = getattr(response, "usage", None)
        hidden = getattr(response, "_hidden_params", None) or {}
        reported = getattr(usage, "cost", None) if usage is not None else None
        if reported is None:
            reported = hidden.get("response_cost")
        details = getattr(usage, "prompt_tokens_details", None) if usage is not None else None
        return TransportResult(
            content=response.choices[0].message.content or "",
            input_tokens=getattr(usage, "prompt_tokens", None),
            output_tokens=getattr(usage, "completion_tokens", None),
            reported_cost=float(reported) if reported is not None else None,
            request_id=getattr(response, "id", None),
            cached_tokens=getattr(details, "cached_tokens", None),
        )


class LLMClient:
    """Route each call to the cheapest acceptable offer.

    Args:
        selector: ranks offers; defaults to live OpenRouter + LiteLLM price catalogs.
        transport: performs the call; defaults to LiteLLM.
        cache: optional ``ResponseCache``; disabled when ``None``.
        cache_scope: ``"offer"`` keys the cache by exact route+provider; ``"model"`` by canonical
            model (and snapshot), so hits survive a change of cheapest route.
        tracer: receives one metadata-only ``TraceRecord`` per attempt (including cache hits).
        max_attempts: offers tried in price order before giving up (1 disables fallback).
    """

    def __init__(
        self,
        selector: RouteSelector | None = None,
        transport: Transport | None = None,
        cache: ResponseCache | None = None,
        cache_scope: Literal["offer", "model"] = "offer",
        tracer: Tracer | None = None,
        max_attempts: int = 3,
    ) -> None:
        self.selector = selector or RouteSelector()
        self.transport = transport or LiteLLMTransport()
        self.cache = cache
        self.cache_scope = cache_scope
        self.tracer = tracer or Tracer()
        self.max_attempts = max(1, max_attempts)
        self.prefixes = PromptPrefixes()

    def _subscription_routes(self, provider: str, name: str, overrides: dict[str, Any]) -> list[RankedOffer]:
        overrides = {**overrides, "providers": (provider,), "require_credentials": False}
        ranked = self.selector.rank(name, **overrides)
        if provider == "openai":
            return [
                replace(
                    r,
                    estimated_cost=0.0,
                    offer=replace(
                        r.offer,
                        litellm_model=f"chatgpt/{r.offer.model_id}",
                        input_cost_per_token=0.0,
                        output_cost_per_token=0.0,
                        cache_read_cost_per_token=0.0,
                        list_input_cost_per_token=r.offer.input_cost_per_token,
                        list_output_cost_per_token=r.offer.output_cost_per_token,
                        list_cache_read_cost_per_token=r.offer.cache_read_cost_per_token,
                        source=SUBSCRIPTION_SOURCE,
                    ),
                )
                for r in ranked
            ]
        return [replace(r, offer=replace(r.offer, source=SUBSCRIPTION_SOURCE,
                                         list_input_cost_per_token=r.offer.input_cost_per_token,
                                         list_output_cost_per_token=r.offer.output_cost_per_token,
                                         list_cache_read_cost_per_token=r.offer.cache_read_cost_per_token))
                for r in ranked]

    def quote(self, model: str, **policy_overrides: Any) -> list[RankedOffer]:
        """Rank routes, subscription routes first when the policy enables them.

        ``sub/anthropic/<model>`` uses the Claude subscription proxy. ``sub/openai/<model>``
        and ``sub/chatgpt/<model>`` use LiteLLM's ``chatgpt/`` provider and its persisted ChatGPT OAuth login.
        A plain model name also gets subscription routes (ahead of paid ones) when
        ``policy.providers`` lists ``sub``, ``sub/openai``, ``sub/chatgpt`` or ``sub/anthropic``.
        """

        provider, name = parse_subscription(model)
        if provider is not None:
            return self._subscription_routes(provider, name, policy_overrides)
        providers = policy_overrides.get(
            "providers", getattr(getattr(self.selector, "policy", None), "providers", None)
        )
        subs, paid = split_subscription_providers(providers)
        if subs:
            policy_overrides = {**policy_overrides, "providers": paid}
        routes: list[RankedOffer] = []
        for sub_provider in subs:
            try:
                routes += self._subscription_routes(sub_provider, model, policy_overrides)
            except NoOfferError:
                continue  # e.g. a GPT model has no Anthropic subscription route
        if routes and not paid:
            return routes
        try:
            return routes + self.selector.rank(model, **policy_overrides)
        except NoOfferError:
            if routes:
                return routes
            raise

    def cheapest(self, model: str, **policy_overrides: Any) -> Offer:
        return self.selector.cheapest(model, **policy_overrides)

    def _cache_key(self, offer: Offer, messages: Messages, params: dict[str, Any]) -> str:
        identity: dict[str, Any] = (
            {"key": offer.key, "snapshot": offer.snapshot}
            if self.cache_scope == "model"
            else {"route": offer.route, "provider": offer.provider, "model": offer.model_id}
        )
        return stable_hash({"identity": identity, "messages": list(messages), "params": params})

    def _trace(self, model: str, offer: Offer, attempt: int, _span: Any = None, **fields: Any) -> TraceRecord:
        record = TraceRecord(
            run_id=self.tracer.run_id,
            requested_model=model,
            route=offer.route,
            provider=offer.provider,
            provider_model_id=offer.model_id,
            litellm_model=offer.litellm_model,
            attempt=attempt,
            _request=_span,
            request_id=getattr(_span, "id", None),
            quoted_input_cost_per_token=offer.input_cost_per_token,
            quoted_output_cost_per_token=offer.output_cost_per_token,
            **fields,
        )
        self.tracer.emit(record)
        return record

    def _cached_tokens(self, messages: Messages, result: TransportResult) -> tuple[int, bool]:
        """Prompt tokens served from the provider's cache: as reported, or estimated from this gateway's
        recent prompts when the provider reports none (subscription backends usually report 0)."""

        if result.input_tokens is None:
            return 0, False
        hashes = PromptPrefixes.hashes(messages)
        reported = result.cached_tokens or 0
        estimate = self.prefixes.estimate(hashes, result.input_tokens)
        self.prefixes.remember(hashes, result.input_tokens)
        return (estimate, True) if estimate > reported else (reported, False)

    def complete(
        self,
        model: str,
        messages: Messages,
        *,
        offers: Sequence[Offer] | None = None,
        use_cache: bool = True,
        tags: dict[str, str] | None = None,
        policy: dict[str, Any] | None = None,
        _on_event: Callable[[str], None] | None = None,
        **params: Any,
    ) -> CompletionResult:
        """Call ``model`` via the cheapest route. ``params`` go to the transport (e.g.
        ``temperature``, ``max_tokens``, ``response_format``).

        The whole call is one trace: a parent span for the request, one child span per route tried.
        """

        span = self.tracer.begin_request(model, dict(tags or {}), list(messages))
        try:
            result = self._complete(
                model, messages, offers=offers, use_cache=use_cache, tags=tags, policy=policy,
                _on_event=_on_event, _span=span, **params,
            )
        except Exception as exc:
            span.end(exception=exc)
            raise
        span.end(output={
            "status": "succeeded", "route": result.offer.route, "provider": result.offer.provider,
            "cache_hit": result.cached, "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens, "cached_tokens": result.cached_tokens,
            "cached_tokens_estimated": result.cached_tokens_estimated,
            **({"output": result.content} if self.tracer.wants_text else {}),
        })
        return result

    def _complete(
        self,
        model: str,
        messages: Messages,
        *,
        offers: Sequence[Offer] | None,
        use_cache: bool,
        tags: dict[str, str] | None,
        policy: dict[str, Any] | None,
        _on_event: Callable[[str], None] | None,
        _span: Any,
        **params: Any,
    ) -> CompletionResult:

        # A request may bring its own transport (the Anthropic pass-through sends the caller's credentials).
        transport = params.pop("_transport", None) or self.transport
        candidates = list(offers) if offers else [r.offer for r in self.quote(model, **(policy or {}))]
        prompt_sha256 = stable_hash(list(messages))
        tags = dict(tags or {})
        last_error: Exception | None = None

        def text(reply: str | None) -> tuple[Any, str | None] | None:
            return (list(messages), reply) if self.tracer.wants_text else None

        emitted = False

        def publish(event: str) -> None:
            nonlocal emitted
            emitted = True
            if _on_event:
                _on_event(event)

        cache_params = {**params, "_requested_model": model} if "_responses" in params else params
        for attempt, offer in enumerate(candidates[: self.max_attempts], start=1):
            key = self._cache_key(offer, messages, cache_params)
            if self.cache is not None and use_cache:
                started = time.perf_counter()
                hit = self.cache.get(key)
                if hit is not None:
                    record = self._trace(
                        model, offer, attempt, _span=_span, status="succeeded", cache_hit=True,
                        latency_ms=(time.perf_counter() - started) * 1000,
                        input_tokens=hit.get("input_tokens"), output_tokens=hit.get("output_tokens"),
                        prompt_sha256=prompt_sha256, tags=tags, _text=text(hit["content"]),
                    )
                    return CompletionResult(
                        content=hit["content"], offer=offer, cached=True,
                        input_tokens=hit.get("input_tokens"), output_tokens=hit.get("output_tokens"),
                        priced_cost=0.0, reported_cost=0.0, trace_id=record.trace_id,
                    )
            started = time.perf_counter()
            try:
                options = dict(params)
                if _on_event:
                    options["_on_event"] = publish
                result = transport(offer, messages, options)
            except Exception as exc:  # noqa: BLE001 - try the next-cheapest route
                self._trace(
                    model, offer, attempt, _span=_span, status="failed", cache_hit=False,
                    latency_ms=(time.perf_counter() - started) * 1000,
                    prompt_sha256=prompt_sha256, error_type=type(exc).__name__, tags=tags,
                    _text=text(None),
                )
                if emitted:  # Switching routes would splice two responses together.
                    raise
                last_error = exc
                continue
            latency_ms = (time.perf_counter() - started) * 1000
            cached, estimated = self._cached_tokens(messages, result)
            priced = (
                offer.estimate_cost(result.input_tokens, result.output_tokens, cached)
                if result.input_tokens is not None and result.output_tokens is not None
                else None
            )
            api_cost = (
                (max(result.input_tokens - min(cached, result.input_tokens), 0)) * offer.list_input_cost_per_token
                + cached * (offer.list_cache_read_cost_per_token
                            if offer.list_cache_read_cost_per_token is not None
                            else offer.list_input_cost_per_token * CACHE_READ_SHARE)
                + result.output_tokens * (offer.list_output_cost_per_token or 0.0)
                if offer.list_input_cost_per_token is not None and priced is not None
                else None
            )
            record = self._trace(
                model, offer, attempt, _span=_span, status="succeeded", cache_hit=False, latency_ms=latency_ms,
                input_tokens=result.input_tokens, output_tokens=result.output_tokens,
                cached_tokens=cached if result.input_tokens is not None else None,
                cached_tokens_estimated=estimated,
                priced_cost=priced, reported_cost=result.reported_cost, api_cost=api_cost,
                prompt_sha256=prompt_sha256, provider_request_id=result.request_id, tags=tags,
                _text=text(result.content),
            )
            if self.cache is not None and use_cache:
                self.cache.put(
                    key,
                    {
                        "content": result.content,
                        "input_tokens": result.input_tokens,
                        "output_tokens": result.output_tokens,
                        "provider_model_id": offer.model_id,
                    },
                )
            return CompletionResult(
                content=result.content, offer=offer, cached=False,
                input_tokens=result.input_tokens, output_tokens=result.output_tokens,
                priced_cost=priced, reported_cost=result.reported_cost,
                request_id=result.request_id, trace_id=record.trace_id,
                cached_tokens=record.cached_tokens, cached_tokens_estimated=estimated,
            )
        assert last_error is not None
        raise last_error
