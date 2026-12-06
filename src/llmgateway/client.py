"""High-level client: pick the cheapest route, call it, fall back, cache, and trace."""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from llmgateway.cache import ResponseCache, stable_hash
from llmgateway.catalog import Offer
from llmgateway.selector import RankedOffer, RouteSelector
from llmgateway.tracing import Tracer, TraceRecord

Messages = Sequence[dict[str, Any]]


@dataclass
class TransportResult:
    content: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    reported_cost: float | None = None
    request_id: str | None = None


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


class LiteLLMTransport:
    """Default transport. Requires the ``litellm`` extra."""

    def __init__(self, env: dict[str, str] | None = None, **defaults: Any) -> None:
        self.env = env if env is not None else os.environ
        self.defaults = defaults

    def __call__(self, offer: Offer, messages: Messages, params: dict[str, Any]) -> TransportResult:
        try:
            import litellm
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise RuntimeError("install llmgateway[litellm] to make live calls") from exc
        kwargs = {**self.defaults, **params}
        extra_body = {**offer.extra_body, **kwargs.pop("extra_body", {})}
        if extra_body:
            kwargs["extra_body"] = extra_body
        if offer.api_base:
            kwargs.setdefault("api_base", offer.api_base)
        response = litellm.completion(
            model=offer.litellm_model,
            messages=list(messages),
            api_key=self.env.get(offer.api_key_env),
            **kwargs,
        )
        usage = getattr(response, "usage", None)
        hidden = getattr(response, "_hidden_params", None) or {}
        reported = getattr(usage, "cost", None) if usage is not None else None
        if reported is None:
            reported = hidden.get("response_cost")
        return TransportResult(
            content=response.choices[0].message.content or "",
            input_tokens=getattr(usage, "prompt_tokens", None),
            output_tokens=getattr(usage, "completion_tokens", None),
            reported_cost=float(reported) if reported is not None else None,
            request_id=getattr(response, "id", None),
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

    def quote(self, model: str, **policy_overrides: Any) -> list[RankedOffer]:
        return self.selector.rank(model, **policy_overrides)

    def cheapest(self, model: str, **policy_overrides: Any) -> Offer:
        return self.selector.cheapest(model, **policy_overrides)

    def _cache_key(self, offer: Offer, messages: Messages, params: dict[str, Any]) -> str:
        identity: dict[str, Any] = (
            {"key": offer.key, "snapshot": offer.snapshot}
            if self.cache_scope == "model"
            else {"route": offer.route, "provider": offer.provider, "model": offer.model_id}
        )
        return stable_hash({"identity": identity, "messages": list(messages), "params": params})

    def _trace(self, model: str, offer: Offer, attempt: int, **fields: Any) -> TraceRecord:
        record = TraceRecord(
            run_id=self.tracer.run_id,
            requested_model=model,
            route=offer.route,
            provider=offer.provider,
            provider_model_id=offer.model_id,
            litellm_model=offer.litellm_model,
            attempt=attempt,
            quoted_input_cost_per_token=offer.input_cost_per_token,
            quoted_output_cost_per_token=offer.output_cost_per_token,
            **fields,
        )
        self.tracer.emit(record)
        return record

    def complete(
        self,
        model: str,
        messages: Messages,
        *,
        offers: Sequence[Offer] | None = None,
        use_cache: bool = True,
        tags: dict[str, str] | None = None,
        policy: dict[str, Any] | None = None,
        **params: Any,
    ) -> CompletionResult:
        """Call ``model`` via the cheapest route. ``params`` go to the transport (e.g.
        ``temperature``, ``max_tokens``, ``response_format``)."""

        candidates = list(offers) if offers else [r.offer for r in self.quote(model, **(policy or {}))]
        prompt_sha256 = stable_hash(list(messages))
        tags = dict(tags or {})
        last_error: Exception | None = None
        for attempt, offer in enumerate(candidates[: self.max_attempts], start=1):
            key = self._cache_key(offer, messages, params)
            if self.cache is not None and use_cache:
                started = time.perf_counter()
                hit = self.cache.get(key)
                if hit is not None:
                    record = self._trace(
                        model, offer, attempt, status="succeeded", cache_hit=True,
                        latency_ms=(time.perf_counter() - started) * 1000,
                        input_tokens=hit.get("input_tokens"), output_tokens=hit.get("output_tokens"),
                        prompt_sha256=prompt_sha256, tags=tags,
                    )
                    return CompletionResult(
                        content=hit["content"], offer=offer, cached=True,
                        input_tokens=hit.get("input_tokens"), output_tokens=hit.get("output_tokens"),
                        priced_cost=0.0, reported_cost=0.0, trace_id=record.trace_id,
                    )
            started = time.perf_counter()
            try:
                result = self.transport(offer, messages, dict(params))
            except Exception as exc:  # noqa: BLE001 - try the next-cheapest route
                self._trace(
                    model, offer, attempt, status="failed", cache_hit=False,
                    latency_ms=(time.perf_counter() - started) * 1000,
                    prompt_sha256=prompt_sha256, error_type=type(exc).__name__, tags=tags,
                )
                last_error = exc
                continue
            latency_ms = (time.perf_counter() - started) * 1000
            priced = (
                offer.estimate_cost(result.input_tokens, result.output_tokens)
                if result.input_tokens is not None and result.output_tokens is not None
                else None
            )
            record = self._trace(
                model, offer, attempt, status="succeeded", cache_hit=False, latency_ms=latency_ms,
                input_tokens=result.input_tokens, output_tokens=result.output_tokens,
                priced_cost=priced, reported_cost=result.reported_cost,
                prompt_sha256=prompt_sha256, provider_request_id=result.request_id, tags=tags,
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
            )
        assert last_error is not None
        raise last_error
