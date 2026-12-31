"""Rank every known route for a model by estimated cost."""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace

from llmswitchboard.catalog import (
    JsonFetcher,
    LiteLLMPriceSource,
    Offer,
    OpenRouterSource,
    PriceSource,
)
from llmswitchboard.names import parse_query

DEFAULT_PROVIDERS = ("openrouter", "openai", "anthropic", "deepseek")
# Low-bit quantizations change model behavior; exclude unless explicitly allowed.
DEFAULT_EXCLUDED_QUANTIZATIONS = frozenset({"fp4", "int4", "fp6", "int8"})


class NoOfferError(LookupError):
    """No route satisfies the request; ``rejected`` explains why candidates were dropped."""

    def __init__(self, model: str, rejected: list[tuple[Offer, str]]) -> None:
        self.model = model
        self.rejected = rejected
        reasons = sorted({reason for _, reason in rejected})
        detail = f"; rejected candidates: {', '.join(reasons)}" if reasons else "; no catalog match"
        super().__init__(f"no usable route for model {model!r}{detail}")


@dataclass
class SelectionPolicy:
    """Filters applied before ranking. ``providers=None`` means every provider."""

    providers: Sequence[str] | None = DEFAULT_PROVIDERS
    require_credentials: bool = True
    excluded_quantizations: frozenset[str] = DEFAULT_EXCLUDED_QUANTIZATIONS
    allowed_variants: frozenset[str] = frozenset()  # e.g. {"free"}; ":batch" etc. off by default
    excluded_providers: frozenset[str] = frozenset()  # direct names or OpenRouter endpoint tags
    min_context_length: int | None = None
    # Workload shape used for ranking (input/output prices differ in ratio across routes).
    input_tokens: int = 1000
    output_tokens: int = 200
    prefer_direct_on_tie: bool = True
    allow_any_variant: bool = False


@dataclass(frozen=True)
class RankedOffer:
    offer: Offer
    estimated_cost: float


class RouteSelector:
    def __init__(
        self,
        sources: Iterable[PriceSource] | None = None,
        policy: SelectionPolicy | None = None,
        env: Mapping[str, str] | None = None,
        fetcher: JsonFetcher | None = None,
    ) -> None:
        if sources is None:
            fetcher = fetcher or JsonFetcher()
            sources = [OpenRouterSource(fetcher), LiteLLMPriceSource(fetcher)]
        self.sources = list(sources)
        self.policy = policy or SelectionPolicy()
        self.env = env if env is not None else os.environ

    def _reject_reason(
        self, offer: Offer, policy: SelectionPolicy, snapshot: str | None, quantizations: frozenset[str] = frozenset()
    ) -> str | None:
        family = "openrouter" if offer.route == "openrouter" else offer.provider
        if policy.providers is not None and family not in policy.providers:
            return f"provider {family} not enabled"
        if offer.provider in policy.excluded_providers:
            return f"provider {offer.provider} excluded"
        if snapshot and offer.snapshot and offer.snapshot != snapshot:
            return "different snapshot"
        if snapshot and not offer.snapshot:
            return "snapshot not pinned by route"
        if offer.variant and not policy.allow_any_variant and offer.variant not in policy.allowed_variants:
            return f"variant :{offer.variant} not allowed"
        if quantizations:  # explicitly requested in the model name: overrides the default exclusion
            if (offer.quantization or "").lower() not in quantizations:
                return f"quantization {offer.quantization or 'unspecified'} not in requested {sorted(quantizations)}"
        elif offer.quantization and offer.quantization.lower() in policy.excluded_quantizations:
            return f"quantization {offer.quantization} excluded"
        if policy.min_context_length and (offer.context_length or 0) < policy.min_context_length:
            return "context too short"
        if policy.require_credentials and not self.env.get(offer.api_key_env):
            return f"{offer.api_key_env} not set"
        return None

    def candidates(self, model: str, regex: bool = False, **overrides: object) -> tuple[list[RankedOffer], list[tuple[Offer, str]]]:
        """Return (accepted offers sorted cheapest-first, rejected offers with reasons)."""

        policy = replace(self.policy, **overrides) if overrides else self.policy
        query = parse_query(model, regex=regex)
        accepted: list[RankedOffer] = []
        rejected: list[tuple[Offer, str]] = []
        for source in self.sources:
            for offer in source.find(query):
                reason = self._reject_reason(offer, policy, query.snapshot, query.quantizations)
                if reason:
                    rejected.append((offer, reason))
                else:
                    cost = offer.estimate_cost(policy.input_tokens, policy.output_tokens)
                    accepted.append(RankedOffer(offer, cost))

        def sort_key(item: RankedOffer) -> tuple[float, int, str]:
            direct_first = 0 if (item.offer.route == "direct") == policy.prefer_direct_on_tie else 1
            return (round(item.estimated_cost, 15), direct_first, item.offer.label)

        accepted.sort(key=sort_key)
        return accepted, rejected

    def rank(self, model: str, regex: bool = False, **overrides: object) -> list[RankedOffer]:
        accepted, rejected = self.candidates(model, regex=regex, **overrides)
        if not accepted:
            raise NoOfferError(model, rejected)
        return accepted

    def cheapest(self, model: str, regex: bool = False, **overrides: object) -> Offer:
        return self.rank(model, regex=regex, **overrides)[0].offer
