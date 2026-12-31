"""llmswitchboard: call any model through its cheapest route, with tracing and caching."""

from llmswitchboard.legacy import adopt_env

adopt_env()  # before the modules below read their settings

from llmswitchboard.cache import ResponseCache, stable_hash
from llmswitchboard.catalog import (
    PROVIDERS,
    JsonFetcher,
    LiteLLMPriceSource,
    Offer,
    OpenRouterSource,
    ProviderSpec,
    StaticPriceSource,
)
from llmswitchboard.client import (
    CompletionResult,
    LiteLLMTransport,
    LLMClient,
    SubscriptionProxy,
    TransportResult,
)
from llmswitchboard.config import build_client, load_config, policy_from_config
from llmswitchboard.names import ModelName, canonical_key, parse_model_name, parse_query
from llmswitchboard.selector import (
    DEFAULT_PROVIDERS,
    NoOfferError,
    RankedOffer,
    RouteSelector,
    SelectionPolicy,
)
from llmswitchboard.tracing import JsonlTraceSink, PrintTraceSink, Tracer, TraceRecord, WandbTraceSink, WeaveTraceSink

__all__ = [
    "DEFAULT_PROVIDERS",
    "PROVIDERS",
    "CompletionResult",
    "JsonFetcher",
    "JsonlTraceSink",
    "PrintTraceSink",
    "WandbTraceSink",
    "WeaveTraceSink",
    "LLMClient",
    "LiteLLMPriceSource",
    "LiteLLMTransport",
    "ModelName",
    "NoOfferError",
    "Offer",
    "OpenRouterSource",
    "ProviderSpec",
    "RankedOffer",
    "ResponseCache",
    "RouteSelector",
    "SelectionPolicy",
    "StaticPriceSource",
    "TraceRecord",
    "Tracer",
    "SubscriptionProxy",
    "TransportResult",
    "build_client",
    "canonical_key",
    "load_config",
    "policy_from_config",
    "parse_model_name",
    "parse_query",
    "stable_hash",
]
