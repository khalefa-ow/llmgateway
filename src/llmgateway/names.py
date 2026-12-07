"""Model-name canonicalization so the same model matches across catalogs.

Examples that all map to ``claude-sonnet-4-5``::

    claude-sonnet-4.5                 (OpenRouter style)
    deepseek-chat@fp8                 (same model; ``@fp8`` only selects fp8 routes, see SelectionPolicy)
    anthropic/claude-sonnet-4.5       (OpenRouter id)
    claude-sonnet-4-5-20250929        (Anthropic dated snapshot)
    openrouter/anthropic/claude-sonnet-4.5
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_DATE_SUFFIX = re.compile(r"-(\d{8}|\d{4}-\d{2}-\d{2})$")
_ROUTE_PREFIXES = ("openrouter/",)


@dataclass(frozen=True)
class ModelName:
    """A parsed model name."""

    raw: str
    key: str  # canonical, provider-independent key
    author: str | None  # e.g. "openai" from "openai/gpt-4o-mini"
    variant: str | None  # e.g. "free" from "...:free"
    snapshot: str | None  # date suffix, normalized to YYYYMMDD
    pattern: re.Pattern[str] | None = None  # set for regex queries
    quantizations: frozenset[str] = frozenset()  # e.g. {"fp8"} from "model@fp8" or {"fp8","bf16"} from "model@fp8,bf16"

    def matches(self, model_id: str, key: str) -> bool:
        """Exact canonical-key match, or (regex query) a search over the id or canonical key."""

        if self.pattern is not None:
            return bool(self.pattern.search(model_id.lower()) or self.pattern.search(key))
        return key == self.key


def parse_model_name(name: str) -> ModelName:
    raw = name
    text = name.strip().lower().lstrip("~")
    quantizations: frozenset[str] = frozenset()
    if "@" in text:  # "deepseek-chat@fp8" or "deepseek-chat@fp8,bf16"
        text, _, quant = text.rpartition("@")
        quantizations = frozenset(q.strip() for q in quant.split(",") if q.strip())
    for prefix in _ROUTE_PREFIXES:
        text = text.removeprefix(prefix)
    variant = None
    if ":" in text:
        text, variant = text.split(":", 1)
    author = None
    if "/" in text:
        author, text = text.rsplit("/", 1)
        author = author.split("/")[-1] or None
    text = text.replace(".", "-").replace("_", "-")
    snapshot = None
    match = _DATE_SUFFIX.search(text)
    if match:
        snapshot = match.group(1).replace("-", "")
        text = text[: match.start()]
    return ModelName(raw=raw, key=text, author=author, variant=variant, snapshot=snapshot, quantizations=quantizations)


def parse_query(query: str, regex: bool = False) -> ModelName:
    """Exact-name query, or a case-insensitive regular expression searched in model ids."""

    if not regex:
        return parse_model_name(query)
    try:
        pattern = re.compile(query, re.IGNORECASE)
    except re.error as exc:
        raise ValueError(f"invalid regular expression {query!r}: {exc}") from exc
    return ModelName(raw=query, key="", author=None, variant=None, snapshot=None, pattern=pattern)


def canonical_key(name: str) -> str:
    return parse_model_name(name).key
