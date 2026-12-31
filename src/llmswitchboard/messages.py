"""Anthropic Messages API pass-through, so Claude Code can use the gateway (``ANTHROPIC_BASE_URL``).

Requests go to Anthropic unchanged, with the caller's own credentials: Claude Code's subscription
login (``Authorization: Bearer``) or an API key (``x-api-key``). The gateway never holds them. It
streams the reply back byte for byte, and records the request like any other one (tags, profile,
tokens, cost, and the prompt and response when content tracing is on), so it shows up in trace search.
"""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Any

from llmswitchboard import legacy
from llmswitchboard.catalog import Offer
from llmswitchboard.client import SUBSCRIPTION_SOURCE, TransportResult, split_subscription_providers

UPSTREAM_ENV = "LLMSWITCHBOARD_ANTHROPIC_URL"
DEFAULT_UPSTREAM = "https://api.anthropic.com"
# Not forwarded: hop-by-hop and transport headers, and the gateway's own (key, trace tags).
DROP_REQUEST = {"host", "content-length", "connection", "keep-alive", "transfer-encoding", "te", "upgrade",
                "accept-encoding", "x-llmswitchboard-key", legacy.KEY_HEADER}
DROP_RESPONSE = {"content-length", "connection", "keep-alive", "transfer-encoding", "content-encoding", "date", "server"}
TIMEOUT = 600.0


def upstream() -> str:
    return (os.environ.get(UPSTREAM_ENV) or DEFAULT_UPSTREAM).rstrip("/")


def forward_headers(headers: Mapping[str, str], trace_prefix: str) -> dict[str, str]:
    return {k: v for k, v in headers.items() if k.lower() not in DROP_REQUEST and not k.lower().startswith(trace_prefix)}


def response_headers(headers: Mapping[str, str]) -> dict[str, str]:
    return {k: v for k, v in headers.items() if k.lower() not in DROP_RESPONSE}


def is_subscription(headers: Mapping[str, str]) -> bool:
    """Claude Code's subscription login sends a Bearer token; API billing sends x-api-key."""

    lowered = {k.lower(): v for k, v in headers.items()}
    return not lowered.get("x-api-key") and lowered.get("authorization", "").lower().startswith("bearer ")


def refusal(client: Any, subscription: bool) -> str | None:
    """Why this profile's routing policy refuses Claude Code, or None when it allows it.

    A subscription login needs ``sub/anthropic`` (or ``sub``) in ``policy.providers``; an API key needs
    ``anthropic``. A policy without a ``providers`` list allows both.
    """

    providers = getattr(getattr(getattr(client, "selector", None), "policy", None), "providers", None)
    if providers is None:
        return None
    subs, paid = split_subscription_providers(providers)
    if subscription and "anthropic" not in subs:
        return "this gateway profile does not allow Claude subscriptions (add sub/anthropic to policy.providers)"
    if not subscription and "anthropic" not in (paid or ()):
        return "this gateway profile does not allow Anthropic API keys (add anthropic to policy.providers)"
    return None


def anthropic_error(message: str) -> dict[str, Any]:
    """An error in Anthropic's own shape, so Claude Code shows the message."""

    return {"type": "error", "error": {"type": "permission_error", "message": message}}


def conversation(body: dict[str, Any]) -> list[dict[str, Any]]:
    """The prompt as trace items: the system prompt first, then the messages."""

    system = body.get("system")
    items = [{"role": "system", "content": system}] if system else []
    return items + [m for m in body.get("messages") or [] if isinstance(m, dict)]


def route(client: Any, model: str, subscription: bool) -> Offer:
    """Anthropic's catalog entry for ``model`` (for prices), or an unpriced one for unknown models."""

    offer = None
    try:
        ranked = client.selector.rank(model, providers=("anthropic",), require_credentials=False)
        offer = next((r.offer for r in ranked if r.offer.route == "direct"), ranked[0].offer)
        offer = replace(offer, model_id=model, litellm_model=f"anthropic/{model}")
    except Exception:  # noqa: BLE001 - an unknown or brand-new model still passes through, unpriced
        offer = Offer(route="direct", provider="anthropic", model_id=model, litellm_model=f"anthropic/{model}",
                      key=model, input_cost_per_token=0.0, output_cost_per_token=0.0, api_key_env="ANTHROPIC_API_KEY")
    if not subscription:
        return offer
    return replace(offer, source=SUBSCRIPTION_SOURCE, input_cost_per_token=0.0, output_cost_per_token=0.0,
                   cache_read_cost_per_token=0.0, list_input_cost_per_token=offer.input_cost_per_token,
                   list_output_cost_per_token=offer.output_cost_per_token,
                   list_cache_read_cost_per_token=offer.cache_read_cost_per_token)


class UpstreamError(RuntimeError):
    """Anthropic answered with an error status; the caller gets that status and body unchanged."""

    def __init__(self, status: int, body: bytes, headers: dict[str, str]) -> None:
        super().__init__(f"upstream status {status}")
        self.status, self.body, self.headers = status, body, headers


class Cancelled(RuntimeError):
    pass


class Assembler:
    """Rebuild the final message from a stream's events, for the trace and the token counts."""

    def __init__(self) -> None:
        self.message: dict[str, Any] = {}
        self.blocks: dict[int, dict[str, Any]] = {}
        self.partial: dict[int, str] = {}
        self.error: Any = None

    def event(self, data: dict[str, Any]) -> None:
        kind = data.get("type")
        if kind == "message_start":
            self.message = dict(data.get("message") or {})
        elif kind == "content_block_start":
            self.blocks[data.get("index", len(self.blocks))] = dict(data.get("content_block") or {})
        elif kind == "content_block_delta":
            index, delta = data.get("index", 0), data.get("delta") or {}
            block = self.blocks.setdefault(index, {})
            dtype = delta.get("type")
            if dtype == "text_delta":
                block["text"] = block.get("text", "") + delta.get("text", "")
            elif dtype == "thinking_delta":
                block["thinking"] = block.get("thinking", "") + delta.get("thinking", "")
            elif dtype == "signature_delta":
                block["signature"] = block.get("signature", "") + delta.get("signature", "")
            elif dtype == "input_json_delta":
                self.partial[index] = self.partial.get(index, "") + delta.get("partial_json", "")
        elif kind == "content_block_stop":
            index = data.get("index", 0)
            if index in self.partial:
                raw = self.partial.pop(index)
                try:
                    self.blocks.setdefault(index, {})["input"] = json.loads(raw) if raw else {}
                except ValueError:
                    self.blocks.setdefault(index, {})["input"] = raw
        elif kind == "message_delta":
            self.message.update(data.get("delta") or {})
            usage = {**(self.message.get("usage") or {}), **{k: v for k, v in (data.get("usage") or {}).items()
                                                              if v is not None}}
            self.message["usage"] = usage
        elif kind == "error":
            self.error = data.get("error") or data

    def final(self) -> dict[str, Any]:
        return {**self.message, "content": [self.blocks[i] for i in sorted(self.blocks)]}


def sse_events(lines: list[str]) -> list[dict[str, Any]]:
    out = []
    for line in lines:
        if line.startswith("data:"):
            try:
                data = json.loads(line[5:].strip())
            except ValueError:
                continue
            if isinstance(data, dict):
                out.append(data)
    return out


def usage_result(message: dict[str, Any], content: str) -> TransportResult:
    """Anthropic counts cache reads and writes apart from ``input_tokens``; the trace wants the whole prompt."""

    usage = message.get("usage") or {}
    fresh = usage.get("input_tokens")
    read = usage.get("cache_read_input_tokens") or 0
    written = usage.get("cache_creation_input_tokens") or 0
    total = None if fresh is None else fresh + read + written
    return TransportResult(content, total, usage.get("output_tokens"), None, message.get("id"), read)


class PassThrough:
    """A per-request transport: sends the request once and reports the reply to ``emit``.

    ``emit`` gets ``("start", status, headers)`` once, then ``("chunk", bytes)`` per piece. An error
    status raises ``UpstreamError`` before anything is emitted, so the caller can return it as is.
    """

    def __init__(self, url: str, body: bytes, headers: dict[str, str], emit: Callable[..., None],
                 cancelled: threading.Event, http: Any = None) -> None:
        self.url, self.body, self.headers, self.emit, self.cancelled = url, body, headers, emit, cancelled
        self.http = http

    def __call__(self, offer: Offer, messages: Any, params: dict[str, Any]) -> TransportResult:
        import httpx

        http = self.http or httpx.Client(timeout=httpx.Timeout(TIMEOUT, connect=30.0))
        try:
            with http.stream("POST", self.url, content=self.body, headers=self.headers) as reply:
                headers = response_headers(reply.headers)
                if reply.status_code >= 400:
                    raise UpstreamError(reply.status_code, reply.read(), headers)
                self.emit("start", reply.status_code, headers)
                if "text/event-stream" not in reply.headers.get("content-type", ""):
                    raw = reply.read()
                    self.emit("chunk", raw)
                    message = json.loads(raw)
                    return usage_result(message, json.dumps(message, ensure_ascii=False))
                assembler, pending = Assembler(), ""
                for chunk in reply.iter_bytes():
                    if self.cancelled.is_set():
                        raise Cancelled("client disconnected")
                    self.emit("chunk", chunk)
                    pending += chunk.decode("utf-8", errors="replace")
                    *lines, pending = pending.split("\n")
                    for data in sse_events(lines):
                        assembler.event(data)
                for data in sse_events([pending]):
                    assembler.event(data)
                if assembler.error is not None:
                    raise RuntimeError(f"stream error: {assembler.error}")
                message = assembler.final()
                return usage_result(message, json.dumps(message, ensure_ascii=False))
        finally:
            if self.http is None:
                http.close()


def forward(method: str, url: str, body: bytes, headers: dict[str, str], http: Any = None):
    """One untraced request (token counting and other Claude Code calls): (status, body, headers)."""

    import httpx

    own = http is None
    http = http or httpx.Client(timeout=httpx.Timeout(TIMEOUT, connect=30.0))
    try:
        reply = http.request(method, url, content=body or None, headers=headers)
        return reply.status_code, reply.content, response_headers(reply.headers)
    finally:
        if own:
            http.close()
