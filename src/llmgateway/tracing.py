"""Metadata-only call traces. Prompt and response text are never recorded; only a SHA-256."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4


@dataclass
class TraceRecord:
    run_id: str
    requested_model: str
    route: str
    provider: str
    provider_model_id: str
    litellm_model: str
    status: str  # "succeeded" | "failed"
    cache_hit: bool
    latency_ms: float
    attempt: int = 1
    input_tokens: int | None = None
    output_tokens: int | None = None
    quoted_input_cost_per_token: float | None = None
    quoted_output_cost_per_token: float | None = None
    priced_cost: float | None = None  # quoted prices x actual tokens
    reported_cost: float | None = None  # cost reported by provider/LiteLLM, when available
    prompt_sha256: str | None = None
    provider_request_id: str | None = None
    error_type: str | None = None
    tags: dict[str, str] = field(default_factory=dict)  # caller metadata; must be non-sensitive
    trace_id: str = field(default_factory=lambda: uuid4().hex)
    timestamp: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    # In-memory only, for console display. Never serialized (see to_dict).
    _text: tuple[Any, str | None] | None = field(default=None, repr=False, compare=False)

    @property
    def model(self) -> str:
        return self.requested_model

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["model"] = self.model
        data.pop("_text", None)
        return data


TraceSink = Callable[[TraceRecord], None]


class JsonlTraceSink:
    """Append traces to a JSONL file (thread-safe within a process)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser()
        self._lock = threading.Lock()

    def __call__(self, record: TraceRecord) -> None:
        line = json.dumps(record.to_dict(), sort_keys=True)
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")


class Tracer:
    """Fan out trace records to sinks and keep them in memory for inspection."""

    def __init__(self, *sinks: TraceSink, keep_in_memory: bool = True, run_id: str | None = None) -> None:
        self.sinks = list(sinks)
        # Prompt/response text is attached to records only when a sink asks for it.
        self.wants_text = any(getattr(sink, "wants_text", False) for sink in self.sinks)
        self.keep_in_memory = keep_in_memory
        self.records: list[TraceRecord] = []
        self.run_id = run_id or uuid4().hex

    def emit(self, record: TraceRecord) -> None:
        if self.keep_in_memory:
            self.records.append(record)
        for sink in self.sinks:
            sink(record)

    def summary(self) -> dict[str, Any]:
        records = self.records
        return {
            "calls": len(records),
            "cache_hits": sum(r.cache_hit for r in records),
            "failures": sum(r.status == "failed" for r in records),
            "input_tokens": sum(r.input_tokens or 0 for r in records if not r.cache_hit),
            "output_tokens": sum(r.output_tokens or 0 for r in records if not r.cache_hit),
            "priced_cost": sum(r.priced_cost or 0.0 for r in records if not r.cache_hit),
        }


class PrintTraceSink:
    """Print each attempt to stderr: route, tokens, cost and running total.

    ``show_content=True`` also prints the request messages and the response text. Off by default,
    because prompts can contain sensitive data.
    """

    def __init__(self, stream: Any = None, *, show_content: bool = False, width: int = 100) -> None:
        import sys

        self.stream = stream or sys.stderr
        self.show_content = show_content
        self.width = width
        self.wants_text = show_content
        self.total = 0.0
        self.count = 0

    def __call__(self, record: TraceRecord) -> None:
        self.count += 1
        route = f"{record.route}:{record.provider}:{record.provider_model_id}"
        model = f"requested {record.requested_model} -> called {record.litellm_model}"
        if record.status != "succeeded":
            head = f"── call {self.count} · FAILED {route} · {record.error_type} · {model} "
            out = [head + "─" * max(4, self.width - len(head))]
        else:
            cost = record.reported_cost if record.reported_cost is not None else record.priced_cost
            if record.cache_hit:
                cost = 0.0  # a cache hit is not billed
            else:
                self.total += cost or 0.0
            shown = "n/a" if cost is None else f"${cost:.6f}"
            tag = " · cache hit" if record.cache_hit else ""
            head = (f"── call {self.count} · {model} · {route} · in {record.input_tokens} / out {record.output_tokens} "
                    f"tokens · cost {shown}{tag} · total ${self.total:.6f} ")
            out = [head + "─" * max(4, self.width - len(head))]
        if self.show_content and record._text is not None:
            messages, reply = record._text
            out.append("request:")
            for message in messages:
                out.append(_indent(f"[{message.get('role', '?')}] {_text_of(message.get('content'))}"))
            if reply is not None:
                out.append("response:")
                out.append(_indent(reply))
        print("\n".join(out), file=self.stream)


def _text_of(content: Any) -> str:
    if isinstance(content, list):  # multimodal parts
        return " ".join(str(p.get("text", p.get("type", ""))) if isinstance(p, dict) else str(p) for p in content)
    return "" if content is None else str(content)


def _indent(text: str) -> str:
    return "\n".join("    " + line for line in text.splitlines() or [""])


class WandbTraceSink:
    """Log each attempt's metadata (never prompt/response text) to Weights & Biases.

    Needs ``WANDB_API_KEY`` (or ``wandb login``); ``WANDB_MODE=offline`` works without network.
    """

    def __init__(self, project: str = "llmgateway", entity: str | None = None, run_name: str | None = None,
                 run: Any = None, dir: str | None = None) -> None:
        if run is None:
            import os
            from pathlib import Path

            import wandb

            # wandb would otherwise auto-init Weave with autopatching on, which records full prompts.
            os.environ.setdefault("WANDB_DISABLE_WEAVE", "true")
            # Run files go to <dir>/wandb; default .llmgateway/wandb (WANDB_DIR still wins if set).
            base = Path(dir or os.environ.get("WANDB_DIR") or ".llmgateway").expanduser()
            base.mkdir(parents=True, exist_ok=True)
            run = wandb.init(project=project, entity=entity, name=run_name, dir=str(base), reinit=True)
        self.run = run
        self.total = 0.0

    def __call__(self, record: TraceRecord) -> None:
        cost = record.reported_cost if record.reported_cost is not None else record.priced_cost
        if record.status == "succeeded" and not record.cache_hit:
            self.total += cost or 0.0
        self.run.log({
            "route": record.route, "provider": record.provider, "model": record.model,
            "provider_model_id": record.provider_model_id,
            "requested_model": record.requested_model, "status": record.status, "cache_hit": record.cache_hit,
            "attempt": record.attempt, "latency_ms": record.latency_ms,
            "input_tokens": record.input_tokens, "output_tokens": record.output_tokens,
            "cost": cost, "total_cost": self.total, "error_type": record.error_type,
            "prompt_sha256": record.prompt_sha256, **{f"tag/{k}": v for k, v in record.tags.items()},
        })

    def finish(self) -> None:
        self.run.finish()


class WeaveTraceSink:
    """Send each attempt to W&B Weave (the *Traces* tab) as a call named ``llmgateway.call``.

    Metadata only (model, route, tokens, cost, latency, prompt hash); never prompt/response text.
    Weave's autopatching of provider SDKs is turned off here because it would record full prompts
    and responses. Needs ``WANDB_API_KEY`` (or ``wandb login``).

    Per-call tags become Weave call attributes (filterable in the Traces tab). If a call has the tag
    named by ``name_tag`` (default ``name``), the call is displayed under that name instead of
    ``op_name``.
    """

    def __init__(self, project: str = "llmgateway", entity: str | None = None, op: Any = None,
                 content: bool = False, op_name: str = "llmgateway.call", name_tag: str = "name") -> None:
        self.content = content
        self.wants_text = content
        self.name_tag = name_tag
        if op is None:
            import weave

            weave.init(f"{entity}/{project}" if entity else project,
                       settings={"implicitly_patch_integrations": False})

            @weave.op(name=op_name)
            def op(**fields: Any) -> dict[str, Any]:  # noqa: ARG001 - inputs are what Weave records
                return {"status": fields["status"], "cost": fields["cost"]}

        self.op = op
        self.total = 0.0

    def __call__(self, record: TraceRecord) -> None:
        cost = record.reported_cost if record.reported_cost is not None else record.priced_cost
        if record.status == "succeeded" and not record.cache_hit:
            self.total += cost or 0.0
        weave_kwargs: dict[str, Any] = {"attributes": dict(record.tags)}
        if record.tags.get(self.name_tag):
            weave_kwargs["display_name"] = record.tags[self.name_tag]
        self.op(
            __weave=weave_kwargs,
            requested_model=record.requested_model, model=record.model,
            provider_model_id=record.provider_model_id,
            litellm_model=record.litellm_model, route=record.route, provider=record.provider,
            status=record.status, cache_hit=record.cache_hit, attempt=record.attempt,
            latency_ms=record.latency_ms, input_tokens=record.input_tokens,
            output_tokens=record.output_tokens, cost=cost, total_cost=self.total,
            error_type=record.error_type, prompt_sha256=record.prompt_sha256, tags=record.tags,
            **({"input": record._text[0], "output": record._text[1]} if self.content and record._text else {}),
        )

    def finish(self) -> None:
        import weave

        weave.finish()
