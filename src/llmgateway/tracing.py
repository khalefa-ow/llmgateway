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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


TraceSink = Callable[[TraceRecord], None]


class JsonlTraceSink:
    """Append traces to a JSONL file (thread-safe within a process)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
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
