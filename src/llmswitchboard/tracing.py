"""Metadata-only call traces. Prompt and response text are never recorded; only a SHA-256."""

from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

from llmswitchboard.folders import state_folder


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
    api_cost: float | None = None  # subscription routes: the same tokens at API list prices
    cached_tokens: int | None = None  # prompt tokens served from the provider's prompt cache
    cached_tokens_estimated: bool = False  # True: estimated from earlier prompts, not reported by the provider
    prompt_sha256: str | None = None
    provider_request_id: str | None = None
    error_type: str | None = None
    tags: dict[str, str] = field(default_factory=dict)  # caller metadata; must be non-sensitive
    trace_id: str = field(default_factory=lambda: uuid4().hex)
    request_id: str | None = None  # the gateway request this attempt belongs to (one per client call)
    timestamp: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    # In-memory only, for console display. Never serialized (see to_dict).
    _text: tuple[Any, str | None] | None = field(default=None, repr=False, compare=False)
    _request: Any = field(default=None, repr=False, compare=False)  # RequestSpan this attempt belongs to

    @property
    def model(self) -> str:
        return self.requested_model

    def to_dict(self) -> dict[str, Any]:
        # Not asdict(): it deep-copies, and private fields (_text, _request) may hold unpicklable objects.
        data = {f.name: getattr(self, f.name) for f in fields(self) if not f.name.startswith("_")}
        data["tags"] = dict(self.tags)
        data["model"] = self.model
        return data


TraceSink = Callable[[TraceRecord], None]

_PROJECT_BAD = re.compile(r"[\\/#?%:]")


def normalize_project(name: str) -> str:
    """Validate a W&B project name; whitespace runs become single spaces."""

    cleaned = " ".join(str(name).split())
    if not cleaned or len(cleaned) > 128 or _PROJECT_BAD.search(cleaned):
        raise ValueError("project must be 1-128 characters without / \\ # ? % :")
    return cleaned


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


class SQLiteTraceSink:
    """Persist searchable local traces without requiring W&B or Weave."""

    def __init__(self, path: str | Path, *, content: bool = True) -> None:
        self.path = Path(path).expanduser()
        self.wants_text = content
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=30)
        connection.row_factory = sqlite3.Row
        return connection

    def _init_db(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS traces (
                id TEXT PRIMARY KEY, run_id TEXT NOT NULL, timestamp TEXT NOT NULL,
                requested_model TEXT, route TEXT, provider TEXT, provider_model_id TEXT,
                status TEXT, cache_hit INTEGER, latency_ms REAL, attempt INTEGER,
                input_tokens INTEGER, output_tokens INTEGER, priced_cost REAL,
                reported_cost REAL, api_cost REAL, cached_tokens INTEGER,
                cached_tokens_estimated INTEGER, error_type TEXT, tags TEXT,
                input TEXT, output TEXT, request_id TEXT
            )""")
            columns = {row[1] for row in db.execute("PRAGMA table_info(traces)")}
            if "request_id" not in columns:  # files written before requests had their own id
                db.execute("ALTER TABLE traces ADD COLUMN request_id TEXT")
            db.execute("CREATE INDEX IF NOT EXISTS traces_request ON traces(request_id)")
            db.execute("CREATE INDEX IF NOT EXISTS traces_time ON traces(timestamp DESC)")
            db.execute("CREATE INDEX IF NOT EXISTS traces_run ON traces(run_id)")
            db.execute("CREATE INDEX IF NOT EXISTS traces_model ON traces(requested_model)")

    def __call__(self, record: TraceRecord) -> None:
        input_text = output_text = None
        if self.wants_text and record._text is not None:
            input_text = json.dumps(record._text[0], ensure_ascii=False, default=str)
            output_text = record._text[1]
        values = (
            record.trace_id, record.run_id, record.timestamp, record.requested_model,
            record.route, record.provider, record.provider_model_id, record.status,
            int(record.cache_hit), record.latency_ms, record.attempt, record.input_tokens,
            record.output_tokens, record.priced_cost, record.reported_cost, record.api_cost,
            record.cached_tokens, int(record.cached_tokens_estimated), record.error_type,
            json.dumps(record.tags, sort_keys=True), input_text, output_text, record.request_id,
        )
        with self._lock, self._connect() as db:
            db.execute("""INSERT OR REPLACE INTO traces
                (id, run_id, timestamp, requested_model, route, provider, provider_model_id,
                 status, cache_hit, latency_ms, attempt, input_tokens, output_tokens,
                 priced_cost, reported_cost, api_cost, cached_tokens, cached_tokens_estimated,
                 error_type, tags, input, output, request_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""", values)


class RequestSpan:
    """One gateway request: the parent of every route attempt, so sinks can show a trace tree."""

    def __init__(self, handles: dict[Any, Any]) -> None:
        self.handles = handles  # sink -> that sink's handle for this request
        self.id = uuid4().hex
        self.attempts = 0
        self.cost = 0.0
        self.api_cost = 0.0

    def end(self, output: dict[str, Any] | None = None, exception: BaseException | None = None) -> None:
        output = {**(output or {}), "attempts": self.attempts, "cost": self.cost}
        if self.api_cost:
            output["api_cost"] = self.api_cost
        for sink, handle in self.handles.items():
            try:
                sink.end_request(handle, output, exception)
            except Exception:  # noqa: BLE001 - tracing must never break a request
                logging.getLogger(__name__).warning("trace sink failed to end request", exc_info=True)


class Tracer:
    """Fan out trace records to sinks and keep them in memory for inspection."""

    def __init__(self, *sinks: TraceSink, keep_in_memory: bool = True, run_id: str | None = None,
                 project_file: str | Path | None = None,
                 project_files: Mapping[str, str | Path] | None = None) -> None:
        self.sinks = list(sinks)
        # Scope -> file, highest precedence first: "local" (this directory) overrides "global" (user-level).
        files = dict(project_files or ({"global": project_file} if project_file else {}))
        self.project_files = {scope: Path(path).expanduser() for scope, path in files.items()}
        self.project: str | None = None
        self._project_stamp: tuple[int | None, ...] | None = None
        self._project_lock = threading.Lock()
        # Prompt/response text is attached to records only when a sink asks for it.
        self.wants_text = any(getattr(sink, "wants_text", False) for sink in self.sinks)
        self.keep_in_memory = keep_in_memory
        self.records: list[TraceRecord] = []
        self.run_id = run_id or uuid4().hex

    def set_project(self, name: str | None, scope: str = "global") -> str | None:
        """Send new traces to W&B/Weave project ``name`` (``None`` clears that scope's choice).

        ``scope`` is ``"global"`` (one user-level file, shared by every gateway) or ``"local"``
        (this directory only; overrides global). Takes effect immediately, without a restart.
        Returns the project now in effect.
        """

        name = normalize_project(name) if name else None
        if scope not in self.project_files:
            raise ValueError(f"scope must be one of {sorted(self.project_files)}")
        path = self.project_files[scope]
        with self._project_lock:
            if name:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps({"project": name}), encoding="utf-8")
            else:
                path.unlink(missing_ok=True)
            self._apply_project(self._resolve_project())
            self._project_stamp = self._stamp()
        return self.project

    def _stamp(self) -> tuple[int | None, ...]:
        out = []
        for path in self.project_files.values():
            try:
                out.append(path.stat().st_mtime_ns)
            except OSError:
                out.append(None)
        return tuple(out)

    def _resolve_project(self) -> str | None:
        for path in self.project_files.values():  # local first
            try:
                return normalize_project(json.loads(path.read_text(encoding="utf-8"))["project"])
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return None

    def _apply_project(self, name: str | None) -> None:
        if name == self.project:
            return
        for sink in self.sinks:
            switch = getattr(sink, "set_project", None)
            if switch is not None:
                switch(name)
        self.project = name

    def sync_project(self) -> None:
        """Pick up a project change written by another process (e.g. ``llmswitchboard project``)."""

        if not self.project_files or self._stamp() == self._project_stamp:
            return
        with self._project_lock:
            stamp = self._stamp()
            if stamp == self._project_stamp:
                return
            self._project_stamp = stamp
            self._apply_project(self._resolve_project())

    def begin_request(self, model: str, tags: dict[str, str], messages: Any = None) -> RequestSpan:
        """Open a parent span for one request; sinks without span support are skipped."""

        self.sync_project()
        handles: dict[Any, Any] = {}
        for sink in self.sinks:
            begin = getattr(sink, "begin_request", None)
            if begin is None:
                continue
            try:
                handle = begin(model, tags, messages if self.wants_text else None)
            except Exception:  # noqa: BLE001 - tracing must never break a request
                logging.getLogger(__name__).warning("trace sink failed to begin request", exc_info=True)
                continue
            if handle is not None:
                handles[sink] = handle
        return RequestSpan(handles)

    def emit(self, record: TraceRecord) -> None:
        self.sync_project()
        if record._request is not None:
            record._request.attempts += 1
            if record.status == "succeeded" and not record.cache_hit:
                record._request.cost += (
                    record.reported_cost if record.reported_cost is not None else record.priced_cost
                ) or 0.0
                record._request.api_cost += record.api_cost or 0.0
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


def format_cost(cost: float | None, api_cost: float | None = None) -> str:
    """``$0.000000``; a free (subscription) call also shows its API-price equivalent: ``$0.000000 ($0.012345)``."""

    if cost is None:
        return "n/a"
    text = f"${cost:.6f}"
    if api_cost and not cost:
        text += f" (${api_cost:.6f})"
    return text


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
        self.api_total = 0.0  # what free subscription calls would have cost at API prices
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
            api_cost = None if record.cache_hit or cost else record.api_cost
            if record.cache_hit:
                cost = 0.0  # a cache hit is not billed
            else:
                self.total += cost or 0.0
                self.api_total += api_cost or 0.0
            tag = " · cache hit" if record.cache_hit else ""
            total = f"${self.total:.6f}" + (f" (${self.api_total:.6f})" if self.api_total else "")
            cached = (f" ({record.cached_tokens}{'~' if record.cached_tokens_estimated else ''} cached)"
                      if record.cached_tokens else "")
            head = (f"── call {self.count} · {model} · {route} · in {record.input_tokens}{cached} / out {record.output_tokens} "
                    f"tokens · cost {format_cost(cost, api_cost)}{tag} · total {total} ")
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
        import os

        owns_run = run is None
        if run is None:
            from pathlib import Path

            import wandb

            # wandb would otherwise auto-init Weave with autopatching on, which records full prompts.
            os.environ.setdefault("WANDB_DISABLE_WEAVE", "true")
            # Run files go to <dir>/wandb; default gateway-data/wandb (WANDB_DIR still wins if set).
            base = Path(dir or os.environ.get("WANDB_DIR") or state_folder()).expanduser()
            base.mkdir(parents=True, exist_ok=True)
            run = wandb.init(project=project, entity=entity, name=run_name, dir=str(base), reinit=True)
        self.run = run
        self.total = 0.0
        self._init = (project, entity, run_name, dir)
        self._owns_run = owns_run

    def set_project(self, name: str | None) -> None:
        if not self._owns_run:
            return
        import os
        project, entity, run_name, dir_ = self._init
        self.run.finish()
        import wandb

        self.run = wandb.init(project=name or project, entity=entity, name=run_name, reinit=True,
                              dir=str(Path(dir_ or os.environ.get("WANDB_DIR") or state_folder()).expanduser()))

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
            "cached_tokens": record.cached_tokens, "cached_tokens_estimated": record.cached_tokens_estimated,
            "cost": cost, "api_cost": record.api_cost, "total_cost": self.total, "error_type": record.error_type,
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
        self.op_name = op_name
        self._default = (project, entity)
        self._owns_init = op is None
        if op is None:
            import weave

            self.client = weave.init(f"{entity}/{project}" if entity else project,
                                     settings={"implicitly_patch_integrations": False})

            @weave.op(name=self.op_name)
            def op(**fields: Any) -> dict[str, Any]:  # noqa: ARG001 - inputs are what Weave records
                return {"status": fields["status"], "cost": fields["cost"], "api_cost": fields.get("api_cost")}

        self.op = op
        self.total = 0.0

    def set_project(self, name: str | None) -> None:
        if not self._owns_init:
            return
        import weave

        project, entity = self._default
        project = name or project
        self.client = weave.init(f"{entity}/{project}" if entity else project,
                                 settings={"implicitly_patch_integrations": False})

        @weave.op(name=self.op_name)
        def op(**fields: Any) -> dict[str, Any]:  # noqa: ARG001 - inputs are what Weave records
            return {"status": fields["status"], "cost": fields["cost"], "api_cost": fields.get("api_cost")}

        self.op = op

    def begin_request(self, model: str, tags: dict[str, str], messages: Any = None) -> Any:
        """Open the parent call: one request = one Weave trace, with an attempt span per route tried."""

        if not self._owns_init:
            return None
        inputs: dict[str, Any] = {"requested_model": model, "tags": dict(tags)}
        if self.content and messages is not None:
            inputs["input"] = messages
        name = tags.get(self.name_tag)
        call = self.client.create_call("llmgateway.request", inputs, parent=None, attributes=dict(tags),
                                       display_name=name or None, use_stack=False)
        return self.client, call

    def end_request(self, handle: Any, output: dict[str, Any], exception: BaseException | None) -> None:
        client, call = handle
        client.finish_call(call, output=output, exception=exception)

    def __call__(self, record: TraceRecord) -> None:
        cost = record.reported_cost if record.reported_cost is not None else record.priced_cost
        if record.status == "succeeded" and not record.cache_hit:
            self.total += cost or 0.0
        handle = record._request.handles.get(self) if record._request is not None else None
        if handle is not None:
            self._attempt_span(handle, record, cost)
            return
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
            output_tokens=record.output_tokens, cost=cost, api_cost=record.api_cost, total_cost=self.total,
            error_type=record.error_type, prompt_sha256=record.prompt_sha256, tags=record.tags,
            **({"input": record._text[0], "output": record._text[1]} if self.content and record._text else {}),
        )

    def _attempt_span(self, handle: Any, record: TraceRecord, cost: float | None) -> None:
        """Child span with its real duration (started latency_ms ago), under the request's trace."""

        client, parent = handle
        ended = datetime.now(UTC)
        started = ended - timedelta(milliseconds=record.latency_ms)
        inputs: dict[str, Any] = {
            "requested_model": record.requested_model, "route": record.route, "provider": record.provider,
            "provider_model_id": record.provider_model_id, "litellm_model": record.litellm_model,
            "attempt": record.attempt, "prompt_sha256": record.prompt_sha256,
        }
        output: dict[str, Any] = {
            "status": record.status, "cache_hit": record.cache_hit, "latency_ms": record.latency_ms,
            "input_tokens": record.input_tokens, "output_tokens": record.output_tokens,
            "cached_tokens": record.cached_tokens, "cached_tokens_estimated": record.cached_tokens_estimated,
            "cost": cost, "api_cost": record.api_cost, "total_cost": self.total, "error_type": record.error_type,
        }
        if self.content and record._text:
            inputs["input"], output["output"] = record._text[0], record._text[1]
        call = client.create_call(
            "llmgateway.call", inputs, parent=parent, attributes=dict(record.tags),
            display_name=f"{record.route}/{record.provider}", use_stack=False, started_at=started)
        error = RuntimeError(record.error_type) if record.status == "failed" else None
        client.finish_call(call, output=output, exception=error, ended_at=ended)

    def finish(self) -> None:
        import weave

        weave.finish()
