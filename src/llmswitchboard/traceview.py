"""Render llmswitchboard traces stored in W&B Weave as one HTML page: request, response, cost, attempts."""

from __future__ import annotations

import html
import json
from typing import Any

from llmswitchboard.tracing import format_cost


def _flat(call: Any) -> dict[str, Any]:
    """Inputs and output of a call merged into one dict (older calls nested them under ``fields``)."""

    inputs = dict(call.inputs or {})
    inputs = dict(inputs.get("fields") or inputs)
    output = call.output
    output = dict(output) if hasattr(output, "keys") else {}
    # Selected columns come back as None where a call lacks them; that must not hide the other side's value.
    return {**inputs, **{k: v for k, v in output.items() if v is not None or k not in inputs}}


def _row(call: Any) -> dict[str, Any]:
    duration = (call.ended_at - call.started_at).total_seconds() * 1000 if call.ended_at and call.started_at else None
    return {"id": call.id, "parent": call.parent_id, "started_at": str(call.started_at or ""),
            "duration_ms": duration, "name": call.display_name or "", "url": getattr(call, "ui_url", None),
            **_flat(call)}


REQUEST_OP = "llmgateway.request"
ATTEMPT_OP = "llmgateway.call"


def parse_since(text: str):
    """``30m`` / ``2h`` / ``7d`` ago, or an ISO date/time, as an aware UTC datetime."""

    from datetime import datetime, timedelta, timezone

    units = {"m": "minutes", "h": "hours", "d": "days"}
    if text[-1:] in units and text[:-1].isdigit():
        return datetime.now(timezone.utc) - timedelta(**{units[text[-1]]: int(text[:-1])})
    when = datetime.fromisoformat(text)
    return when if when.tzinfo else when.replace(tzinfo=timezone.utc)


class Match:
    """A request filter. ``meta`` checks fields that come without content (model, status, time, cost,
    tags); ``terms`` are words that must all appear in the request, response or model, matched by Weave
    itself (see ``text_query``) so content never has to be downloaded to search it."""

    def __init__(self, terms: list[str], model: str | None, status: str | None, cutoff: str | None,
                 min_cost: float | None, tags: dict[str, str]) -> None:
        self.terms, self.model, self.status, self.cutoff = terms, model, status, cutoff
        self.min_cost, self.tags = min_cost, tags

    def meta(self, row: dict) -> bool:
        if self.model and self.model.lower() not in str(row.get("requested_model") or "").lower():
            return False
        if self.status and str(row.get("status") or "").lower() != self.status.lower():
            return False
        tags = row.get("tags") or {}
        for name, value in self.tags.items():
            if str(tags.get(name) or "").lower() != value.strip().lower():
                return False
        if self.min_cost is not None and float(row.get("cost") or 0.0) < self.min_cost:
            return False
        if self.cutoff and str(row.get("started_at") or "").replace(" ", "T") < self.cutoff[:19]:
            return False
        return True

    def text(self, row: dict) -> bool:
        """The same test as ``text_query``, on a row that has its content (offline use and tests)."""

        hay = " ".join(_pretty(row.get(k, "")) for k in ("input", "output", "requested_model", "name", "tags"))
        return all(t in hay.lower() for t in self.terms)

    def __call__(self, row: dict) -> bool:
        return self.meta(row) and self.text(row)


def matcher(search: str | None = None, model: str | None = None, status: str | None = None,
            since: str | None = None, min_cost: float | None = None,
            incoming_port: str | None = None, source_port: str | None = None,
            profile: str | None = None) -> Match | None:
    """Filter over request rows; ``None`` when no filter is set. Search is a case-insensitive
    substring of the request, response and model (all words must appear)."""

    if not any(v is not None for v in (search, model, status, since, min_cost, incoming_port, source_port, profile)):
        return None
    tags = {k: v for k, v in (("incoming_port", incoming_port), ("source_port", source_port),
                              ("profile", profile)) if v}
    return Match((search or "").lower().split(), model, status,
                 parse_since(since).isoformat() if since else None, min_cost, tags)


TEXT_FIELDS = ("inputs.input", "output.output", "inputs.requested_model")


def text_query(terms: list[str]) -> dict:
    """Weave query: every term appears (case-insensitive) in the request, the response or the model."""

    def contains(field: str, term: str) -> dict:
        return {"$contains": {"input": {"$getField": field}, "substr": {"$literal": term},
                              "case_insensitive": True}}

    each = [{"$or": [contains(field, term) for field in TEXT_FIELDS]} for term in terms]
    return {"$expr": each[0] if len(each) == 1 else {"$and": each}}


LIGHT_COLUMNS = ["op_name", "started_at", "ended_at", "parent_id", "display_name"]
# Everything the list shows, without the prompt and response (Codex sends ~1.5 MB of history per request:
# 20 full requests take a minute to download, these columns a second).
_FIELDS = ("requested_model", "route", "provider", "provider_model_id", "status", "cost", "api_cost",
           "attempts", "attempt", "cache_hit", "latency_ms", "input_tokens", "output_tokens", "cached_tokens",
           "cached_tokens_estimated", "error_type")
META_COLUMNS = [*LIGHT_COLUMNS, "inputs.tags", *(f"inputs.{f}" for f in _FIELDS), *(f"output.{f}" for f in _FIELDS)]
BATCH = 50


def fetch_calls(project: str, entity: str | None = None, limit: int = 20, keep: Match | None = None,
                scan: int = 3000, client: Any = None, content: bool = True) -> list[dict]:
    """Newest-first requests (one trace each) with their ``attempts``; also lists pre-trace flat calls.

    ``keep`` filters requests; ``scan`` is how many recent calls to look through when it is set.
    ``client`` is an already-open Weave client (a running gateway passes its own). ``content=False``
    leaves out the prompt and response (rows get ``lazy: True``; load them with ``fetch_call``)."""

    if client is None:
        import weave

        client = weave.init(f"{entity}/{project}" if entity else project,
                            settings={"implicitly_patch_integrations": False})
    # Weave sorts metadata-only rows fast but is slow to sort or send rows that carry full prompts.
    # So: list ids light (words are matched by Weave itself), then load only the shown requests.
    sort = [{"field": "started_at", "direction": "desc"}]
    if keep is not None and keep.terms:
        window = client.get_calls(query=text_query(keep.terms), sort_by=sort, limit=scan, columns=LIGHT_COLUMNS)
    else:
        window = client.get_calls(sort_by=sort, limit=scan if keep else max(200, limit * 60), columns=LIGHT_COLUMNS)
    candidates: dict[str, bool] = {}  # request id -> legacy (a lone span logged before traces existed)
    for call in window:
        op = str(call.op_name)
        if REQUEST_OP in op:
            candidates.setdefault(call.id, False)
        elif ATTEMPT_OP in op:  # a matching attempt stands for its request
            candidates.setdefault(call.parent_id or call.id, not call.parent_id)
    columns = None if content else META_COLUMNS
    order = list(candidates.items())
    requests: list[dict] = []
    for start in range(0, len(order), BATCH):
        if len(requests) >= limit:
            break
        batch = order[start:start + BATCH] if keep else order[start:start + limit - len(requests)]
        rows = _by_id(client, [cid for cid, _ in batch], columns)
        for cid, legacy in batch:
            row = rows.get(cid)
            if row is not None and len(requests) < limit and (keep is None or keep.meta(row)):
                requests.append({**row, "legacy": legacy, "lazy": not content})
    ids = [r["id"] for r in requests if not r["legacy"]]
    attempts: dict[str, list[dict]] = {}
    for start in range(0, len(ids), BATCH):
        for call in client.get_calls(filter={"parent_ids": ids[start:start + BATCH]}, columns=columns):
            attempts.setdefault(call.parent_id, []).append(_row(call))
    for request in requests:
        request["attempts"] = sorted(attempts.get(request["id"], []), key=lambda r: r["started_at"])
    requests.sort(key=lambda r: r["started_at"], reverse=True)
    return requests[:limit]


def fetch_call(client: Any, call_id: str) -> dict | None:
    """One call with its prompt and response."""

    return _by_id(client, [call_id]).get(call_id)


class LocalTraceReader:
    """Read the gateway's local SQLite trace index using the same row shape as Weave."""

    def __init__(self, path: str | Any) -> None:
        import sqlite3

        self.path = str(path)
        self.db = sqlite3.connect(self.path, timeout=30, check_same_thread=False)
        self.db.row_factory = sqlite3.Row

    @property
    def has_request(self) -> bool:
        # Files from before requests had their own id lack the column until a new gateway opens them.
        return "request_id" in {row[1] for row in self.db.execute("PRAGMA table_info(traces)")}

    @staticmethod
    def _attempt(row: Any) -> dict:
        data = dict(row)
        data["tags"] = json.loads(data.get("tags") or "{}")
        data["cache_hit"] = bool(data.get("cache_hit"))
        data["cached_tokens_estimated"] = bool(data.get("cached_tokens_estimated"))
        data["started_at"] = data.get("timestamp") or ""
        data["id"] = data.get("id")
        data["name"] = "llmgateway.call"
        return data

    def rows(self, keep: Match | None = None, limit: int = 20, scan: int = 3000) -> list[dict]:
        raw = self.db.execute("SELECT * FROM traces ORDER BY timestamp DESC LIMIT ?", (scan,)).fetchall()
        groups: dict[str, list[dict]] = {}
        has_request = self.has_request
        for item in raw:
            attempt = self._attempt(item)
            # One entry per gateway request. Older rows carry no request id: each attempt stands alone,
            # because run_id is shared by every call a gateway process makes.
            request_id = item["request_id"] if has_request else None
            groups.setdefault(str(request_id or item["id"]), []).append(attempt)
        result = []
        for request_id, attempts in groups.items():
            attempts.sort(key=lambda item: item.get("timestamp") or "")
            chosen = next((a for a in reversed(attempts) if a.get("status") == "succeeded"), attempts[-1])
            row = dict(chosen)
            row.update({"id": request_id, "attempts": attempts, "lazy": False,
                        "started_at": attempts[0].get("timestamp") or ""})
            input_data = next((a.get("input") for a in attempts if a.get("input")), None)
            output_data = next((a.get("output") for a in reversed(attempts) if a.get("output") is not None), None)
            if input_data:
                try:
                    row["input"] = json.loads(input_data)
                except (TypeError, ValueError):
                    row["input"] = input_data
            if output_data is not None:
                row["output"] = output_data
            if keep is None or keep(row):
                result.append(row)
        return result[:limit]

    def content(self, request_id: str) -> str | None:
        if self.has_request:
            rows = self.db.execute("SELECT * FROM traces WHERE request_id = ? OR (request_id IS NULL AND id = ?) "
                                   "ORDER BY timestamp", (request_id, request_id)).fetchall()
        else:
            rows = self.db.execute("SELECT * FROM traces WHERE id = ?", (request_id,)).fetchall()
        if not rows:
            return None
        attempts = [self._attempt(row) for row in rows]
        first = next((a.get("input") for a in attempts if a.get("input")), None)
        last = next((a.get("output") for a in reversed(attempts) if a.get("output") is not None), None)
        row = attempts[-1]
        if first:
            try:
                row["input"] = json.loads(first)
            except (TypeError, ValueError):
                row["input"] = first
        row["output"] = last
        return content_html(row)

    def close(self) -> None:
        self.db.close()


def _by_id(client: Any, ids: list[str], columns: list[str] | None = None) -> dict[str, dict]:
    """Rows for these call ids, fetched in batches (fast: no sort)."""

    rows: dict[str, dict] = {}
    for start in range(0, len(ids), BATCH):
        chunk = ids[start:start + BATCH]
        wanted = set(chunk)
        for call in client.get_calls(filter={"call_ids": chunk}, limit=len(chunk), columns=columns):
            if call.id in wanted:
                rows[call.id] = _row(call)
    return rows


def _pretty(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, indent=2, ensure_ascii=False, default=str)


def response_text(output: Any) -> str:
    """Readable text from a stored Responses payload (single response or list of stream events)."""

    try:
        data = json.loads(output) if isinstance(output, str) else output
    except ValueError:
        return _pretty(output)
    if isinstance(data, list) and data:  # stream: each event is a JSON string (or dict)
        events = [json.loads(e) if isinstance(e, str) else e for e in data]
        last = events[-1]
        response = last.get("response", last) if isinstance(last, dict) else last
    else:
        response = data
    if isinstance(response, dict) and isinstance(response.get("output"), list):
        parts = []
        for item in response["output"]:
            for content in item.get("content") or []:
                if isinstance(content, dict) and content.get("text"):
                    parts.append(content["text"])
            if item.get("type") in {"function_call", "custom_tool_call"}:
                parts.append(f"[tool call] {item.get('name')} {item.get('arguments') or item.get('input') or ''}")
        if parts:
            return "\n".join(parts)
    if isinstance(response, dict) and isinstance(response.get("content"), list):  # Anthropic message
        text = _content_text(response["content"])
        if text:
            return text
    return _pretty(output)


def _attempt_line(a: dict[str, Any]) -> str:
    cost = a.get("cost")
    bits = [f"#{a.get('attempt')}", f"{a.get('route')}/{a.get('provider')}", a.get("status"),
            f"{(a.get('duration_ms') or a.get('latency_ms') or 0):.0f} ms",
            format_cost(cost, a.get("api_cost")) if cost is not None else "no cost",
            "cache hit" if a.get("cache_hit") else None,
            a.get("error_type")]
    cls = "ok" if a.get("status") == "succeeded" else "bad"
    return f'<li class="{cls}">{html.escape(" · ".join(str(b) for b in bits if b))}</li>'


def _content_text(content: Any) -> str:
    """Plain text of a message's content (a string, or a list of typed parts)."""

    if isinstance(content, str):
        return content
    parts = []
    for part in content or []:
        if isinstance(part, str):
            parts.append(part)
        elif isinstance(part, dict):
            kind = part.get("type")
            if part.get("text") is not None:
                parts.append(str(part["text"]))
            elif kind in {"input_image", "image_url", "image", "document"}:
                parts.append(f"[{kind.removeprefix('input_')}]")
            elif kind in {"tool_use", "server_tool_use"}:  # Anthropic (Claude Code)
                parts.append(f"[tool call] {part.get('name')} {_pretty(part.get('input'))}")
            elif kind in {"tool_result", "web_search_tool_result"}:
                parts.append(f"[tool output]\n{_content_text(part.get('content'))}")
            elif kind == "thinking":
                parts.append(f"[thinking]\n{part.get('thinking') or ''}")
            elif kind == "redacted_thinking":
                parts.append("[thinking] (redacted)")
            elif kind == "tool_addition":  # Claude Code lists its tools inside the conversation
                tool = part.get("tool") or {}
                definition = tool.get("definition") or {}
                parts.append(f"[tool available] {definition.get('name') or tool.get('name') or tool.get('type')}")
            else:
                parts.append(_pretty(part))
    return "\n".join(parts)


def message_blocks(messages: Any) -> list[tuple[str, str]]:
    """(label, text) per conversation item, with text kept as real text (no JSON escaping)."""

    if isinstance(messages, str):
        return [("input", messages)]
    blocks = []
    for item in messages if isinstance(messages, list) else [messages]:
        if not isinstance(item, dict):
            blocks.append(("item", _pretty(item)))
            continue
        kind = item.get("type")
        if kind in {"function_call", "custom_tool_call"}:
            args = item.get("arguments") or item.get("input") or ""
            blocks.append((f"tool call · {item.get('name')}", args if isinstance(args, str) else _pretty(args)))
        elif kind in {"function_call_output", "custom_tool_call_output"}:
            out = item.get("output")
            blocks.append(("tool output", out if isinstance(out, str) else _content_text(out) or _pretty(out)))
        elif kind == "additional_tools" or "tools" in item and "content" not in item:
            names = [t.get("name") for t in item.get("tools") or [] if isinstance(t, dict)]
            blocks.append(("tools available", ", ".join(str(n) for n in names) or "(none)"))
        elif kind == "reasoning":
            blocks.append(("reasoning", _content_text(item.get("summary")) or "(encrypted)"))
        elif "content" in item:
            blocks.append((str(item.get("role") or kind or "message"), _content_text(item.get("content"))))
        else:
            blocks.append((str(kind or "item"), _pretty(item)))
    return blocks


LONG_CHARS, LONG_LINES = 1500, 25  # longer blocks start collapsed (Codex's instructions run to ~100 KB)
CODE_ROLES = {"tool", "tools"}  # tool calls/outputs keep a monospace font; prose uses the UI font


def _block(label: str, text: str, open_: bool = False, cls: str = "") -> str:
    """One message box. It grows with its text (no inner scroll bar); long ones start collapsed."""

    role = label.split(" ")[0]
    cls = f"msg {html.escape(role)}" + (" code" if role in CODE_ROLES else "") + (f" {cls}" if cls else "")
    if "added" in cls and not open_:  # inside the full request; the top section's heading already says so
        label = f"new · {label}"
    body = f'<div class="text">{html.escape(text) or "<i>(empty)</i>"}</div>'
    if open_ or (len(text) <= LONG_CHARS and text.count("\n") <= LONG_LINES):
        return f'<div class="{cls}"><div class="role">{html.escape(label)}</div>{body}</div>'
    preview = html.escape(_short(" ".join(text.split()), 90))
    return (f'<details class="{cls}"><summary class="role">{html.escape(label)} · {len(text):,} chars'
            f'<span class="preview">{preview}</span></summary>{body}</details>')


MODEL_ITEMS = {"function_call", "custom_tool_call", "reasoning", "web_search_call", "local_shell_call"}


def added_from(messages: Any) -> int:
    """Index of the first item this request added: everything after the model's last turn (the user's
    new message, or the tool results it is answering). Agents resend the whole history every request."""

    if not isinstance(messages, list):
        return 0
    messages = list(messages)
    for i in range(len(messages) - 1, -1, -1):
        item = messages[i]
        if isinstance(item, dict) and (item.get("type") in MODEL_ITEMS or item.get("role") == "assistant"):
            return i + 1
    # First turn: the trailing user items (instructions and tool lists before them are not news).
    # Claude Code may end with a system item (its environment and tools) after the user's message.
    i = len(messages)
    while i > 0 and isinstance(messages[i - 1], dict) and messages[i - 1].get("role") == "system":
        i -= 1
    end = i
    while i > 0 and isinstance(messages[i - 1], dict) and messages[i - 1].get("role") == "user":
        i -= 1
    return i if i < end else 0


def _render_messages(messages: Any, start: int = 0) -> str:
    """Every item; those from ``start`` on (added by this request) are highlighted, earlier ones dimmed."""

    return "".join(
        _block(label, text, cls="added" if i >= start else "old")
        for i, (label, text) in enumerate(message_blocks(messages))
    )


def _last_user_text(messages: Any) -> str:
    """One-line label for a request: the last user message's text."""

    for item in reversed(messages if isinstance(messages, list) else []):
        if isinstance(item, dict) and item.get("role") == "user":
            content = item.get("content")
            if isinstance(content, list):  # skip Claude Code's system reminders: label with what was typed
                content = " ".join(str(c.get("text", "")) for c in content if isinstance(c, dict)
                                   and not str(c.get("text", "")).lstrip().startswith("<system-reminder>"))
            return " ".join(str(content or "").split())
    return ""


def _tokens_text(r: dict[str, Any]) -> str:
    """``32,949 in (31,744 cached, est.) / 222 out tokens``."""

    cached = r.get("cached_tokens")
    note = (f" ({cached:,} cached{', est.' if r.get('cached_tokens_estimated') else ''})" if cached else "")
    return f"{r.get('input_tokens'):,} in{note} / {r.get('output_tokens') or 0:,} out tokens"


def _short(text: str, n: int = 70) -> str:
    return text if len(text) <= n else text[: n - 1] + "…"


EMPTY = ("<p>No matching requests in project <b>{project}</b>. Each trace project keeps its own traces: "
         "earlier ones stay in the project that was active when they ran; pick it in the Project box. "
         "A request shows up a few seconds after it finishes.</p>")


def local_time(stamp: Any, with_year: bool = True) -> str:
    """A Weave UTC timestamp in this machine's time zone (the gateway runs where its user is)."""

    from datetime import datetime, timezone

    text = str(stamp or "")
    try:
        when = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return text[:19].replace("T", " ")
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return when.astimezone().strftime("%Y-%m-%d %H:%M:%S" if with_year else "%m-%d %H:%M:%S")


def content_html(r: dict[str, Any]) -> str:
    """The prompt and response of a request row that has its content."""

    raw = r.get("input")
    if isinstance(raw, list):
        raw = list(raw)  # Weave hands back a WeaveList, which can't be sliced
    request = _pretty(raw) if raw is not None else "(content not logged)"
    items = len(raw) if isinstance(raw, list) else 1
    start = added_from(raw)
    added = message_blocks(raw[start:] if isinstance(raw, list) else raw) if raw is not None else []
    # The prompt and response are shown in full; the rest of the request (Codex sends its whole
    # system prompt and history) is one click away, with long items collapsed again inside it.
    return (
        f'<h3>Added in this request · {len(added)} item(s)</h3>'
        + ("".join(_block(label, text, open_=True, cls="added") for label, text in added)
           or "<p class=meta>(content not logged)</p>")
        + (f'<details class="request"><summary>Full request · {items} item(s), {items - len(added)} repeated '
           f'from earlier turns · {len(request):,} chars</summary>'
           f'{_render_messages(raw, start)}'
           f'<details class="raw"><summary>raw JSON</summary><pre>{html.escape(request)}</pre></details></details>'
           if raw is not None else "")
        + f'<h3>Response</h3>{_block("assistant", response_text(r.get("output", "(content not logged)")), open_=True)}'
    )


# Loads a lazy card's content from the server that rendered the page, nearest the screen first.
LAZY_SCRIPT = """<script>
(() => {
  const key = (() => { try { return localStorage.getItem("llmgateway_key") || ""; } catch (e) { return ""; } })();
  const load = async (el) => {
    const params = new URLSearchParams({project: el.dataset.project, id: el.dataset.id});
    try {
      const r = await fetch("/v1/admin/trace?" + params, key ? {headers: {Authorization: "Bearer " + key}} : {});
      el.innerHTML = r.ok ? await r.text() : "<p class=meta>could not load the content (error " + r.status + ")</p>";
    } catch (err) { el.innerHTML = "<p class=meta>could not load the content</p>"; }
  };
  const seen = new IntersectionObserver((entries) => entries.forEach((e) => {
    if (e.isIntersecting) { seen.unobserve(e.target); load(e.target); }
  }), {rootMargin: "600px"});
  document.querySelectorAll(".lazy").forEach((el) => seen.observe(el));
})();
</script>"""


def render(project: str, rows: list[dict]) -> str:
    title = "all projects" if project == "*" else project
    billed = [r for r in rows if r.get("status", "succeeded") == "succeeded" and not r.get("cache_hit")]
    total = sum(float(r.get("cost") or 0.0) for r in billed)
    api_total = sum(float(r.get("api_cost") or 0.0) for r in billed if not r.get("cost"))
    cards, menu = [], []
    for n, r in enumerate(rows):
        ok = r.get("status") == "succeeded"
        atts = r.get("attempts") or ([r] if r.get("legacy") else [])
        cost = r.get("cost")
        cost_text = format_cost(cost, r.get("api_cost")) if cost is not None else "no cost"
        label = r.get("name") or _short(_last_user_text(r.get("input")), 48) or r.get("requested_model") or "request"
        started_at = str(r.get("started_at") or "")
        shown = f'<time datetime="{html.escape(started_at)}">{html.escape(local_time(started_at, False))}</time>'
        where = f' <span class="proj">{html.escape(r["project"])}</span>' if r.get("project") else ""
        menu.append(
            f'<li class="{"ok" if ok else "bad"}"><a href="#r{n}"><b>{shown}</b>{where} '
            f'{html.escape(str(r.get("requested_model") or ""))}<br><span>{html.escape(label)} · {cost_text}</span></a></li>'
        )
        meta = " · ".join(str(x) for x in (
            f"profile {(r.get('tags') or {}).get('profile')}" if (r.get('tags') or {}).get('profile') else None,
            r.get("requested_model"), f"{r.get('route')}/{r.get('provider')}" if r.get("route") else None,
            f"incoming :{(r.get('tags') or {}).get('incoming_port')}" if (r.get('tags') or {}).get('incoming_port') else None,
            f"source :{(r.get('tags') or {}).get('source_port')}" if (r.get('tags') or {}).get('source_port') else None,
            _tokens_text(r) if r.get("input_tokens") is not None else None,
            f"{r['duration_ms']:.0f} ms total" if r.get("duration_ms") is not None else None,
            "cache hit" if r.get("cache_hit") else None, f"{len(atts)} attempt(s)",
        ) if x not in (None, ""))
        link = f' <a href="{html.escape(r["url"])}">open in Weave</a>' if r.get("url") else ""
        if r.get("lazy"):  # content is loaded when the card scrolls into view (see LAZY_SCRIPT)
            body = (f'<div class="lazy" data-project="{html.escape(str(r.get("project") or project))}" '
                    f'data-id="{html.escape(str(r["id"]))}"><p class=meta>loading the request and response…</p></div>')
        else:
            body = content_html(r)
        cards.append(
            f'<section id="r{n}" class="{"ok" if ok else "bad"}"><h2>{html.escape(local_time(started_at))}{where} '
            f'<span class="cost">{cost_text}</span>{link}</h2>'
            f'<p class="meta">{html.escape(meta)}</p>'
            f'<ul class="att">{"".join(_attempt_line(a) for a in atts)}</ul>{body}</section>'
        )
    return (
        "<!doctype html><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<title>llmswitchboard traces</title><style>"
        "html{scroll-behavior:smooth;scroll-padding-top:1em}"
        "body{font:14px system-ui;margin:0;display:flex;align-items:flex-start}"
        "nav{position:sticky;top:0;flex:0 0 300px;height:100vh;overflow:auto;box-sizing:border-box;padding:1em;"
        "background:#fafafa;border-right:1px solid #ddd}"
        "nav h1{font-size:16px;margin:0}nav p{color:#555;margin:.3em 0 1em}nav ul{list-style:none;margin:0;padding:0}"
        "nav li{border-left:4px solid #2a2;margin:0 0 .4em}nav li.bad{border-left-color:#c33}"
        "nav a{display:block;padding:.35em .6em;color:inherit;text-decoration:none;border-radius:0 4px 4px 0}"
        "nav a:hover{background:#e8f0fe}nav span{color:#555;font-size:12px}"
        "main{flex:1;min-width:0;max-width:1000px;padding:0 1.5em}"
        "section{border:1px solid #ccc;border-left:6px solid #2a2;border-radius:6px;padding:0 1em 1em;margin:1em 0}"
        "section.bad{border-left-color:#c33}section:target{box-shadow:0 0 0 3px #8ab4f8}"
        ".proj{font:600 11px system-ui;color:#1a73e8;background:#e8f0fe;border-radius:3px;padding:0 .35em;margin-left:.3em}"
        "h2{font-size:15px}.cost{float:right;font-weight:600}ul.att{padding-left:1.2em}"
        "li.ok{color:#171}li.bad{color:#a22}summary{cursor:pointer;font-weight:600;margin:.8em 0 .4em}"
        ".msg{border:1px solid #e0e0e0;border-radius:6px;margin:.5em 0;background:#fff}"
        ".msg .role{font:600 11px system-ui;text-transform:uppercase;letter-spacing:.04em;color:#555;"
        "background:#f1f3f4;padding:.3em .7em;border-radius:6px 6px 0 0}"
        ".msg .text{white-space:pre-wrap;overflow-wrap:anywhere;padding:.6em .8em;font:14px/1.55 system-ui}"
        ".msg.code .text{font:12.5px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace}"
        "details.msg>summary{margin:0;list-style:none}details.msg>summary::-webkit-details-marker{display:none}"
        "details.msg>summary::before{content:'\\25B8  '}details.msg[open]>summary::before{content:'\\25BE  '}"
        "details.msg:not([open])>summary{border-radius:6px}"
        ".preview{display:block;font:400 12px system-ui;text-transform:none;letter-spacing:0;color:#777;"
        "white-space:nowrap;overflow:hidden;text-overflow:ellipsis;margin-top:.2em}"
        "details.msg[open] .preview{display:none}"
        "details.request{margin:.4em 0 .2em}h3{font-size:13px;margin:1em 0 .3em;color:#333}"
        ".msg.added{box-shadow:0 0 0 2px #fbbc04;background:#fffbea}.msg.added .role{background:#fdf0c2;color:#7a5900}"
        ".msg.old{opacity:.6}.msg.old:hover,.msg.old[open]{opacity:1}"
        ".msg.user{border-left:4px solid #1a73e8}.msg.assistant{border-left:4px solid #188038}"
        ".msg.developer,.msg.system{border-left:4px solid #999;background:#fafafa}.msg.tool,.msg.tools{border-left:4px solid #e37400}"
        "details.raw{margin-left:1em}"
        ".meta{color:#555}pre{background:#f6f6f6;padding:.7em;white-space:pre-wrap;overflow-wrap:anywhere;"
        "font:12px/1.45 ui-monospace,SFMono-Regular,Menlo,monospace}"
        "@media(max-width:800px){body{display:block}nav{position:static;height:auto;max-height:40vh}}"
        "</style>"
        f'<nav data-project="{html.escape(title)}"><h1>{html.escape(title)}</h1>'
        f"<p>{len(rows)} requests · total {format_cost(total, api_total)}</p>"
        f"<ul>{''.join(menu)}</ul></nav><main>{''.join(cards) or EMPTY.format(project=html.escape(title))}</main>"
        + (LAZY_SCRIPT if any(r.get("lazy") for r in rows) else "")
    )


class ProjectReaders:
    """Read-only Weave clients for any project, sharing one live client's connection and entity.

    Not ``weave.init`` per project: in a gateway that would move its own logging to the project being browsed.
    ``live`` returns the current live client (a gateway's changes when its trace project is switched).
    """

    LIST_EVERY = 300  # seconds between listings of the W&B entity's projects

    def __init__(self, live) -> None:
        self.live = live
        self.readers: dict[str, Any] = {}
        self.listed: dict[str, Any] = {"at": 0.0, "names": []}
        from collections import OrderedDict
        import threading

        self.cache: OrderedDict[tuple[str, str], str] = OrderedDict()  # (project, id) -> content HTML
        self.lock = threading.Lock()

    CACHE_SIZE = 64  # finished calls never change, so their rendered content can be kept

    def content(self, project: str, call_id: str) -> str | None:
        """The prompt and response of one request as HTML (cached), or None if there is no such call."""

        key = (project, call_id)
        with self.lock:
            if key in self.cache:
                self.cache.move_to_end(key)
                return self.cache[key]
        row = fetch_call(self.reader(project), call_id)
        if row is None:
            return None
        page = content_html(row)
        with self.lock:
            self.cache[key] = page
            while len(self.cache) > self.CACHE_SIZE:
                self.cache.popitem(last=False)
        return page

    def reader(self, project: str) -> Any:
        live = self.live()
        if getattr(live, "project", None) == project:
            return live
        if project not in self.readers:
            from weave.trace.weave_client import WeaveClient

            self.readers[project] = WeaveClient(live.entity, project, live.server, ensure_project_exists=False)
        return self.readers[project]

    def entity_projects(self) -> list[str]:
        """Every project of the live client's W&B entity (best effort, cached)."""

        import logging
        import time

        entity = getattr(self.live(), "entity", None)
        if entity and time.monotonic() - self.listed["at"] > self.LIST_EVERY:
            try:
                import wandb

                self.listed["names"] = [p.name for p in wandb.Api().projects(entity=entity)]
                self.listed["at"] = time.monotonic()
            except Exception:  # noqa: BLE001 - discovery is best effort; known projects still work
                logging.getLogger(__name__).warning("could not list W&B projects", exc_info=True)
        return list(self.listed["names"])


def search(readers: ProjectReaders, query, known: list[str]) -> tuple[str, list[dict]]:
    """Run a trace search from request ``query`` parameters; returns (project shown, rows).

    With a ``project`` parameter only that project is read; otherwise every project in ``known`` and in the
    W&B entity, merged newest first, each row carrying its ``project``. Raises ``ValueError`` on a bad query.
    """

    import logging
    from concurrent.futures import ThreadPoolExecutor

    from llmswitchboard.tracing import normalize_project

    keep = matcher(query.get("q") or None, query.get("model") or None, query.get("status") or None,
                   query.get("since") or None, float(query["min_cost"]) if query.get("min_cost") else None,
                   query.get("incoming_port") or None, query.get("source_port") or None,
                   query.get("profile") or None)
    limit, scan = int(query.get("limit") or 20), int(query.get("scan") or 3000)
    requested = (query.get("project") or "").strip()
    if requested:
        project = normalize_project(requested)
        return project, fetch_calls(project, None, limit, keep, scan, readers.reader(project), content=False)

    names = sorted({n for n in [*known, *readers.entity_projects()] if n})

    def fetch_one(name: str) -> list[dict]:
        try:
            return [{**row, "project": name}
                    for row in fetch_calls(name, None, limit, keep, scan, readers.reader(name), content=False)]
        except Exception:  # noqa: BLE001 - a project without Weave data must not sink the search
            logging.getLogger(__name__).warning("trace search skipped project %s", name, exc_info=True)
            return []

    with ThreadPoolExecutor(max_workers=8) as pool:
        merged = [row for found in pool.map(fetch_one, names) for row in found]
    merged.sort(key=lambda row: row.get("started_at") or "", reverse=True)
    return "*", merged[:limit]


_CALL_ID = __import__("re").compile(r"[0-9A-Za-z-]{1,64}")


def detail(readers: ProjectReaders, query) -> str | None:
    """``/v1/admin/trace?project=…&id=…``: one request's content as HTML. Raises ValueError on a bad query."""

    from llmswitchboard.tracing import normalize_project

    project = normalize_project(query.get("project") or "")
    call_id = query.get("id") or ""
    if not _CALL_ID.fullmatch(call_id):
        raise ValueError("bad call id")
    return readers.content(project, call_id)
