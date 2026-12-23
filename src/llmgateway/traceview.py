"""Render llmgateway traces stored in W&B Weave as one HTML page: request, response, cost, attempts."""

from __future__ import annotations

import html
import json
from typing import Any


def _flat(call: Any) -> dict[str, Any]:
    """Inputs and output of a call merged into one dict (older calls nested them under ``fields``)."""

    inputs = dict(call.inputs or {})
    inputs = dict(inputs.get("fields") or inputs)
    output = call.output
    output = dict(output) if hasattr(output, "keys") else {}
    return {**inputs, **output}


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


def matcher(search: str | None = None, model: str | None = None, status: str | None = None,
            since: str | None = None, min_cost: float | None = None):
    """Predicate over a request row; ``None`` when no filter is set. Search is a case-insensitive
    substring of the request, response, model and name (all terms must appear)."""

    if not any(v is not None for v in (search, model, status, since, min_cost)):
        return None
    cutoff = parse_since(since).isoformat() if since else None
    terms = (search or "").lower().split()

    def keep(row: dict) -> bool:
        if model and model.lower() not in str(row.get("requested_model") or "").lower():
            return False
        if status and str(row.get("status") or "").lower() != status.lower():
            return False
        if min_cost is not None and float(row.get("cost") or 0.0) < min_cost:
            return False
        if cutoff and str(row.get("started_at") or "").replace(" ", "T") < cutoff[:19]:
            return False
        if terms:
            hay = " ".join(_pretty(row.get(k, "")) for k in ("input", "output", "requested_model", "name")).lower()
            return all(t in hay for t in terms)
        return True

    return keep


def fetch_calls(project: str, entity: str | None = None, limit: int = 20, keep=None, scan: int = 3000,
                client: Any = None) -> list[dict]:
    """Newest-first requests (one trace each) with their ``attempts``; also lists pre-trace flat calls.

    ``keep`` filters requests; ``scan`` is how many recent calls to look through when it is set.
    ``client`` is an already-open Weave client (a running gateway passes its own)."""

    if client is None:
        import weave

        client = weave.init(f"{entity}/{project}" if entity else project,
                            settings={"implicitly_patch_integrations": False})
    # Two passes: Weave sorts metadata-only rows fast but takes ~45 s to sort rows that carry full
    # prompts (Codex sends ~100 KB each), while fetching full calls by id is quick. So list the window
    # light, then load content only for the calls that are shown (or searched), newest first.
    sort = [{"field": "started_at", "direction": "desc"}]
    window = list(client.get_calls(sort_by=sort, limit=scan if keep else max(200, limit * 60), columns=LIGHT_COLUMNS))
    candidates, children = [], {}
    for call in window:
        op = str(call.op_name)
        if REQUEST_OP in op:
            candidates.append((call.id, False))
        elif ATTEMPT_OP in op:
            if call.parent_id:
                children.setdefault(call.parent_id, []).append(call.id)
            else:  # logged before traces existed: a lone span with everything in it
                candidates.append((call.id, True))

    requests: list[dict] = []
    for start in range(0, len(candidates), BATCH):
        if len(requests) >= limit:
            break
        batch = candidates[start:start + BATCH] if keep else candidates[start:start + limit - len(requests)]
        full = _by_id(client, [cid for cid, _ in batch])
        for cid, legacy in batch:
            row = full.get(cid)
            if row is not None and len(requests) < limit and (keep is None or keep(row)):
                requests.append({**row, "legacy": True} if legacy else row)
    attempt_ids = [aid for r in requests for aid in children.get(r["id"], [])]
    attempts = _by_id(client, attempt_ids)
    for request in requests:
        rows = [attempts[a] for a in children.get(request["id"], []) if a in attempts]
        request["attempts"] = sorted(rows, key=lambda r: r["started_at"])
    requests.sort(key=lambda r: r["started_at"], reverse=True)
    return requests[:limit]


LIGHT_COLUMNS = ["op_name", "started_at", "ended_at", "parent_id", "display_name"]
BATCH = 50


def _by_id(client: Any, ids: list[str]) -> dict[str, dict]:
    """Full rows for these call ids, fetched in batches (fast: no sort over full rows)."""

    rows: dict[str, dict] = {}
    for start in range(0, len(ids), BATCH):
        chunk = ids[start:start + BATCH]
        wanted = set(chunk)
        for call in client.get_calls(filter={"call_ids": chunk}, limit=len(chunk)):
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
    return _pretty(output)


def _attempt_line(a: dict[str, Any]) -> str:
    cost = a.get("cost")
    bits = [f"#{a.get('attempt')}", f"{a.get('route')}/{a.get('provider')}", a.get("status"),
            f"{(a.get('duration_ms') or a.get('latency_ms') or 0):.0f} ms",
            "$%.6f" % cost if cost is not None else "no cost", "cache hit" if a.get("cache_hit") else None,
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
            if part.get("text") is not None:
                parts.append(str(part["text"]))
            elif part.get("type") in {"input_image", "image_url"}:
                parts.append("[image]")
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


def _render_messages(messages: Any) -> str:
    return "".join(
        f'<div class="msg {html.escape(label.split(" ")[0])}"><div class="role">{html.escape(label)}</div>'
        f'<div class="text">{html.escape(text)}</div></div>'
        for label, text in message_blocks(messages)
    )


def _last_user_text(messages: Any) -> str:
    """One-line label for a request: the last user message's text."""

    for item in reversed(messages if isinstance(messages, list) else []):
        if isinstance(item, dict) and item.get("role") == "user":
            content = item.get("content")
            if isinstance(content, list):
                content = " ".join(str(c.get("text", "")) for c in content if isinstance(c, dict))
            return " ".join(str(content or "").split())
    return ""


def _short(text: str, n: int = 70) -> str:
    return text if len(text) <= n else text[: n - 1] + "…"


def render(project: str, rows: list[dict]) -> str:
    total = sum(float(r.get("cost") or 0.0) for r in rows if r.get("status", "succeeded") == "succeeded"
                and not r.get("cache_hit"))
    cards, menu = [], []
    for n, r in enumerate(rows):
        ok = r.get("status") == "succeeded"
        atts = r.get("attempts") or ([r] if r.get("legacy") else [])
        cost = r.get("cost")
        cost_text = "$%.6f" % cost if cost is not None else "no cost"
        label = r.get("name") or _short(_last_user_text(r.get("input")), 48) or r.get("requested_model") or "request"
        when = r["started_at"][5:19].replace("T", " ")
        menu.append(
            f'<li class="{"ok" if ok else "bad"}"><a href="#r{n}"><b>{html.escape(when)}</b> '
            f'{html.escape(str(r.get("requested_model") or ""))}<br><span>{html.escape(label)} · {cost_text}</span></a></li>'
        )
        meta = " · ".join(str(x) for x in (
            r.get("requested_model"), f"{r.get('route')}/{r.get('provider')}" if r.get("route") else None,
            f"{r.get('input_tokens')} in / {r.get('output_tokens')} out tokens" if r.get("input_tokens") is not None else None,
            f"{r['duration_ms']:.0f} ms total" if r.get("duration_ms") is not None else None,
            "cache hit" if r.get("cache_hit") else None, f"{len(atts)} attempt(s)",
        ) if x not in (None, ""))
        link = f' <a href="{html.escape(r["url"])}">open in Weave</a>' if r.get("url") else ""
        raw = r.get("input")
        request = _pretty(raw) if raw is not None else "(content not logged)"
        # Requests can be huge (Codex sends its whole system prompt): collapsed, with the user's text as the label.
        summary = html.escape(_short(_last_user_text(r.get("input")), 110) or "show request")
        cards.append(
            f'<section id="r{n}" class="{"ok" if ok else "bad"}"><h2>{html.escape(r["started_at"])} '
            f'<span class="cost">{cost_text}</span>{link}</h2>'
            f'<p class="meta">{html.escape(meta)}</p>'
            f'<ul class="att">{"".join(_attempt_line(a) for a in atts)}</ul>'
            f'<details><summary>Request: {summary} <small>({len(request):,} chars)</small></summary>'
            f'{_render_messages(raw) if raw is not None else "<p>(content not logged)</p>"}'
            f'<details class="raw"><summary>raw JSON</summary><pre>{html.escape(request)}</pre></details></details>'
            f'<h3>Response</h3><div class="msg assistant"><div class="text">'
            f'{html.escape(response_text(r.get("output", "(content not logged)")))}</div></div></section>'
        )
    return (
        "<!doctype html><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<title>llmgateway traces</title><style>"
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
        "h2{font-size:15px}.cost{float:right;font-weight:600}ul.att{padding-left:1.2em}"
        "li.ok{color:#171}li.bad{color:#a22}summary{cursor:pointer;font-weight:600;margin:.8em 0 .4em}"
        ".msg{border:1px solid #e0e0e0;border-radius:6px;margin:.5em 0;background:#fff}"
        ".msg .role{font:600 11px system-ui;text-transform:uppercase;letter-spacing:.04em;color:#555;"
        "background:#f1f3f4;padding:.3em .7em;border-radius:6px 6px 0 0}"
        ".msg .text{white-space:pre-wrap;padding:.6em .8em;max-height:50vh;overflow:auto;"
        "font:13px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace}"
        ".msg.user{border-left:4px solid #1a73e8}.msg.assistant{border-left:4px solid #188038}"
        ".msg.developer,.msg.system{border-left:4px solid #999;background:#fafafa}.msg.tool,.msg.tools{border-left:4px solid #e37400}"
        "details.raw{margin-left:1em}"
        ".meta{color:#555}pre{background:#f6f6f6;padding:.7em;overflow:auto;white-space:pre-wrap;max-height:60vh}"
        "@media(max-width:800px){body{display:block}nav{position:static;height:auto;max-height:40vh}}"
        "</style>"
        f"<nav><h1>{html.escape(project)}</h1><p>{len(rows)} requests · total ${total:.6f}</p>"
        f"<ul>{''.join(menu)}</ul></nav><main>{''.join(cards)}</main>"
    )
