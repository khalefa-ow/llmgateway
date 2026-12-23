"""Stateless Responses API adapter for local Codex clients."""

import asyncio
import json
import logging
import secrets

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse

from llmgateway.client import LLMClient, TransportResult, parse_subscription
from llmgateway.selector import NoOfferError
from llmgateway.webui import PAGE

log = logging.getLogger("llmgateway.responses")

# Never forward arbitrary client kwargs to LiteLLM (credentials, base URL, etc.).
TRACE_HEADER = "x-trace-"  # header prefix for per-call trace tags; Starlette lowercases names
FIELDS = {
    "instructions", "tools", "tool_choice", "parallel_tool_calls", "reasoning",
    "text", "max_output_tokens", "temperature", "top_p", "include", "stream",
    "truncation", "prompt_cache_key", "service_tier",
}
TERMINAL = {"response.completed", "response.incomplete", "response.failed"}


def request_response(call, offer, messages, options, publish, transport):
    """Keep structured output and all stream events intact for cache replay."""
    response = call(model=offer.litellm_model, input=list(messages), store=False,
                    **options, **transport)
    if publish:
        events = []
        for event in response:
            data = event.model_dump_json()
            if event.type in TERMINAL:
                if event.type == "response.failed":
                    raise RuntimeError("Provider failed")
                response = event.response
                events.append(data)
                break
            if event.type == "error":
                raise RuntimeError("Provider stream error")
            events.append(data)
            publish(data)
        else:
            raise RuntimeError("Missing terminal event")
        content = json.dumps(events)
    else:
        if getattr(response, "status", None) == "failed":
            raise RuntimeError("Provider failed")
        content = response.model_dump_json()
    usage = getattr(response, "usage", None)
    hidden = getattr(response, "_hidden_params", None) or {}
    return TransportResult(
        content, getattr(usage, "input_tokens", None), getattr(usage, "output_tokens", None),
        hidden.get("response_cost"), getattr(response, "id", None),
    )


def error(message, status):
    return JSONResponse({"error": {"message": message, "type": "gateway_error"}}, status)


def frame(data):
    return f"event: {json.loads(data)['type']}\ndata: {data}\n\n"


async def stream(client, kwargs):
    loop = asyncio.get_running_loop()
    queue = asyncio.Queue()

    def publish(data):
        loop.call_soon_threadsafe(queue.put_nowait, data)

    async def run():
        try:
            result = await asyncio.to_thread(client.complete, **kwargs, _on_event=publish)
            events = json.loads(result.content)
            # The terminal event is held until tracing and cache writes finish.
            for data in events if result.cached else events[-1:]:
                await queue.put(data)
        except Exception as exc:
            if not isinstance(exc, NoOfferError):
                log.exception("streamed request for %s failed", kwargs.get("model"))
            message = "No eligible route" if isinstance(exc, NoOfferError) else "Gateway request failed"
            await queue.put(json.dumps({"type": "error", "code": "server_error", "message": message}))
        finally:
            await queue.put(None)

    task = asyncio.create_task(run())
    try:
        while (data := await queue.get()) is not None:
            yield frame(data)
    finally:
        task.cancel()


LOOPBACK = {"127.0.0.1", "::1", "localhost"}


def is_local(host: str | None) -> bool:
    return bool(host) and (host in LOOPBACK or host.startswith("127.") or host.startswith("::ffff:127."))


def create_app(client: LLMClient, models: list[str] | None, key: str | None, local_without_key: bool = True) -> FastAPI:
    """``key`` guards every data call; callers on this machine skip it when ``local_without_key`` is set.
    With no key at all only this machine may call."""

    if not key and not local_without_key:
        raise ValueError("Missing gateway key")
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def authenticate(request: Request, call_next):
        if request.method == "GET" and request.url.path in ("/", "/traces"):  # static page; data calls need the key
            return HTMLResponse(PAGE)
        if local_without_key and is_local(request.client.host if request.client else None):
            return await call_next(request)
        if not key or not secrets.compare_digest(request.headers.get("authorization", "").encode(),
                                                 f"Bearer {key}".encode()):
            return error("Invalid gateway key", 401)
        return await call_next(request)

    @app.get("/v1/models")
    def list_models():
        return {"object": "list", "data": [
            {"id": model, "object": "model", "created": 0, "owned_by": "llmgateway"}
            for model in models or []
        ]}

    @app.get("/v1/admin/project")
    def get_project():
        client.tracer.sync_project()
        return {"project": client.tracer.project, "scopes": sorted(client.tracer.project_files)}

    @app.put("/v1/admin/project")
    async def put_project(body: dict):
        """Send new traces to another W&B/Weave project; ``scope`` is global (default) or local (overrides global); ``{"project": null}`` clears that scope."""
        name, scope = body.get("project"), body.get("scope", "global")
        if (name is not None and not isinstance(name, str)) or not isinstance(scope, str):
            return error("Expected a project name or null, and scope global or local", 400)
        try:
            project = await asyncio.to_thread(client.tracer.set_project, name, scope)
        except ValueError as exc:
            return error(str(exc), 400)
        except Exception:
            return error("Could not switch project", 502)
        return {"project": project, "scope": scope}

    @app.get("/v1/admin/traces")
    async def search_traces(request: Request):
        """Search this gateway's traces: ``q``, ``model``, ``status``, ``since``, ``min_cost``, ``limit``,
        ``scan``; ``format=html`` returns the trace page instead of JSON."""
        from llmgateway.traceview import fetch_calls, matcher, render

        q = request.query_params
        sink = next((s for s in client.tracer.sinks if getattr(s, "client", None) is not None
                     and hasattr(s, "begin_request")), None)
        if sink is None:
            return error("Weave tracing is not enabled on this gateway", 404)
        try:
            keep = matcher(q.get("q"), q.get("model"), q.get("status"), q.get("since"),
                           float(q["min_cost"]) if q.get("min_cost") else None)
            limit, scan = int(q.get("limit", 20)), int(q.get("scan", 3000))
        except ValueError as exc:
            return error(f"Bad query: {exc}", 400)
        project = client.tracer.project or sink._default[0]
        rows = await asyncio.to_thread(fetch_calls, project, None, limit, keep, scan, sink.client)
        if q.get("format") == "html":
            return HTMLResponse(render(project, rows))
        return Response(json.dumps({"project": project, "count": len(rows), "traces": rows}, default=str),
                        media_type="application/json")

    @app.post("/v1/responses")
    async def respond(body: dict, request: Request):
        model = body.get("model")
        if not isinstance(model, str) or not model.strip() or model != model.strip():
            return error("Provide a non-empty model ID", 400)
        if models is not None and model not in models:
            return error("Model not enabled", 404)
        if body.get("previous_response_id") or body.get("conversation") or body.get("store"):
            return error("Supply full input history and store=false", 400)
        if body.get("background"):
            return error("Background processing is unsupported", 400)
        tools = body.get("tools") or []
        if not isinstance(tools, list) or any(
            not isinstance(tool, dict) or tool.get("type") == "mcp" for tool in tools
        ):
            return error("Expected a tool list without remote MCP servers", 400)
        messages = body.get("input")
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
            return error("Expected input text or a list of items", 400)
        if not isinstance(body.get("stream", False), bool):
            return error("Expected boolean stream", 400)
        trace = body.get("trace", {})
        if not isinstance(trace, dict) or any(
            not isinstance(k, str) or not isinstance(v, (str, int, float, bool))
            for k, v in trace.items()
        ):
            return error("trace must be an object with scalar values", 400)
        # Clients that cannot add body fields (e.g. Codex) tag calls with "X-Trace-<key>: <value>"
        # headers. Body values win over headers with the same key.
        trace = {
            **{k[len(TRACE_HEADER):]: v for k, v in request.headers.items()
               if k.startswith(TRACE_HEADER) and len(k) > len(TRACE_HEADER)},
            **trace,
        }
        options = {k: body[k] for k in FIELDS if body.get(k) is not None}
        try:
            _, name = parse_subscription(model)
        except ValueError:
            return error("Invalid subscription model", 400)
        # Catalog ranking groups aliases and dated snapshots. Only retry the requested ID.
        target = name.partition("@")[0]
        try:
            ranked = await asyncio.to_thread(client.quote, model)
        except NoOfferError:
            return error("No eligible route", 400)
        except Exception:
            log.exception("quote for %s failed", model)
            return error("Gateway request failed", 502)
        offers = [r.offer for r in ranked if target in {
            r.offer.model_id, r.offer.litellm_model, r.offer.model_id.rsplit("/", 1)[-1]
        }]
        if not offers:
            return error("No eligible route for the requested model", 400)
        kwargs = dict(model=model, messages=messages, offers=offers, tags={k: str(v) for k, v in trace.items()}, _responses=options)
        if options.get("stream"):
            return StreamingResponse(stream(client, kwargs), media_type="text/event-stream")
        try:
            result = await asyncio.to_thread(client.complete, **kwargs)
            return JSONResponse(json.loads(result.content))
        except NoOfferError:
            return error("No eligible route", 400)
        except Exception:
            log.exception("request for %s failed", model)
            return error("Gateway request failed", 502)

    return app
