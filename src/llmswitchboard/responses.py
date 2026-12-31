"""Stateless Responses API adapter for Codex, an Anthropic Messages pass-through for Claude Code,
and OpenAI-shaped audio endpoints (transcription and speech)."""

import asyncio
import json
import logging
import secrets
import threading
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse

from llmswitchboard import audio as audio_api
from llmswitchboard import legacy
from llmswitchboard import messages as messages_api
from llmswitchboard.client import LLMClient, TransportResult, parse_subscription
from llmswitchboard.selector import NoOfferError
from llmswitchboard.webui import PAGE

log = logging.getLogger("llmswitchboard.responses")

# Never forward arbitrary client kwargs to LiteLLM (credentials, base URL, etc.).
TRACE_HEADER = "x-trace-"  # header prefix for per-call trace tags; Starlette lowercases names
FIELDS = {
    "instructions", "tools", "tool_choice", "parallel_tool_calls", "reasoning",
    "text", "max_output_tokens", "temperature", "top_p", "include", "stream",
    "truncation", "prompt_cache_key", "service_tier",
}
TERMINAL = {"response.completed", "response.incomplete", "response.failed"}
KEY_HEADER = "x-llmswitchboard-key"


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
    details = getattr(usage, "input_tokens_details", None)
    if isinstance(details, dict):
        cached = details.get("cached_tokens")
    else:
        cached = getattr(details, "cached_tokens", None)
    return TransportResult(
        content, getattr(usage, "input_tokens", None), getattr(usage, "output_tokens", None),
        hidden.get("response_cost"), getattr(response, "id", None), cached,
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


def create_app(client: LLMClient, models: list[str] | None, key: str | None, local_without_key: bool = True,
               profile: str | None = None, upstream_http: Any = None) -> FastAPI:
    """``key`` guards every data call; callers on this machine skip it when ``local_without_key`` is set.
    With no key at all only this machine may call. ``profile`` (the tray's profile name) tags every request."""

    if not key and not local_without_key:
        raise ValueError("Missing gateway key")
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def authenticate(request: Request, call_next):
        if request.method == "GET" and request.url.path in ("/", "/traces"):  # static page; data calls need the key
            return HTMLResponse(PAGE)
        if local_without_key and is_local(request.client.host if request.client else None):
            return await call_next(request)
        # Claude Code's Authorization header carries its own Anthropic login, so it sends the gateway
        # key as "x-llmswitchboard-key" (ANTHROPIC_CUSTOM_HEADERS); other clients use Authorization.
        own = request.headers.get(KEY_HEADER) or request.headers.get(legacy.KEY_HEADER)
        supplied = f"Bearer {own}" if own else request.headers.get("authorization", "")
        if not key or not secrets.compare_digest(supplied.encode(), f"Bearer {key}".encode()):
            return error("Invalid gateway key", 401)
        return await call_next(request)

    @app.get("/v1/models")
    async def list_models(request: Request):
        if anthropic_request(request):  # Claude Code asks Anthropic which models it may use
            return await relay(request, "v1/models")
        return {"object": "list", "data": [
            {"id": model, "object": "model", "created": 0, "owned_by": "llmswitchboard"}
            for model in models or []
        ]}

    def weave_sink():
        return next((s for s in client.tracer.sinks if getattr(s, "client", None) is not None
                     and hasattr(s, "begin_request")), None)

    from llmswitchboard.traceview import ProjectReaders

    readers = ProjectReaders(lambda: weave_sink().client)

    def tray_state() -> dict:
        """The tray's shared state (every profile's project, recent picks), or {} outside the tray."""
        import os
        from pathlib import Path

        path = os.environ.get("LLMSWITCHBOARD_TRAY_STATE")
        local = client.tracer.project_files.get("local")
        file = Path(path) if path else (local.parent / "tray.json" if local is not None else None)
        try:
            data = json.loads(file.read_text(encoding="utf-8")) if file else {}
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def profiles() -> dict[str, str | None]:
        """Profile name -> the project it traces to, for every profile of the tray."""
        found = tray_state().get("profiles")
        return {name: (v.get("project") if isinstance(v, dict) else None)
                for name, v in (found.items() if isinstance(found, dict) else [])}

    def recent_projects() -> list[str]:
        """Projects the tray's profiles use, then the ones recently picked there."""
        recent = tray_state().get("recent")
        names = [*profiles().values(), *(recent if isinstance(recent, list) else [])]
        return list(dict.fromkeys(n for n in names if isinstance(n, str) and n))

    @app.get("/v1/admin/project")
    def get_project():
        client.tracer.sync_project()
        sink = weave_sink()
        default = sink._default[0] if sink is not None else None
        return {"project": client.tracer.project or default, "default": default, "profile": profile,
                "profiles": sorted(set(profiles()) | ({profile} if profile else set())),
                "scopes": sorted(client.tracer.project_files), "recent": recent_projects()}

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
        from llmswitchboard.traceview import render, search as trace_search

        q = request.query_params
        sink = weave_sink()
        if sink is None:
            return error("Weave tracing is not enabled on this gateway", 404)
        client.tracer.sync_project()  # follow a switch made from the tray or `llmswitchboard project`
        active = client.tracer.project or sink._default[0]
        try:
            project, rows = await asyncio.to_thread(
                trace_search, readers, q, [active, sink._default[0], *recent_projects()])
        except ValueError as exc:
            return error(f"Bad query: {exc}", 400)
        if q.get("format") == "html":
            return HTMLResponse(render(project, rows))
        return Response(json.dumps({"project": project, "count": len(rows), "traces": rows}, default=str),
                        media_type="application/json")

    @app.get("/v1/admin/trace")
    async def trace_content(request: Request):
        """One request's prompt and response (HTML), loaded by the trace page when it comes into view."""
        from llmswitchboard.traceview import detail

        try:
            page = await asyncio.to_thread(detail, readers, request.query_params)
        except ValueError as exc:
            return error(f"Bad query: {exc}", 400)
        except Exception:  # noqa: BLE001
            log.warning("could not load trace content", exc_info=True)
            return error("Could not load the trace", 502)
        return error("No such trace", 404) if page is None else HTMLResponse(page)

    def request_tags(request: Request, trace: dict) -> dict:
        # Clients that cannot add body fields (e.g. Codex, Claude Code) tag calls with
        # "X-Trace-<key>: <value>" headers. Body values win over headers with the same key.
        trace = {
            **{k[len(TRACE_HEADER):]: v for k, v in request.headers.items()
               if k.startswith(TRACE_HEADER) and len(k) > len(TRACE_HEADER)},
            **trace,
        }
        # Record the listener that accepted this request so traces from multiple gateway ports can
        # be combined and distinguished in the search view.
        incoming_port = request.url.port or (request.scope.get("server") or (None, None))[1]
        if incoming_port is not None:
            trace["incoming_port"] = str(incoming_port)
        source_port = request.client.port if request.client is not None else None
        if source_port is not None:
            trace["source_port"] = str(source_port)
        if profile:  # which tray profile served it: one search covers every profile
            trace["profile"] = profile
        return trace

    def anthropic_request(request: Request) -> bool:
        return "anthropic-version" in request.headers or "x-api-key" in request.headers

    async def relay(request: Request, path: str) -> Response:
        """Forward one call to Anthropic untraced (token counting, model lists and the like)."""
        url = f"{messages_api.upstream()}/{path}" + (f"?{request.url.query}" if request.url.query else "")
        headers = messages_api.forward_headers(request.headers, TRACE_HEADER)
        try:
            status, content, reply = await asyncio.to_thread(
                messages_api.forward, request.method, url, await request.body(), headers, upstream_http)
        except Exception:  # noqa: BLE001
            log.warning("could not reach Anthropic for %s", path, exc_info=True)
            return error("Could not reach Anthropic", 502)
        return Response(content, status, headers=reply)

    @app.post("/v1/messages")
    async def messages(request: Request):
        """Claude Code (ANTHROPIC_BASE_URL=this gateway): passed through to Anthropic, and traced."""
        raw = await request.body()
        try:
            body = json.loads(raw)
        except ValueError:
            return error("Expected a JSON body", 400)
        model = body.get("model") if isinstance(body, dict) else None
        if not isinstance(model, str) or not model.strip():
            return error("Provide a non-empty model ID", 400)
        if models is not None and model not in models:
            return error("Model not enabled", 404)
        tags = request_tags(request, {})
        tags["api"] = "messages"
        if request.headers.get("user-agent", "").startswith("claude-cli"):
            tags.setdefault("name", "claude-code")
        subscription = messages_api.is_subscription(request.headers)
        refused = messages_api.refusal(client, subscription)
        if refused:
            return JSONResponse(messages_api.anthropic_error(refused), 403)
        offer = await asyncio.to_thread(messages_api.route, client, model, subscription)

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()
        cancelled = threading.Event()

        def emit(*item):
            loop.call_soon_threadsafe(queue.put_nowait, item)

        transport = messages_api.PassThrough(
            f"{messages_api.upstream()}/v1/messages" + (f"?{request.url.query}" if request.url.query else ""),
            raw, messages_api.forward_headers(request.headers, TRACE_HEADER), emit, cancelled, upstream_http)

        def run():
            try:
                client.complete(model, messages_api.conversation(body), offers=[offer], use_cache=False,
                                tags={k: str(v) for k, v in tags.items()}, _transport=transport)
                emit("end")
            except messages_api.UpstreamError as exc:
                emit("error", exc.status, exc.body, exc.headers)
            except messages_api.Cancelled:
                emit("end")
            except Exception as exc:  # noqa: BLE001
                log.warning("Anthropic request for %s failed: %s", model, exc)
                emit("failed")

        worker = loop.run_in_executor(None, run)
        first = await queue.get()
        if first[0] == "error":
            _, status, content, reply = first
            return Response(content, status, headers=reply)
        if first[0] != "start":
            await worker
            return error("Could not reach Anthropic", 502)
        _, status, reply = first

        async def body_stream():
            try:
                while (item := await queue.get())[0] == "chunk":
                    yield item[1]
            finally:
                cancelled.set()  # Claude Code hung up (Esc): stop reading from Anthropic

        return StreamingResponse(body_stream(), status, headers=reply)

    @app.post("/v1/messages/count_tokens")
    async def count_tokens(request: Request):
        return await relay(request, "v1/messages/count_tokens")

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
        trace = request_tags(request, trace)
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

    def audio_route(model: Any, api: str, request: Request) -> tuple[Any, dict, Response | None]:
        """Checks shared by both audio endpoints: the model, the allowlist and the profile's policy."""
        if not isinstance(model, str) or not model.strip() or model != model.strip():
            return None, {}, error("Provide a non-empty model ID", 400)
        if models is not None and model not in models:
            return None, {}, error("Model not enabled", 404)
        try:
            provider = audio_api.provider_of(model)
        except audio_api.AudioError as exc:
            return None, {}, error(str(exc), exc.status)
        refused = audio_api.refusal(client, provider)
        if refused:
            return None, {}, error(refused, 403)
        tags = request_tags(request, {})
        tags["api"] = api
        return audio_api.route(model, provider), {k: str(v) for k, v in tags.items()}, None

    async def audio_call(model: str, prompt: list, offer: Any, tags: dict, transport: Any) -> Response | None:
        try:
            await asyncio.to_thread(client.complete, model, prompt, offers=[offer], use_cache=False,
                                    tags=tags, _transport=transport)
        except Exception as exc:  # noqa: BLE001
            status, message = audio_api.provider_status(exc)
            log.warning("audio request for %s failed: %s", model, type(exc).__name__)
            return error(message, status)
        return None

    @app.post("/v1/audio/transcriptions")
    async def transcribe(request: Request):
        """Speech to text, OpenAI's shape: multipart ``file`` and ``model``, optional ``language``,
        ``prompt``, ``response_format``, ``temperature``, ``timestamp_granularities[]``."""
        try:
            form = await request.form()
        except Exception:  # noqa: BLE001 - not multipart, or malformed
            return error("Expected multipart/form-data with a file and a model", 400)
        upload = form.get("file")
        if upload is None or isinstance(upload, str):
            return error("Attach the audio as the 'file' field", 400)
        offer, tags, refused = audio_route(form.get("model"), "audio.transcriptions", request)
        if refused:
            return refused
        data = await upload.read(audio_api.MAX_UPLOAD + 1)
        if len(data) > audio_api.MAX_UPLOAD:
            return error("Audio file is larger than 25 MB", 413)
        if not data:
            return error("The audio file is empty", 400)
        options: dict[str, Any] = {k: form[k] for k in ("language", "prompt", "response_format")
                                   if isinstance(form.get(k), str) and form[k]}
        fmt = options.get("response_format", "json")
        if fmt not in audio_api.TRANSCRIPTION_FORMATS:
            return error(f"response_format must be one of {sorted(audio_api.TRANSCRIPTION_FORMATS)}", 400)
        if form.get("temperature"):
            try:
                options["temperature"] = float(form["temperature"])
            except ValueError:
                return error("temperature must be a number", 400)
        granularities = [g for g in form.getlist("timestamp_granularities[]") if isinstance(g, str)]
        if granularities:
            options["timestamp_granularities"] = granularities
        filename = upload.filename or "audio"
        transport = audio_api.transcriber(offer.provider, filename, data, upload.content_type, options)
        prompt = audio_api.transcription_prompt(filename, len(data), options.get("prompt"))
        failed = await audio_call(form["model"], prompt, offer, tags, transport)
        if failed:
            return failed
        if fmt == "verbose_json" and isinstance(transport.reply, dict):
            return JSONResponse(transport.reply)
        if fmt in {"text", "srt", "vtt"}:
            return Response(transport.reply, media_type="text/plain")
        return JSONResponse({"text": transport.reply})

    @app.post("/v1/audio/speech")
    async def speak(body: dict, request: Request):
        """Text to speech, OpenAI's shape: JSON ``model``, ``input``, ``voice``, optional
        ``response_format`` (mp3, opus, aac, flac, wav, pcm), ``speed``, ``instructions``. Returns the audio."""
        text = body.get("input")
        if not isinstance(text, str) or not text.strip():
            return error("Provide the text to speak as 'input'", 400)
        if not isinstance(body.get("voice"), (str, dict)):
            return error("Provide a voice, e.g. \"alloy\"", 400)
        fmt = body.get("response_format") or "mp3"
        if fmt not in audio_api.SPEECH_FORMATS:
            return error(f"response_format must be one of {sorted(audio_api.SPEECH_FORMATS)}", 400)
        offer, tags, refused = audio_route(body.get("model"), "audio.speech", request)
        if refused:
            return refused
        if offer.provider == audio_api.LOCAL:
            return error("Local Whisper only transcribes; use a speech model such as tts-1", 400)
        options = {"voice": body["voice"], "response_format": fmt,
                   **{k: body[k] for k in ("speed", "instructions") if body.get(k) is not None}}
        transport = audio_api.Speak(text, options)
        failed = await audio_call(body["model"], audio_api.speech_prompt(text, body.get("instructions")),
                                  offer, tags, transport)
        return failed or Response(transport.audio, media_type=audio_api.SPEECH_FORMATS[fmt])

    # Anything else Claude Code calls on its base URL goes to Anthropic as is.
    @app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
    async def other(path: str, request: Request):
        if anthropic_request(request) or path.startswith("api/"):
            return await relay(request, path)
        return error("Not found", 404)

    return app
