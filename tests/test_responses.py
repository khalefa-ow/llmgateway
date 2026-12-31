import json
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel, ConfigDict

from llmswitchboard.cache import ResponseCache
from llmswitchboard.catalog import Offer
from llmswitchboard.client import LLMClient
from llmswitchboard.responses import create_app
from llmswitchboard.selector import RankedOffer
from llmswitchboard.tracing import Tracer


class Payload(BaseModel):
    model_config = ConfigDict(extra="allow")


class FakeWeave:
    """A Weave client over fixed calls: word search, id and parent filters, and light columns like Weave's."""

    def __init__(self, project, calls):
        self.project, self.calls, self.full_fetches = project, calls, 0

    def get_calls(self, filter=None, query=None, columns=None, limit=None, **_):
        found = list(self.calls)
        if filter and "call_ids" in filter:
            found = [c for c in found if c.id in filter["call_ids"]]
        if filter and "parent_ids" in filter:
            found = [c for c in found if c.parent_id in filter["parent_ids"]]
        if query:
            expr = query["$expr"]
            groups = expr["$and"] if "$and" in expr else [expr]
            terms = [g["$or"][0]["$contains"]["substr"]["$literal"] for g in groups]
            found = [c for c in found if all(t in json.dumps(c.inputs).lower() for t in terms)]
        if columns is None:
            self.full_fetches += 1
            return found[:limit]
        light = []
        for c in found:  # light columns: no prompt
            light.append(SimpleNamespace(**{**vars(c), "inputs": {k: v for k, v in c.inputs.items() if k != "input"}}))
        return light[:limit]


def weave_call(i, text, profile=None, t0=None, parent=None):
    from datetime import datetime, timedelta

    t0 = t0 or datetime(2026, 12, 21, 4, 0, 0)
    tags = {"profile": profile} if profile else {}
    return SimpleNamespace(
        id=i, parent_id=parent, op_name="llmgateway.call" if parent else "llmgateway.request", started_at=t0,
        ended_at=t0 + timedelta(seconds=1), display_name="", ui_url=None,
        inputs={"requested_model": "luna", "input": text, "tags": tags},
        output={"status": "succeeded", "cost": 0.1, "requested_model": None})


@pytest.fixture
def gateway(monkeypatch, tmp_path):
    offer = Offer("direct", "openai", "gpt-test", "openai/gpt-test", "test", 1, 2, "TEST_KEY")
    def rank(model, **kw):
        snapshot = replace(offer, model_id="gpt-test-2025-08-07", litellm_model="openai/gpt-test-2025-08-07")
        return [RankedOffer(snapshot, 0), RankedOffer(offer, 1), RankedOffer(offer, 2)]

    selector = SimpleNamespace(rank=rank)
    cache = ResponseCache(tmp_path / "cache.db")
    tracer = Tracer(project_files={"local": tmp_path / "l.json", "global": tmp_path / "g.json"})
    client = LLMClient(selector=selector, cache=cache, tracer=tracer)
    fake = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "litellm", fake)
    app = create_app(client, None, "test")
    with TestClient(app, headers={"Authorization": "Bearer test"}) as http:
        yield http, fake, client.tracer.records
    cache.close()


def test_access_and_validation(gateway):
    http, _, _ = gateway
    assert http.get("/v1/models", headers={"Authorization": ""}).status_code == 401
    assert http.post("/v1/responses", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert http.get("/v1/models").json()["data"] == []
    for model in (None, "", " ", 42, "sub/bad/name", "other"):
        assert http.post("/v1/responses", json={"model": model, "input": "hi"}).status_code == 400
    for extra in ({"previous_response_id": "r"}, {"input": 1}, {"store": True},
                  {"stream": "yes"}, {"background": True}, {"tools": [{"type": "mcp"}]}):
        assert http.post("/v1/responses", json={"model": "gpt-test", "input": "hi", **extra}).status_code == 400


@pytest.mark.parametrize("provider", ["openai", "chatgpt"])
def test_subscription_and_tool_output(gateway, provider):
    http, fake, records = gateway
    calls = []

    def respond(**kwargs):
        calls.append(kwargs)
        return Payload(id="r", output=[{"type": "message"}])

    fake.responses = respond
    items = [{"type": "function_call_output", "call_id": "a", "output": "ok"}]
    body = {"model": f"sub/{provider}/gpt-test", "input": items, "api_base": "ignored", "api_key": "ignored"}
    assert http.post("/v1/responses", json=body).json()["id"] == "r"
    assert calls == [{"model": "chatgpt/gpt-test", "input": items, "store": False}]
    assert len(records) == 1 and records[0].model == body["model"]
    assert http.post("/v1/responses", json={"model": "gpt-test", "input": items}).status_code == 200
    assert calls[1]["model"] == "openai/gpt-test"
    assert records[1].model == "gpt-test" and not records[1].cache_hit


def test_trace_tags_from_headers_and_body(gateway):
    http, fake, records = gateway
    fake.responses = lambda **kw: Payload(id="r", output=[])
    headers = {"X-Trace-Name": "codex", "X-Trace-Task": "header", "X-Trace-": "ignored"}
    body = {"model": "gpt-test", "input": "hi", "trace": {"task": "body", "n": 1}}
    assert http.post("/v1/responses", json=body, headers=headers).status_code == 200
    tags = records[0].tags
    assert {k: tags[k] for k in ("name", "task", "n")} == {"name": "codex", "task": "body", "n": "1"}
    assert tags["incoming_port"] and tags["source_port"] and "profile" not in tags


def test_stream_fallback_tools_cache_usage(gateway):
    http, fake, records = gateway
    calls = []
    item = {"type": "function_call", "call_id": "a", "name": "read", "arguments": "{}"}

    def respond(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise RuntimeError("unavailable")
        yield Payload(type="response.output_item.done", item=item)
        yield Payload(type="response.completed", response=Payload(
            id="r", output=[item], usage=Payload(input_tokens=3, output_tokens=2)))

    fake.responses = respond
    body = {"model": "gpt-test", "input": "hi", "stream": True,
            "tools": [{"type": "function", "name": "read"}]}
    first = http.post("/v1/responses", json=body)
    assert first.headers["content-type"].startswith("text/event-stream")
    events = [json.loads(line[6:]) for line in first.text.splitlines() if line.startswith("data: ")]
    assert events[0]["item"] == item
    assert events[1]["type"] == "response.completed"
    assert http.post("/v1/responses", json=body).text == first.text
    assert [call["model"] for call in calls] == ["openai/gpt-test"] * 2
    assert len(calls) == 2 and calls[1]["tools"] == body["tools"]
    assert records[1].priced_cost == 7 and records[2].cache_hit


def test_partial_stream_never_retries_or_caches(gateway):
    http, fake, records = gateway

    def respond(**kwargs):
        yield Payload(type="response.created")
        raise RuntimeError("secret")

    fake.responses = respond
    for _ in range(2):
        response = http.post("/v1/responses", json={"model": "gpt-test", "input": "hi", "stream": True})
        assert "event: error" in response.text and "secret" not in response.text
    assert len(records) == 2 and all(r.status == "failed" for r in records)


def test_optional_allowlist():
    app = create_app(LLMClient(), ["allowed"], "test")
    with TestClient(app, headers={"Authorization": "Bearer test"}) as http:
        assert http.get("/v1/models").json()["data"][0]["id"] == "allowed"
        assert http.post("/v1/responses", json={"model": "other", "input": "hi"}).status_code == 404


def test_admin_project_endpoint(gateway):
    http, _, _ = gateway
    assert http.get("/v1/admin/project").json() == {"project": None, "default": None, "profile": None,
                                                     "profiles": [], "scopes": ["global", "local"], "recent": []}
    assert http.put("/v1/admin/project", json={"project": 5}).status_code == 400
    assert http.put("/v1/admin/project", json={"project": "a/b"}).status_code == 400
    assert http.put("/v1/admin/project", json={"project": "x", "scope": "nope"}).status_code == 400
    put = lambda body: http.put("/v1/admin/project", json=body).json()
    assert put({"project": "compiling LLM"}) == {"project": "compiling LLM", "scope": "global"}
    assert put({"project": "mine", "scope": "local"})["project"] == "mine"
    assert http.get("/v1/admin/project").json()["project"] == "mine"  # local overrides global
    assert put({"project": None, "scope": "local"})["project"] == "compiling LLM"
    assert put({"project": None})["project"] is None


def test_admin_traces_search(tmp_path):
    live = FakeWeave("proj", [weave_call("a", "explain kv cache"), weave_call("b", "time in egypt"),
                              weave_call("a1", "explain kv cache", parent="a")])
    weave = SimpleNamespace(client=live, begin_request=None, _default=("proj", None))

    def app_with(*sinks):
        tracer = Tracer(*sinks, project_files={"local": tmp_path / "l.json"})
        return TestClient(create_app(LLMClient(selector=None, tracer=tracer), None, "k"),
                          headers={"Authorization": "Bearer k"})

    assert app_with().get("/v1/admin/traces").status_code == 404  # no Weave sink
    http = app_with(weave)
    body = http.get("/v1/admin/traces", params={"q": "KV cache"}).json()
    assert (body["project"], body["count"], body["traces"][0]["id"]) == ("*", 1, "a")  # all projects
    assert body["traces"][0]["project"] == "proj"
    assert http.get("/v1/admin/traces", params={"q": "nothing"}).json()["count"] == 0
    assert http.get("/v1/admin/traces", params={"since": "bogus"}).status_code == 400
    # Another project is read through its own client; the active one reuses the live client.
    assert http.get("/v1/admin/traces", params={"project": "proj"}).json()["count"] == 2
    assert http.get("/v1/admin/traces", params={"project": "a/b"}).status_code == 400
    empty = http.get("/v1/admin/traces", params={"format": "html", "q": "nothing"}).text
    assert 'data-project="all projects"' in empty and "No matching requests" in empty
    (tmp_path / "tray.json").write_text('{"recent": ["tata", "proj"]}', encoding="utf-8")
    listing = http.get("/v1/admin/project").json()
    assert listing["default"] == "proj" and listing["recent"] == ["tata", "proj"]
    page = http.get("/v1/admin/traces", params={"format": "html", "q": "egypt"})
    # The list carries no prompt (it is never downloaded for it); each card loads its own on view.
    assert 'data-id="b"' in page.text and 'data-id="a"' not in page.text and "time in egypt" not in page.text
    assert "/v1/admin/trace?" in page.text and live.full_fetches == 0
    body = http.get("/v1/admin/traces", params={"q": "explain"}).json()["traces"][0]
    assert [a["id"] for a in body["attempts"]] == ["a1"] and body["lazy"] and "input" not in body
    assert body["requested_model"] == "luna"  # a None from light output columns must not hide the input's
    assert http.get("/v1/admin/traces", params={"model": "LUN"}).json()["count"] == 2
    content = http.get("/v1/admin/trace", params={"project": "proj", "id": "b"})
    assert content.status_code == 200 and "time in egypt" in content.text and live.full_fetches == 1
    assert http.get("/v1/admin/trace", params={"project": "proj", "id": "b"}).text == content.text
    assert live.full_fetches == 1  # cached
    assert http.get("/v1/admin/trace", params={"project": "proj", "id": "zz"}).status_code == 404
    assert http.get("/v1/admin/trace", params={"project": "proj", "id": "x/../y"}).status_code == 400


def test_trace_search_page_is_served_without_key(gateway):
    http, _, _ = gateway
    for path in ("/", "/traces"):
        page = http.get(path, headers={"Authorization": ""})
        assert page.status_code == 200 and "/v1/admin/traces" in page.text
    assert http.get("/v1/admin/traces", headers={"Authorization": ""}).status_code == 401
    assert http.post("/traces", headers={"Authorization": ""}).status_code == 401


def test_local_callers_need_no_key(tmp_path):
    tracer = Tracer(project_files={"local": tmp_path / "l.json"})
    app = create_app(LLMClient(selector=None, tracer=tracer), ["m"], "k")
    local = TestClient(app, client=("127.0.0.1", 50000))
    remote = TestClient(app, client=("192.168.1.20", 50000))
    assert local.get("/v1/models").status_code == 200  # no Authorization header
    assert remote.get("/v1/models").status_code == 401
    assert remote.get("/v1/models", headers={"Authorization": "Bearer k"}).status_code == 200

    keyless = create_app(LLMClient(selector=None, tracer=tracer), ["m"], None)
    assert TestClient(keyless, client=("::1", 50000)).get("/v1/models").status_code == 200
    assert TestClient(keyless, client=("10.0.0.5", 50000)).get("/v1/models").status_code == 401
    strict = create_app(LLMClient(selector=None, tracer=tracer), ["m"], "k", local_without_key=False)
    assert TestClient(strict, client=("127.0.0.1", 50000)).get("/v1/models").status_code == 401
    with pytest.raises(ValueError):
        create_app(LLMClient(selector=None, tracer=tracer), None, None, local_without_key=False)


def test_profile_tags_requests_and_lists_every_profile(tmp_path, monkeypatch):
    from llmswitchboard.traceview import matcher

    state = tmp_path / "tray.json"
    state.write_text('{"recent": ["old"], "profiles": {"a": {"project": "pa"}, "b": {"project": "pb"}}}',
                     encoding="utf-8")
    monkeypatch.setenv("LLMSWITCHBOARD_TRAY_STATE", str(state))
    offer = Offer("direct", "openai", "gpt-test", "openai/gpt-test", "test", 1, 2, "TEST_KEY")
    tracer = Tracer(project_files={"local": tmp_path / "l.json"})
    client = LLMClient(selector=SimpleNamespace(rank=lambda model, **kw: [RankedOffer(offer, 0)]), tracer=tracer)
    fake = SimpleNamespace(responses=lambda **kw: Payload(id="r", output=[]))
    monkeypatch.setitem(sys.modules, "litellm", fake)
    http = TestClient(create_app(client, None, "k", profile="a"), headers={"Authorization": "Bearer k"})
    assert http.post("/v1/responses", json={"model": "gpt-test", "input": "hi",
                                            "trace": {"profile": "spoofed"}}).status_code == 200
    assert tracer.records[0].tags["profile"] == "a"  # set by the gateway, not the caller
    listing = http.get("/v1/admin/project").json()
    assert listing["profile"] == "a" and listing["profiles"] == ["a", "b"]
    assert listing["recent"] == ["pa", "pb", "old"]  # the trace search covers every profile's project
    keep = matcher(profile="B")
    assert keep({"tags": {"profile": "b"}}) and not keep({"tags": {"profile": "a"}}) and not keep({})


def test_search_service_covers_every_profile(tmp_path):
    from datetime import datetime, timedelta

    from llmswitchboard.search import create_search_app

    (tmp_path / "llmswitchboard.yaml").write_text("trace:\n  weave:\n    project: pa\n", encoding="utf-8")
    (tmp_path / "llmswitchboard2.yaml").write_text("trace:\n  weave:\n    project: pb\n", encoding="utf-8")
    (tmp_path / "gateway-data").mkdir()
    (tmp_path / "gateway-data" / "tray.json").write_text(
        '{"profiles": {"llmswitchboard2": {"project": "picked"}}, "recent": ["old"]}', encoding="utf-8")
    opened = []

    def open_client(project, entity):
        opened.append(project)
        return FakeWeave(project, [weave_call("a", "hi", "llmswitchboard"), weave_call("b", "hi", "llmswitchboard2")])

    assert TestClient(create_search_app(tmp_path, None, open_client)).get("/v1/admin/project").status_code == 401
    http = TestClient(create_search_app(tmp_path, "k", open_client), headers={"Authorization": "Bearer k"})
    assert "/v1/admin/traces" in http.get("/traces").text
    listing = http.get("/v1/admin/project").json()
    assert listing["profiles"] == ["llmswitchboard", "llmswitchboard2"]
    assert listing["recent"] == ["picked", "pa", "pb", "old"]
    body = http.get("/v1/admin/traces", params={"profile": "llmswitchboard2"}).json()
    assert opened == ["picked"] and body["project"] == "*", body
    assert [r["id"] for r in body["traces"]] == ["b"] and body["traces"][0]["project"] == "picked"
    assert http.get("/v1/admin/traces", params={"since": "bogus"}).status_code == 400
    assert "hi" in http.get("/v1/admin/trace", params={"project": "picked", "id": "b"}).text
    failing = TestClient(create_search_app(tmp_path, "k", lambda p, e: (_ for _ in ()).throw(RuntimeError("no key"))),
                         headers={"Authorization": "Bearer k"})
    assert failing.get("/v1/admin/traces").status_code == 502


def anthropic_upstream(seen, status=200, stream=True):
    """A fake api.anthropic.com: records each request and answers with a short streamed or JSON reply."""
    import httpx

    events = [
        {"type": "message_start", "message": {"id": "msg_1", "type": "message", "role": "assistant", "content": [],
                                              "model": "claude-test", "usage": {"input_tokens": 10,
                                              "cache_read_input_tokens": 2000, "cache_creation_input_tokens": 5}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hello"}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": " there"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "content_block_start", "index": 1, "content_block": {"type": "tool_use", "id": "t1", "name": "Bash", "input": {}}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": "{\"command\": "}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": "\"ls\"}"}},
        {"type": "content_block_stop", "index": 1},
        {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 7}},
        {"type": "message_stop"},
    ]

    def handle(request):
        seen.append(request)
        if status != 200:
            return httpx.Response(status, json={"type": "error", "error": {"type": "authentication_error"}},
                                  headers={"x-should-retry": "false"})
        if request.url.path.endswith("count_tokens"):
            return httpx.Response(200, json={"input_tokens": 42})
        if not stream:
            return httpx.Response(200, json={"id": "msg_2", "content": [{"type": "text", "text": "Hi"}],
                                             "usage": {"input_tokens": 3, "output_tokens": 1}})
        sse = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)
        return httpx.Response(200, content=sse.encode(), headers={"content-type": "text/event-stream",
                                                                  "request-id": "req_9"})

    return httpx.Client(transport=httpx.MockTransport(handle))


def claude_gateway(tmp_path, upstream, key="test"):
    priced = Offer("direct", "anthropic", "claude-test", "anthropic/claude-test", "claude-test", 3e-6, 15e-6,
                   "ANTHROPIC_API_KEY", cache_read_cost_per_token=3e-7)
    selector = SimpleNamespace(rank=lambda model, **kw: [RankedOffer(priced, 0)])
    tracer = Tracer(project_files={"local": tmp_path / "l.json"})
    client = LLMClient(selector=selector, tracer=tracer)
    return create_app(client, None, key, profile="work", upstream_http=upstream), tracer.records


def test_claude_code_messages_pass_through_and_trace(tmp_path):
    seen = []
    app, records = claude_gateway(tmp_path, anthropic_upstream(seen))
    body = {"model": "claude-test", "stream": True, "system": "be brief",
            "messages": [{"role": "user", "content": "hi"}]}
    headers = {"x-llmswitchboard-key": "test", "authorization": "Bearer sk-ant-oat-secret",
               "anthropic-version": "2023-06-01", "anthropic-beta": "oauth-2025-04-20",
               "user-agent": "claude-cli/2.1.0 (external, cli)", "x-trace-session": "abc"}
    with TestClient(app) as http:
        reply = http.post("/v1/messages?beta=true", json=body, headers=headers)
    assert reply.status_code == 200 and reply.headers["content-type"].startswith("text/event-stream")
    assert '"text": " there"' in reply.text and "message_stop" in reply.text  # the stream, unchanged
    sent = seen[0]
    assert str(sent.url) == "https://api.anthropic.com/v1/messages?beta=true"
    assert sent.headers["authorization"] == "Bearer sk-ant-oat-secret"  # the caller's own login
    assert sent.headers["anthropic-beta"] == "oauth-2025-04-20"
    assert "x-llmswitchboard-key" not in sent.headers and "x-trace-session" not in sent.headers
    assert json.loads(sent.content) == body
    (record,) = records
    assert record.status == "succeeded" and record.provider == "anthropic"
    assert (record.input_tokens, record.output_tokens, record.cached_tokens) == (2015, 7, 2000)
    assert record.priced_cost == 0.0 and record.api_cost > 0  # subscription: free, API price shown
    assert record.tags["profile"] == "work" and record.tags["name"] == "claude-code"
    assert record.tags["session"] == "abc" and record.tags["api"] == "messages"
    assert record.provider_request_id == "msg_1"


def test_claude_code_messages_errors_and_relays(tmp_path):
    seen = []
    app, records = claude_gateway(tmp_path, anthropic_upstream(seen, status=401))
    headers = {"x-llmswitchboard-key": "test", "x-api-key": "sk-ant-api", "anthropic-version": "2023-06-01"}
    body = {"model": "claude-test", "messages": [{"role": "user", "content": "hi"}]}
    with TestClient(app) as http:
        assert http.post("/v1/messages", json=body, headers={"anthropic-version": "1"}).status_code == 401
        reply = http.post("/v1/messages", json=body, headers=headers)
        assert reply.status_code == 401 and reply.headers["x-should-retry"] == "false"  # Claude Code re-logs in
        assert reply.json()["error"]["type"] == "authentication_error"
        assert records[-1].status == "failed"
        assert http.post("/v1/messages", json={"messages": []}, headers=headers).status_code == 400

    seen = []
    app, records = claude_gateway(tmp_path, anthropic_upstream(seen, stream=False))
    with TestClient(app) as http:
        reply = http.post("/v1/messages", json=body, headers=headers)
        assert reply.json()["content"][0]["text"] == "Hi"
        assert records[-1].priced_cost > 0  # x-api-key: API billing
        assert http.post("/v1/messages/count_tokens", json=body, headers=headers).json() == {"input_tokens": 42}
        assert http.get("/v1/models", headers={"x-llmswitchboard-key": "test"}).json()["data"] == []  # gateway's own
        http.get("/v1/models", headers=headers)
        assert seen[-1].url.path == "/v1/models"
        assert http.get("/nothing", headers={"x-llmswitchboard-key": "test"}).status_code == 404
        assert http.get("/nothing", headers={"x-llmgateway-key": "test"}).status_code == 404  # the old name
    assert len(records) == 1  # relays are not traced


def test_anthropic_reply_renders_in_trace_view():
    from llmswitchboard.traceview import content_html

    page = content_html({
        "input": [{"role": "system", "content": "be brief"},
                  {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "a.txt"}]}],
        "output": json.dumps({"content": [{"type": "text", "text": "Hello"},
                                          {"type": "tool_use", "name": "Bash", "input": {"command": "ls"}}]}),
    })
    assert "[tool output]" in page and "a.txt" in page
    assert "Hello" in page and "[tool call] Bash" in page


def test_local_traces_keep_each_request_apart(tmp_path):
    """One gateway process makes many requests; each is its own entry, with its own prompt and reply."""
    from llmswitchboard.tracing import SQLiteTraceSink
    from llmswitchboard.traceview import LocalTraceReader

    db = tmp_path / "traces.sqlite"
    priced = Offer("direct", "anthropic", "claude-test", "anthropic/claude-test", "claude-test", 3e-6, 15e-6,
                   "ANTHROPIC_API_KEY")
    client = LLMClient(selector=SimpleNamespace(rank=lambda model, **kw: [RankedOffer(priced, 0)]),
                       tracer=Tracer(SQLiteTraceSink(db)))
    app = create_app(client, None, "test", upstream_http=anthropic_upstream([], stream=False))
    headers = {"x-llmswitchboard-key": "test", "authorization": "Bearer sk-ant-oat", "anthropic-version": "1"}
    claude_code = [{"role": "system", "content": "be brief"},
                   {"role": "user", "content": [{"type": "text", "text": "<system-reminder>skills</system-reminder>"},
                                                {"type": "text", "text": "hi2"}]},
                   {"role": "system", "content": [{"type": "tool_addition", "tool": {"type": "custom",
                                                                                     "definition": {"name": "Bash"}}}]}]
    with TestClient(app) as http:
        for messages in ([{"role": "user", "content": "quota"}], claude_code[1:]):
            http.post("/v1/messages", headers=headers,
                      json={"model": "claude-test", "system": "be brief", "messages": messages})
    reader = LocalTraceReader(db)
    rows = reader.rows()
    assert len(rows) == 2 and all(len(r["attempts"]) == 1 for r in rows)
    newest, oldest = rows
    assert oldest["input"][-1]["content"] == "quota"
    page = reader.content(newest["id"])
    assert "[tool available] Bash" in page and '"type": "tool_addition"' not in page.split("raw JSON")[0]
    added = page.split('<details class="request">')[0]
    assert "hi2" in added and "be brief" not in added  # the typed message, not the system prompt

    from llmswitchboard.traceview import _last_user_text
    assert _last_user_text(claude_code) == "hi2"


def test_local_traces_read_files_written_before_request_ids(tmp_path):
    import sqlite3

    from llmswitchboard.traceview import LocalTraceReader

    db = tmp_path / "old.sqlite"
    with sqlite3.connect(db) as c:
        c.execute("CREATE TABLE traces (id TEXT PRIMARY KEY, run_id TEXT, timestamp TEXT, requested_model TEXT,"
                  " status TEXT, cache_hit INTEGER, cached_tokens_estimated INTEGER, tags TEXT, input TEXT, output TEXT)")
        for i, text in enumerate(["first", "second"]):
            c.execute("INSERT INTO traces VALUES (?, 'same-run', ?, 'm', 'succeeded', 0, 0, '{}', ?, 'ok')",
                      (f"a{i}", f"2026-12-2{i}", json.dumps([{"role": "user", "content": text}])))
    reader = LocalTraceReader(db)
    assert [r["input"][0]["content"] for r in reader.rows()] == ["second", "first"]
    assert "first" in reader.content("a0") and "second" not in reader.content("a0")


@pytest.mark.parametrize("providers, login, allowed", [
    (None, "subscription", True),
    (("sub/openai",), "subscription", False),
    (("sub/openai",), "api", False),
    (("sub/anthropic",), "subscription", True),
    (("sub/anthropic",), "api", False),
    (("sub",), "subscription", True),
    (("anthropic",), "api", True),
    (("anthropic",), "subscription", False),
])
def test_claude_code_follows_profile_policy(tmp_path, providers, login, allowed):
    seen = []
    headers = {"x-llmswitchboard-key": "test", "anthropic-version": "1",
               **({"authorization": "Bearer sk-ant-oat"} if login == "subscription" else {"x-api-key": "sk-ant-api"})}
    client = LLMClient(selector=SimpleNamespace(rank=lambda model, **kw: [], policy=SimpleNamespace(providers=providers)),
                       tracer=Tracer())
    app = create_app(client, None, "test", upstream_http=anthropic_upstream(seen, stream=False))
    with TestClient(app) as http:
        reply = http.post("/v1/messages", headers=headers,
                          json={"model": "claude-test", "messages": [{"role": "user", "content": "hi"}]})
    if allowed:
        assert reply.status_code == 200 and len(seen) == 1
    else:
        assert reply.status_code == 403 and not seen  # never reaches Anthropic
        assert reply.json()["error"]["type"] == "permission_error"
        assert "policy.providers" in reply.json()["error"]["message"]


class FakeTranscription:
    def __init__(self, text):
        self.text = text
        self._hidden_params = {"response_cost": 0.0006}

    def model_dump(self):
        return {"text": self.text, "duration": 6.0, "_hidden": 1}


def audio_gateway(tmp_path, providers=None, models=None):
    selector = SimpleNamespace(rank=lambda model, **kw: [], policy=SimpleNamespace(providers=providers))
    tracer = Tracer(project_files={"local": tmp_path / "l.json"})
    tracer.wants_text = True
    client = LLMClient(selector=selector, tracer=tracer)
    return create_app(client, models, "test", profile="work"), tracer.records


AUTH = {"authorization": "Bearer test"}


def test_audio_transcription_calls_litellm_and_traces(tmp_path, monkeypatch):
    import litellm

    calls = []

    def transcription(**kw):
        calls.append(kw)
        return FakeTranscription("hello world")

    monkeypatch.setattr(litellm, "transcription", transcription)
    app, records = audio_gateway(tmp_path, providers=("sub/openai", "openai"))
    with TestClient(app) as http:
        reply = http.post("/v1/audio/transcriptions", headers={**AUTH, "x-trace-name": "notes"},
                          data={"model": "whisper-1", "language": "en", "temperature": "0"},
                          files={"file": ("memo.mp3", b"ID3fakeaudio", "audio/mpeg")})
        verbose = http.post("/v1/audio/transcriptions", headers=AUTH,
                            data={"model": "whisper-1", "response_format": "verbose_json"},
                            files={"file": ("memo.mp3", b"x", "audio/mpeg")})
        text = http.post("/v1/audio/transcriptions", headers=AUTH,
                         data={"model": "whisper-1", "response_format": "text"},
                         files={"file": ("memo.mp3", b"x", "audio/mpeg")})
    assert reply.status_code == 200 and reply.json() == {"text": "hello world"}
    assert calls[0]["model"] == "whisper-1" and calls[0]["file"] == ("memo.mp3", b"ID3fakeaudio", "audio/mpeg")
    assert calls[0]["language"] == "en" and calls[0]["temperature"] == 0.0
    assert verbose.json() == {"text": "hello world", "duration": 6.0}
    assert text.text == "hello world" and text.headers["content-type"].startswith("text/plain")
    record = records[0]
    assert record.status == "succeeded" and record.provider == "openai" and record.reported_cost == 0.0006
    assert record.tags["api"] == "audio.transcriptions" and record.tags["name"] == "notes"
    assert record.tags["profile"] == "work"
    assert "memo.mp3" in record._text[0][0]["content"] and record._text[1] == "hello world"


def test_audio_speech_returns_audio_and_traces(tmp_path, monkeypatch):
    import litellm

    calls = []

    def speech(**kw):
        calls.append(kw)
        return SimpleNamespace(content=b"RIFFwav", _hidden_params={"response_cost": 0.00015})

    monkeypatch.setattr(litellm, "speech", speech)
    app, records = audio_gateway(tmp_path)
    with TestClient(app) as http:
        reply = http.post("/v1/audio/speech", headers=AUTH, json={
            "model": "tts-1", "input": "Hello there", "voice": "alloy", "response_format": "wav", "speed": 1.2})
    assert reply.status_code == 200 and reply.content == b"RIFFwav"
    assert reply.headers["content-type"] == "audio/wav"
    assert calls == [{"model": "tts-1", "input": "Hello there", "voice": "alloy", "response_format": "wav",
                      "speed": 1.2}]
    record = records[0]
    assert record.tags["api"] == "audio.speech" and record.reported_cost == 0.00015
    assert record._text[0][-1]["content"] == "Hello there" and record._text[1].startswith("[audio] wav")


def test_audio_requests_are_checked_before_calling_the_provider(tmp_path, monkeypatch):
    import litellm

    def never(**kw):
        raise AssertionError("provider called")

    monkeypatch.setattr(litellm, "transcription", never)
    monkeypatch.setattr(litellm, "speech", never)
    upload = {"file": ("a.mp3", b"x", "audio/mpeg")}
    app, _ = audio_gateway(tmp_path, providers=("sub/openai",))  # no paid openai: refused
    with TestClient(app) as http:
        refused = http.post("/v1/audio/speech", headers=AUTH, json={"model": "tts-1", "input": "hi", "voice": "alloy"})
        groq = http.post("/v1/audio/transcriptions", headers=AUTH, data={"model": "groq/whisper-large-v3"}, files=upload)
        no_file = http.post("/v1/audio/transcriptions", headers=AUTH, data={"model": "whisper-1"})
        no_text = http.post("/v1/audio/speech", headers=AUTH, json={"model": "tts-1", "voice": "alloy"})
        bad_fmt = http.post("/v1/audio/speech", headers=AUTH,
                            json={"model": "tts-1", "input": "hi", "voice": "alloy", "response_format": "ogg"})
        no_key = http.post("/v1/audio/speech", json={"model": "tts-1", "input": "hi", "voice": "alloy"})
    assert refused.status_code == 403 and "add openai to policy.providers" in refused.json()["error"]["message"]
    assert groq.status_code == 403 and "groq" in groq.json()["error"]["message"]
    assert no_file.status_code == 400 and no_text.status_code == 400 and bad_fmt.status_code == 400
    assert no_key.status_code == 401
    app, _ = audio_gateway(tmp_path, models=["whisper-1"])  # serve --model allowlist
    with TestClient(app) as http:
        assert http.post("/v1/audio/speech", headers=AUTH,
                         json={"model": "tts-1", "input": "hi", "voice": "alloy"}).status_code == 404


def test_audio_provider_errors_reach_the_caller(tmp_path, monkeypatch):
    import litellm

    class BadRequest(Exception):
        status_code = 400
        message = "Invalid file format."

    def transcription(**kw):
        raise BadRequest()

    def speech(**kw):
        raise ConnectionError("down")

    monkeypatch.setattr(litellm, "transcription", transcription)
    monkeypatch.setattr(litellm, "speech", speech)
    app, records = audio_gateway(tmp_path)
    with TestClient(app) as http:
        bad = http.post("/v1/audio/transcriptions", headers=AUTH, data={"model": "whisper-1"},
                        files={"file": ("a.txt", b"not audio", "text/plain")})
        down = http.post("/v1/audio/speech", headers=AUTH, json={"model": "tts-1", "input": "hi", "voice": "alloy"})
    assert bad.status_code == 400 and bad.json()["error"]["message"] == "Invalid file format."
    assert down.status_code == 502
    assert [r.status for r in records] == ["failed", "failed"]

def test_local_whisper_transcribes_free_under_any_policy(tmp_path, monkeypatch):
    from llmswitchboard import audio

    seen = []

    class FakeWhisper:
        def transcribe(self, samples, **kw):
            seen.append(kw)
            segs = [SimpleNamespace(start=0.0, end=1.5, text=" Hello", words=None),
                    SimpleNamespace(start=1.5, end=3.25, text=" world.", words=None)]
            return iter(segs), SimpleNamespace(language="en", duration=3.3)

    monkeypatch.setattr(audio, "local_sizes", lambda: ["tiny", "small"])
    monkeypatch.setattr(audio, "local_model", lambda size: seen.append(size) or FakeWhisper())
    monkeypatch.setattr(audio, "decode", lambda data: [0.0])
    app, records = audio_gateway(tmp_path, providers=("sub/openai",))  # no paid provider listed: still allowed
    upload = {"file": ("memo.wav", b"RIFF", "audio/wav")}
    with TestClient(app) as http:
        plain = http.post("/v1/audio/transcriptions", headers=AUTH,
                          data={"model": "local/whisper-small", "language": "en", "prompt": "names: Ada"}, files=upload)
        srt = http.post("/v1/audio/transcriptions", headers=AUTH,
                        data={"model": "local/whisper-small", "response_format": "srt"}, files=upload)
        vtt = http.post("/v1/audio/transcriptions", headers=AUTH,
                        data={"model": "local/whisper-small", "response_format": "vtt"}, files=upload)
        unknown = http.post("/v1/audio/transcriptions", headers=AUTH,
                            data={"model": "local/whisper-huge"}, files=upload)
        speech = http.post("/v1/audio/speech", headers=AUTH,
                           json={"model": "local/whisper-small", "input": "hi", "voice": "alloy"})
    assert plain.status_code == 200 and plain.json() == {"text": "Hello world."}
    assert seen[0] == "small" and seen[1]["language"] == "en" and seen[1]["initial_prompt"] == "names: Ada"
    assert srt.text == "1\n00:00:00,000 --> 00:00:01,500\nHello\n\n2\n00:00:01,500 --> 00:00:03,250\nworld.\n"
    assert vtt.text.startswith("WEBVTT\n\n00:00:00.000 --> 00:00:01.500\nHello\n")
    assert unknown.status_code == 400 and "tiny, small" in unknown.json()["error"]["message"]
    assert speech.status_code == 400
    assert records[0].provider == "local" and records[0].reported_cost == 0.0 and records[0].status == "succeeded"


def test_local_whisper_rejects_files_that_are_not_audio(tmp_path, monkeypatch):
    pytest.importorskip("av")
    pytest.importorskip("numpy")
    from llmswitchboard import audio

    monkeypatch.setattr(audio, "local_sizes", lambda: ["tiny"])
    monkeypatch.setattr(audio, "local_model", lambda size: SimpleNamespace())
    app, _ = audio_gateway(tmp_path)
    with TestClient(app) as http:
        reply = http.post("/v1/audio/transcriptions", headers=AUTH, data={"model": "local/whisper-tiny"},
                          files={"file": ("x.wav", b"not audio at all", "audio/wav")})
    assert reply.status_code == 400 and reply.json()["error"]["message"] == "Could not decode the audio file"