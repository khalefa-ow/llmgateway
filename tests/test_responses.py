import json
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel, ConfigDict

from llmgateway.cache import ResponseCache
from llmgateway.catalog import Offer
from llmgateway.client import LLMClient
from llmgateway.responses import create_app
from llmgateway.selector import RankedOffer
from llmgateway.tracing import Tracer


class Payload(BaseModel):
    model_config = ConfigDict(extra="allow")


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
    assert records[0].tags == {"name": "codex", "task": "body", "n": "1"}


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
    assert http.get("/v1/admin/project").json() == {"project": None, "scopes": ["global", "local"]}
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
    from datetime import datetime, timedelta

    t0 = datetime(2026, 12, 21, 4, 0, 0)
    call = lambda i, text: SimpleNamespace(
        id=i, parent_id=None, op_name="llmgateway.request", started_at=t0, ended_at=t0 + timedelta(seconds=1),
        display_name="", ui_url=None, inputs={"requested_model": "luna", "input": text},
        output={"status": "succeeded", "cost": 0.1})
    weave = SimpleNamespace(client=SimpleNamespace(
        get_calls=lambda **kw: [call("a", "explain kv cache"), call("b", "time in egypt")]),
        begin_request=None, _default=("proj", None))

    def app_with(*sinks):
        tracer = Tracer(*sinks, project_files={"local": tmp_path / "l.json"})
        return TestClient(create_app(LLMClient(selector=None, tracer=tracer), None, "k"),
                          headers={"Authorization": "Bearer k"})

    assert app_with().get("/v1/admin/traces").status_code == 404  # no Weave sink
    http = app_with(weave)
    body = http.get("/v1/admin/traces", params={"q": "KV cache"}).json()
    assert (body["project"], body["count"], body["traces"][0]["id"]) == ("proj", 1, "a")
    assert http.get("/v1/admin/traces", params={"q": "nothing"}).json()["count"] == 0
    assert http.get("/v1/admin/traces", params={"since": "bogus"}).status_code == 400
    page = http.get("/v1/admin/traces", params={"format": "html", "q": "egypt"})
    assert "time in egypt" in page.text and "explain kv" not in page.text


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
