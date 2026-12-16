import json
import sys
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel, ConfigDict

from llmgateway.cache import ResponseCache
from llmgateway.catalog import Offer
from llmgateway.client import LLMClient
from llmgateway.responses import create_app
from llmgateway.selector import RankedOffer


class Payload(BaseModel):
    model_config = ConfigDict(extra="allow")


@pytest.fixture
def gateway(monkeypatch, tmp_path):
    offer = Offer("direct", "openai", "gpt-test", "openai/gpt-test", "test", 1, 2, "TEST_KEY")
    selector = SimpleNamespace(rank=lambda model, **kw: [RankedOffer(offer, 1)] * 2)
    cache = ResponseCache(tmp_path / "cache.db")
    client = LLMClient(selector=selector, cache=cache)
    fake = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "litellm", fake)
    app = create_app(client, ["gpt-test", "sub/openai/gpt-test"], "test")
    with TestClient(app, headers={"Authorization": "Bearer test"}) as http:
        yield http, fake, client.tracer.records
    cache.close()


def test_access_and_validation(gateway):
    http, _, _ = gateway
    assert http.get("/v1/models", headers={"Authorization": ""}).status_code == 401
    assert http.post("/v1/responses", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert http.get("/v1/models").json()["data"][0]["id"] == "gpt-test"
    assert http.post("/v1/responses", json={"model": "other"}).status_code == 404
    for extra in ({"previous_response_id": "r"}, {"input": 1}, {"store": True},
                  {"stream": "yes"}, {"background": True}, {"tools": [{"type": "mcp"}]}):
        assert http.post("/v1/responses", json={"model": "gpt-test", "input": "hi", **extra}).status_code == 400


def test_subscription_and_tool_output(gateway):
    http, fake, records = gateway
    calls = []

    def respond(**kwargs):
        calls.append(kwargs)
        return Payload(id="r", output=[{"type": "message"}])

    fake.responses = respond
    items = [{"type": "function_call_output", "call_id": "a", "output": "ok"}]
    body = {"model": "sub/openai/gpt-test", "input": items, "api_base": "ignored", "api_key": "ignored"}
    assert http.post("/v1/responses", json=body).json()["id"] == "r"
    assert calls == [{"model": "chatgpt/gpt-test", "input": items, "store": False}]
    assert len(records) == 1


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
