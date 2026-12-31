"""Offline tests: catalogs are fixtures, transports are fakes. No network, no API keys."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from llmswitchboard import (
    JsonFetcher,
    JsonlTraceSink,
    LiteLLMPriceSource,
    LLMClient,
    NoOfferError,
    OpenRouterSource,
    ResponseCache,
    RouteSelector,
    Tracer,
    TransportResult,
    parse_model_name,
    parse_query,
)
from llmswitchboard.catalog import LITELLM_PRICES_URL, OPENROUTER_API

OR_MODELS = {
    "data": [
        {"id": "deepseek/deepseek-chat", "canonical_slug": "deepseek/deepseek-chat-v3",
         "context_length": 163840, "pricing": {"prompt": "0.0000003", "completion": "0.0000009"}},
        {"id": "deepseek/deepseek-chat:free", "pricing": {"prompt": "0", "completion": "0"}},
        {"id": "anthropic/claude-sonnet-4.5", "canonical_slug": "anthropic/claude-4.5-sonnet-20250929",
         "pricing": {"prompt": "0.000003", "completion": "0.000015"}},
        {"id": "openai/gpt-4o-mini", "pricing": {"prompt": "0.00000015", "completion": "0.0000006"}},
    ]
}
OR_ENDPOINTS = {
    "deepseek/deepseek-chat": [
        {"tag": "deepinfra/fp4", "quantization": "fp4", "status": 0,
         "pricing": {"prompt": "0.0000001", "completion": "0.0000002"}},
        {"tag": "novita/fp8", "quantization": "fp8", "status": 0,
         "pricing": {"prompt": "0.00000027", "completion": "0.0000004"}},
        {"tag": "down-host", "status": -2, "pricing": {"prompt": "0", "completion": "0"}},
    ],
    "deepseek/deepseek-chat:free": [
        {"tag": "chutes", "status": 0, "pricing": {"prompt": "0", "completion": "0"}},
    ],
    "anthropic/claude-sonnet-4.5": [
        {"tag": "anthropic", "status": 0, "pricing": {"prompt": "0.000003", "completion": "0.000015"}},
    ],
    "openai/gpt-4o-mini": [
        {"tag": "openai", "status": 0, "pricing": {"prompt": "0.00000015", "completion": "0.0000006"}},
    ],
}
LITELLM_PRICES = {
    "sample_spec": {"mode": "chat"},
    "deepseek-chat": {"litellm_provider": "deepseek", "mode": "chat",
                      "input_cost_per_token": 2.8e-7, "output_cost_per_token": 4.2e-7},
    "deepseek/deepseek-chat": {"litellm_provider": "deepseek", "mode": "chat",
                               "input_cost_per_token": 2.8e-7, "output_cost_per_token": 4.2e-7},
    "claude-sonnet-4-5-20250929": {"litellm_provider": "anthropic", "mode": "chat",
                                   "input_cost_per_token": 3e-6, "output_cost_per_token": 1.5e-5},
    "gpt-4o-mini": {"litellm_provider": "openai", "mode": "chat",
                    "input_cost_per_token": 1.5e-7, "output_cost_per_token": 6e-7},
    "gpt-5.3-codex": {"litellm_provider": "openai", "mode": "responses",
                      "input_cost_per_token": 1.75e-6, "output_cost_per_token": 1.4e-5},
    "azure/gpt-4o-mini": {"litellm_provider": "azure", "mode": "chat",
                          "input_cost_per_token": 1.0e-7, "output_cost_per_token": 5e-7},
    "openrouter/openai/gpt-4o-mini": {"litellm_provider": "openrouter", "mode": "chat",
                                      "input_cost_per_token": 1e-9, "output_cost_per_token": 1e-9},
    "text-embedding-3-small": {"litellm_provider": "openai", "mode": "embedding",
                               "input_cost_per_token": 2e-8, "output_cost_per_token": 0},
}
ALL_KEYS = {k: "x" for k in ["OPENROUTER_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY",
                             "DEEPSEEK_API_KEY", "AZURE_API_KEY"]}


def fake_get(url: str):
    if url == f"{OPENROUTER_API}/models":
        return OR_MODELS
    if url == LITELLM_PRICES_URL:
        return LITELLM_PRICES
    prefix = f"{OPENROUTER_API}/models/"
    if url.startswith(prefix) and url.endswith("/endpoints"):
        return {"data": {"endpoints": OR_ENDPOINTS[url[len(prefix):-len("/endpoints")]]}}
    raise AssertionError(f"unexpected url {url}")


@pytest.fixture
def selector(tmp_path):
    fetcher = JsonFetcher(cache_dir=tmp_path / "catalog", get=fake_get)
    return RouteSelector(
        sources=[OpenRouterSource(fetcher), LiteLLMPriceSource(fetcher)], env=dict(ALL_KEYS)
    )


@pytest.mark.parametrize(
    ("raw", "key", "snapshot", "variant"),
    [
        ("claude-sonnet-4.5", "claude-sonnet-4-5", None, None),
        ("anthropic/claude-sonnet-4.5", "claude-sonnet-4-5", None, None),
        ("claude-sonnet-4-5-20250929", "claude-sonnet-4-5", "20250929", None),
        ("openrouter/deepseek/deepseek-chat:free", "deepseek-chat", None, "free"),
        ("gpt-4o-mini-2024-07-18", "gpt-4o-mini", "20240718", None),
    ],
)
def test_parse_model_name(raw, key, snapshot, variant):
    parsed = parse_model_name(raw)
    assert (parsed.key, parsed.snapshot, parsed.variant) == (key, snapshot, variant)


def test_cheapest_skips_low_bit_quantization_free_variant_and_down_endpoints(selector):
    accepted, rejected = selector.candidates("deepseek-chat")
    labels = [r.offer.label for r in accepted]
    # novita/fp8: 1000*2.7e-7 + 200*4e-7 = 3.5e-4 ; direct: 2.8e-4 + 0.84e-4 = 3.64e-4
    assert labels == ["openrouter:novita/fp8:deepseek/deepseek-chat", "direct:deepseek:deepseek-chat"]
    reasons = {o.provider: why for o, why in rejected}
    assert reasons["deepinfra/fp4"] == "quantization fp4 excluded"
    assert reasons["chutes"] == "variant :free not allowed"
    assert "down-host" not in reasons  # filtered at source


def test_openrouter_offer_pins_exact_endpoint(selector):
    offer = selector.cheapest("deepseek/deepseek-chat")
    assert offer.litellm_model == "openrouter/deepseek/deepseek-chat"
    assert offer.extra_body["provider"] == {
        "data_collection": "deny", "order": ["novita/fp8"], "allow_fallbacks": False,
    }


def test_policy_overrides_and_workload_shape(selector):
    cheapest = selector.cheapest("deepseek-chat", excluded_quantizations=frozenset())
    assert cheapest.provider == "deepinfra/fp4"
    ranked = selector.rank("deepseek-chat", input_tokens=0, output_tokens=1000)
    assert ranked[0].estimated_cost == pytest.approx(1000 * 4e-7)
    assert selector.cheapest("deepseek-chat", providers=("deepseek",)).route == "direct"


def test_direct_providers_dedupe_and_skip_non_chat_and_openrouter_entries(selector):
    accepted, _rejected = selector.candidates("gpt-4o-mini", providers=None)
    labels = {r.offer.label for r in accepted}
    assert labels == {"direct:azure:gpt-4o-mini", "direct:openai:gpt-4o-mini",
                      "openrouter:openai:openai/gpt-4o-mini"}
    # equal price: direct preferred on ties
    assert next(r.offer.label for r in accepted) == "direct:azure:gpt-4o-mini"
    default = selector.rank("gpt-4o-mini")
    assert default[0].offer.label == "direct:openai:gpt-4o-mini"


def test_responses_models_are_available_but_embeddings_are_not(selector):
    offer = selector.cheapest("gpt-5.3-codex", providers=("openai",))
    assert offer.litellm_model == "openai/gpt-5.3-codex"
    assert selector.candidates("text-embedding-3-small", providers=("openai",))[0] == []


def test_snapshot_query_requires_matching_snapshot(selector):
    accepted, _rejected = selector.candidates("claude-sonnet-4-5-20250929")
    assert {r.offer.route for r in accepted} == {"direct", "openrouter"}
    assert selector.candidates("claude-sonnet-4-5-20240101")[0] == []


def test_missing_credentials_rejected_with_reason(tmp_path):
    fetcher = JsonFetcher(cache_dir=tmp_path, get=fake_get)
    selector = RouteSelector(sources=[LiteLLMPriceSource(fetcher)], env={})
    with pytest.raises(NoOfferError, match="DEEPSEEK_API_KEY not set"):
        selector.cheapest("deepseek-chat")
    with pytest.raises(NoOfferError, match="no catalog match"):
        selector.cheapest("no-such-model")


def test_fetcher_uses_stale_disk_cache_when_offline(tmp_path):
    JsonFetcher(cache_dir=tmp_path, get=fake_get).get_json(LITELLM_PRICES_URL)

    def offline(url):
        raise OSError("offline")

    stale = JsonFetcher(cache_dir=tmp_path, get=offline, ttl_seconds=0)
    assert stale.get_json(LITELLM_PRICES_URL) == LITELLM_PRICES
    with pytest.raises(OSError):
        JsonFetcher(cache_dir=tmp_path / "empty", get=offline).get_json(LITELLM_PRICES_URL)


class FakeTransport:
    def __init__(self, fail_on: set[str] = frozenset()):
        self.calls = []
        self.fail_on = fail_on

    def __call__(self, offer, messages, params):
        self.calls.append((offer.label, params))
        if offer.provider in self.fail_on:
            raise TimeoutError("boom")
        return TransportResult("ok", input_tokens=100, output_tokens=10, request_id="req-1")


def test_client_fallback_trace_and_cache(selector, tmp_path):
    transport = FakeTransport(fail_on={"novita/fp8"})
    trace_path = tmp_path / "traces.jsonl"
    client = LLMClient(
        selector=selector, transport=transport,
        cache=ResponseCache(tmp_path / "cache.sqlite"), tracer=Tracer(JsonlTraceSink(trace_path)),
    )
    secret_prompt = [{"role": "user", "content": "SECRET REVIEW TEXT"}]
    first = client.complete("deepseek-chat", secret_prompt, temperature=0)
    assert first.offer.label == "direct:deepseek:deepseek-chat" and not first.cached
    assert first.priced_cost == pytest.approx(100 * 2.8e-7 + 10 * 4.2e-7)

    second = client.complete("deepseek-chat", secret_prompt, temperature=0)
    assert second.cached and second.content == "ok"
    assert len(transport.calls) == 3  # novita failed, deepseek ok, then novita failed again, cache hit
    statuses = [(r.provider, r.status, r.cache_hit) for r in client.tracer.records]
    assert statuses == [
        ("novita/fp8", "failed", False), ("deepseek", "succeeded", False),
        ("novita/fp8", "failed", False), ("deepseek", "succeeded", True),
    ]
    text = trace_path.read_text()
    assert "SECRET" not in text and len(text.splitlines()) == 4
    assert json.loads(text.splitlines()[0])["error_type"] == "TimeoutError"
    assert client.tracer.summary()["cache_hits"] == 1

    # different params -> different cache key
    client.complete("deepseek-chat", secret_prompt, temperature=1)
    assert len(transport.calls) == 5


def test_client_model_scope_cache_survives_route_change(selector, tmp_path):
    cache = ResponseCache(tmp_path / "c.sqlite")
    client = LLMClient(selector=selector, transport=FakeTransport(), cache=cache, cache_scope="model")
    msgs = [{"role": "user", "content": "hi"}]
    client.complete("deepseek-chat", msgs)
    other = LLMClient(selector=selector, transport=FakeTransport(), cache=cache, cache_scope="model")
    result = other.complete("deepseek-chat", msgs, policy={"providers": ("deepseek",)})
    assert result.cached and result.offer.route == "direct"


def test_client_raises_last_error_when_all_routes_fail(selector):
    client = LLMClient(selector=selector, transport=FakeTransport(fail_on={"novita/fp8", "deepseek"}))
    with pytest.raises(TimeoutError):
        client.complete("deepseek-chat", [{"role": "user", "content": "x"}])


def test_regex_query_matches_many_models_across_sources(selector):
    accepted, _ = selector.candidates(r"deepseek.*chat", regex=True, providers=None, require_credentials=False,
                                      excluded_quantizations=frozenset(), allow_any_variant=True)
    labels = {r.offer.model_id for r in accepted}
    assert "deepseek-chat" in labels and "deepseek/deepseek-chat" in labels
    assert not any("claude" in label for label in labels)


def test_regex_query_is_case_insensitive_and_validates_pattern(selector):
    assert selector.cheapest("DEEPSEEK-CHAT$", regex=True, providers=("deepseek",)).model_id == "deepseek-chat"
    with pytest.raises(ValueError, match="invalid regular expression"):
        selector.candidates("deepseek(", regex=True)


def test_all_mode_bypasses_filters(selector):
    filtered, _ = selector.candidates("deepseek-chat", providers=("deepseek",), require_credentials=False)
    everything, _ = selector.candidates(
        "deepseek-chat", providers=None, require_credentials=False,
        excluded_quantizations=frozenset(), allow_any_variant=True,
    )
    assert len(everything) > len(filtered)
    assert any(r.offer.quantization == "fp4" for r in everything)


def test_openrouter_regex_limit_caps_endpoint_fetches(tmp_path):
    calls = []

    def counting_get(url):
        calls.append(url)
        return fake_get(url) if "/endpoints" not in url else {"data": {"endpoints": []}}

    fetcher = JsonFetcher(cache_dir=tmp_path, get=counting_get)
    source = OpenRouterSource(fetcher, max_regex_models=1)
    source.find(parse_query("deepseek", regex=True))
    assert sum("/endpoints" in url for url in calls) == 1


def test_cli_group_by_quant_orders_groups_and_limits_per_group(monkeypatch, capsys, tmp_path):
    from llmswitchboard import cli

    monkeypatch.setattr(
        cli, "JsonFetcher", lambda **kw: JsonFetcher(cache_dir=tmp_path, get=fake_get)
    )
    code = cli.main(["quote", "deepseek-chat", "--all", "--group-by-quant", "--limit", "1",
                     "--env-file", str(tmp_path / "none.env")])
    out = capsys.readouterr().out
    assert code == 0
    headers = [line for line in out.splitlines() if line.startswith("== quantization:")]
    assert [h.split()[2] for h in headers] == ["none/unknown", "fp4", "fp8"]  # free host ($0) is unquantized
    assert all("(1 shown" in h for h in headers)


def test_yaml_config_builds_client(tmp_path):
    import pytest

    from llmswitchboard import build_client, load_config

    cfg = tmp_path / "g.yaml"
    cfg.write_text(
        "policy:\n  providers: [openrouter]\n  excluded_quantizations: [fp4]\n  input_tokens: 5\n"
        "client:\n  max_attempts: 2\ncache:\n  enabled: true\n  path: "
        f"{tmp_path}/c.sqlite\ntrace:\n  path: {tmp_path}/t.jsonl\n",
        encoding="utf-8",
    )
    client = build_client(cfg)
    assert client.selector.policy.providers == ("openrouter",)
    assert client.selector.policy.excluded_quantizations == frozenset({"fp4"})
    assert client.max_attempts == 2 and client.cache is not None

    bad = tmp_path / "bad.yaml"
    bad.write_text("policy:\n  api_key: sk-123\n", encoding="utf-8")
    with pytest.raises(ValueError, match="credentials"):
        load_config(bad)
    bad.write_text("polcy: {}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown keys"):
        load_config(bad)
    bad.write_text("policy:\n  bogus: 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown keys"):
        build_client(bad)


def test_example_yaml_is_valid():
    from pathlib import Path

    from llmswitchboard import build_client

    assert build_client(Path(__file__).parents[1] / "llmswitchboard.example.yaml") is not None


def test_subscription_proxy_headers_and_config(monkeypatch):
    from llmswitchboard import SubscriptionProxy, build_client
    from llmswitchboard.catalog import Offer

    offer = Offer(route="direct", provider="anthropic", model_id="m", litellm_model="anthropic/m",
                  key="m", input_cost_per_token=1, output_cost_per_token=1, api_key_env="ANTHROPIC_API_KEY")
    proxy = SubscriptionProxy("http://proxy:4000/")
    assert proxy.applies_to(offer)
    with pytest.raises(RuntimeError):
        proxy.call_kwargs({})
    kw = proxy.call_kwargs({"LITELLM_PROXY_API_KEY": "k", "CLAUDE_CODE_OAUTH_TOKEN": "t"})
    assert kw["api_base"] == "http://proxy:4000"
    assert kw["extra_headers"]["x-litellm-api-key"] == "Bearer k"
    assert kw["extra_headers"]["Authorization"] == "Bearer t"

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    client = build_client({"subscription": {"enabled": True, "base_url": "http://x"}})
    assert client.transport.subscription.base_url == "http://x"
    assert client.selector.env["ANTHROPIC_API_KEY"]


def test_subscription_identity_prompt_is_prepended_once():
    from llmswitchboard import SubscriptionProxy
    from llmswitchboard.client import CLAUDE_CODE_IDENTITY

    proxy = SubscriptionProxy("http://proxy:4000")
    user = [{"role": "user", "content": "Hi"}]
    out = proxy.with_identity(user)
    assert out[0] == {"role": "system", "content": CLAUDE_CODE_IDENTITY}
    assert out[1:] == user
    assert proxy.with_identity(out) == out  # no duplicate on a second pass
    assert user == [{"role": "user", "content": "Hi"}]  # input list not mutated
    assert SubscriptionProxy("http://p", identity_prompt=None).with_identity(user) == user


def test_proxy_config_and_env(tmp_path):
    from llmswitchboard.cli import main
    from llmswitchboard.proxy import build_command, check_env, write_proxy_config

    path = write_proxy_config(tmp_path / "p.yaml")
    import yaml

    cfg = yaml.safe_load(path.read_text())
    assert cfg["model_list"][0]["model_name"] == "anthropic/*"
    assert [(m["model_name"], m["litellm_params"]["model"]) for m in cfg["model_list"][1:]] == [
        ("gpt-*", "chatgpt/gpt-*"), ("codex-*", "chatgpt/codex-*"),
    ]
    assert all(m["model_info"]["mode"] == "responses" for m in cfg["model_list"][1:])
    assert cfg["general_settings"]["master_key"] == "os.environ/LITELLM_MASTER_KEY"
    assert check_env({}) == ["LITELLM_MASTER_KEY"]
    assert "database_url" not in path.read_text()
    assert "database_url" in write_proxy_config(tmp_path / "d.yaml", database=True).read_text()
    assert build_command(path, "0.0.0.0", 4001)[-4:] == ["--host", "0.0.0.0", "--port", "4001"]
    assert main(["proxy", "--env-file", str(tmp_path / "none")]) in (0, 2)


def test_tilde_paths_expand_to_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))  # what expanduser reads on Windows
    from llmswitchboard import JsonlTraceSink, ResponseCache

    assert ResponseCache("~/c.sqlite").path == tmp_path / "c.sqlite"
    assert JsonlTraceSink("~/t.jsonl").path == tmp_path / "t.jsonl"


def test_sub_prefix_uses_subscription(monkeypatch):
    import sys, types
    from llmswitchboard import LLMClient, LiteLLMTransport, Offer, RouteSelector, SelectionPolicy, StaticPriceSource

    offer = Offer(route="direct", provider="anthropic", model_id="claude-sonnet-4-5", litellm_model="anthropic/claude-sonnet-4-5",
                  key="claude-sonnet-4-5", input_cost_per_token=1e-6, output_cost_per_token=1e-6, api_key_env="ANTHROPIC_API_KEY")
    seen = {}

    def completion(**kw):
        seen.update(kw)
        msg = types.SimpleNamespace(content="ok")
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)], usage=None, id="1")

    monkeypatch.setitem(sys.modules, "litellm", types.SimpleNamespace(completion=completion))
    started = []
    monkeypatch.setattr("llmswitchboard.proxy.ensure_proxy", lambda url, env=None, **kw: started.append(url))
    env = {"LITELLM_PROXY_API_KEY": "pk", "CLAUDE_CODE_OAUTH_TOKEN": "tok"}
    client = LLMClient(
        selector=RouteSelector([StaticPriceSource([offer])], SelectionPolicy(), env={}),
        transport=LiteLLMTransport(env=env),
    )
    client.complete("sub/anthropic/claude-sonnet-4.5", [{"role": "user", "content": "hi"}])
    assert started == ["http://localhost:4000"]
    assert seen["api_base"] == "http://localhost:4000"
    assert seen["extra_headers"]["Authorization"] == "Bearer tok"
    with __import__("pytest").raises(ValueError):
        client.quote("sub/gemini/gemini-pro")


def test_codex_sub_prefix_uses_chatgpt_oauth_without_api_key(monkeypatch):
    import sys, types
    from llmswitchboard import LLMClient, LiteLLMTransport, Offer, RouteSelector, SelectionPolicy, StaticPriceSource

    offer = Offer(route="direct", provider="openai", model_id="gpt-5.3-codex", litellm_model="openai/gpt-5.3-codex",
                  key="gpt-5-3-codex", input_cost_per_token=1e-6, output_cost_per_token=2e-6,
                  api_key_env="OPENAI_API_KEY")
    seen = {}

    def completion(**kw):
        seen.update(kw)
        msg = types.SimpleNamespace(content="ok")
        usage = types.SimpleNamespace(prompt_tokens=3, completion_tokens=2, cost=0)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)], usage=usage, id="codex-1")

    monkeypatch.setitem(sys.modules, "litellm", types.SimpleNamespace(completion=completion))
    selector = RouteSelector([StaticPriceSource([offer])], SelectionPolicy(), env={})
    client = LLMClient(selector=selector, transport=LiteLLMTransport(env={}))

    quote = client.quote("sub/openai/gpt-5.3-codex")
    assert client.quote("sub/chatgpt/gpt-5.3-codex") == quote
    assert quote[0].offer.litellm_model == "chatgpt/gpt-5.3-codex"
    assert quote[0].estimated_cost == 0
    result = client.complete("sub/openai/gpt-5.3-codex", [{"role": "user", "content": "hi"}])
    assert result.content == "ok" and result.priced_cost == 0
    assert seen["model"] == "chatgpt/gpt-5.3-codex"
    assert "api_key" not in seen
    record = client.tracer.records[-1]  # free, but shows what the API would have charged: 3*1e-6 + 2*2e-6
    assert record.priced_cost == 0 and record.api_cost == pytest.approx(7e-6)


def test_format_cost_shows_api_equivalent_only_for_free_calls():
    from llmswitchboard.tracing import format_cost

    assert format_cost(0.0, 0.0123) == "$0.000000 ($0.012300)"
    assert format_cost(0.5, 0.0123) == "$0.500000"
    assert format_cost(0.0) == "$0.000000" and format_cost(None, 1.0) == "n/a"


def test_print_and_wandb_sinks(capsys):
    import io
    from llmswitchboard import PrintTraceSink, WandbTraceSink, TraceRecord

    rec = TraceRecord(run_id="r", requested_model="alias", route="direct", provider="p", provider_model_id="m",
                      litellm_model="p/m", status="succeeded", cache_hit=False, latency_ms=1.0,
                      input_tokens=10, output_tokens=5, priced_cost=0.0025)
    buf = io.StringIO()
    sink = PrintTraceSink(buf)
    sink(rec)
    assert "cost $0.002500" in buf.getvalue() and "total $0.002500" in buf.getvalue()

    class FakeRun:
        logged = []
        def log(self, d): self.logged.append(d)
    run = FakeRun()
    w = WandbTraceSink(run=run)
    w(rec)
    assert run.logged[0]["cost"] == 0.0025 and run.logged[0]["total_cost"] == 0.0025
    for fields in (rec.to_dict(), run.logged[0]):
        assert fields["model"] == fields["requested_model"] == "alias"
        assert fields["provider_model_id"] == "m"
    assert "prompt" not in run.logged[0]


def test_show_content_prints_request_and_response_only_when_enabled():
    import io
    from llmswitchboard import LLMClient, PrintTraceSink, Tracer, Offer, RouteSelector, SelectionPolicy, StaticPriceSource, TransportResult

    offer = Offer(route="direct", provider="p", model_id="m", litellm_model="p/m", key="m",
                  input_cost_per_token=1e-6, output_cost_per_token=1e-6, api_key_env="X")
    msgs = [{"role": "user", "content": "SECRET-PROMPT"}]

    def run(sink):
        tracer = Tracer(sink)
        policy = SelectionPolicy(providers=None, require_credentials=False)
        client = LLMClient(selector=RouteSelector([StaticPriceSource([offer])], policy, env={}), tracer=tracer,
                           transport=lambda o, m, p: TransportResult(content="ANSWER", input_tokens=2, output_tokens=1))
        client.complete("m", msgs)
        return tracer

    buf = io.StringIO()
    tracer = run(PrintTraceSink(buf, show_content=True))
    out = buf.getvalue()
    assert "[user] SECRET-PROMPT" in out and "ANSWER" in out and "request:" in out and "response:" in out
    assert tracer.records[0]._text is not None
    assert "SECRET-PROMPT" not in str(tracer.records[0].to_dict())

    buf = io.StringIO()
    run(PrintTraceSink(buf))
    assert "SECRET-PROMPT" not in buf.getvalue() and "ANSWER" not in buf.getvalue()


def test_print_shows_requested_and_called_model():
    import io
    from llmswitchboard import PrintTraceSink, TraceRecord

    rec = TraceRecord(run_id="r", requested_model="sub/anthropic/claude-sonnet-4.5", route="direct",
                      provider="anthropic", provider_model_id="claude-sonnet-4-5",
                      litellm_model="anthropic/claude-sonnet-4-5", status="succeeded", cache_hit=False,
                      latency_ms=1.0, input_tokens=1, output_tokens=1, priced_cost=0.0)
    buf = io.StringIO()
    PrintTraceSink(buf)(rec)
    assert "requested sub/anthropic/claude-sonnet-4.5 -> called anthropic/claude-sonnet-4-5" in buf.getvalue()


def test_quantization_in_model_name():
    from llmswitchboard import Offer, RouteSelector, SelectionPolicy, StaticPriceSource, parse_model_name

    def o(provider, quant, price):
        return Offer(route="openrouter", provider=provider, model_id="x/m", litellm_model="openrouter/x/m", key="m",
                     input_cost_per_token=price, output_cost_per_token=price, api_key_env="K", quantization=quant)

    sel = RouteSelector([StaticPriceSource([o("a/fp4", "fp4", 1e-6), o("b/fp8", "fp8", 2e-6), o("c/bf16", "bf16", 3e-6)])],
                        SelectionPolicy(providers=None, require_credentials=False), env={})
    assert parse_model_name("x/m@FP8").quantizations == {"fp8"} and parse_model_name("m@fp8,bf16").key == "m"
    assert [r.offer.provider for r in sel.rank("m")] == ["b/fp8", "c/bf16"]            # fp4 excluded by default
    assert [r.offer.provider for r in sel.rank("m@fp4")] == ["a/fp4"]                  # requested -> allowed
    assert [r.offer.provider for r in sel.rank("m@fp8,bf16")] == ["b/fp8", "c/bf16"]
    import pytest
    from llmswitchboard import NoOfferError
    with pytest.raises(NoOfferError):
        sel.rank("m@int8")


def test_weave_sink_logs_metadata_only():
    from llmswitchboard import TraceRecord, WeaveTraceSink

    seen = []
    rec = TraceRecord(run_id="r", requested_model="alias", route="direct", provider="p", provider_model_id="m",
                      litellm_model="p/m", status="succeeded", cache_hit=False, latency_ms=2.0,
                      input_tokens=3, output_tokens=4, priced_cost=0.002, prompt_sha256="abc", _text=([{"content": "SECRET"}], "ANS"))
    sink = WeaveTraceSink(op=lambda **kw: seen.append(kw))
    sink(rec)
    assert seen[0]["cost"] == 0.002 and seen[0]["prompt_sha256"] == "abc" and seen[0]["total_cost"] == 0.002
    assert seen[0]["model"] == seen[0]["requested_model"] == "alias"
    assert seen[0]["provider_model_id"] == "m"
    assert "SECRET" not in str(seen) and "ANS" not in str(seen)
    assert seen[0]["__weave"] == {"attributes": {}}   # untagged: keeps the default op name


def test_weave_sink_names_and_tags_each_call():
    from llmswitchboard import TraceRecord, WeaveTraceSink

    seen = []
    rec = TraceRecord(run_id="r", requested_model="m", route="direct", provider="p", provider_model_id="m",
                      litellm_model="p/m", status="succeeded", cache_hit=False, latency_ms=1.0,
                      input_tokens=1, output_tokens=1, priced_cost=0.0, prompt_sha256="h",
                      tags={"name": "summarize", "user": "u1"})
    WeaveTraceSink(op=lambda **kw: seen.append(kw))(rec)
    assert seen[0]["__weave"] == {"display_name": "summarize", "attributes": {"name": "summarize", "user": "u1"}}
    WeaveTraceSink(op=lambda **kw: seen.append(kw), name_tag="user")(rec)
    assert seen[1]["__weave"]["display_name"] == "u1"


def test_trace_enabled_switch(tmp_path):
    from llmswitchboard import build_client

    path = tmp_path / "t.jsonl"
    on = build_client({"trace": {"path": str(path)}})
    off = build_client({"trace": {"enabled": False, "path": str(path), "print_cost": True, "wandb": True, "weave": True}})
    assert len(on.tracer.sinks) == 1 and on.tracer.keep_in_memory
    assert off.tracer.sinks == [] and not off.tracer.keep_in_memory   # wandb/weave never initialized


def test_policy_file_and_subscription_first(tmp_path, selector):
    from llmswitchboard.config import load_config, policy_from_config
    from llmswitchboard.selector import RouteSelector
    (tmp_path / "policy.yaml").write_text("providers: [sub/openai, openai]\nrequire_credentials: false\ninput_tokens: 7\n")
    (tmp_path / "c.yaml").write_text("policy_file: policy.yaml\npolicy:\n  input_tokens: 9\ntrace:\n  enabled: false\n")
    cfg = load_config(tmp_path / "c.yaml")
    policy = policy_from_config(cfg)
    assert policy.providers == ("sub/openai", "openai") and policy.input_tokens == 9
    client = LLMClient(selector=RouteSelector(sources=selector.sources, policy=policy, env={}))
    ranked = client.quote("gpt-5.3-codex")
    assert ranked[0].offer.source == "subscription" and ranked[0].estimated_cost == 0.0
    assert ranked[0].offer.litellm_model.startswith("chatgpt/")
    assert any(r.offer.source != "subscription" for r in ranked[1:])
    with pytest.raises(ValueError):
        policy_from_config({"policy": {"providers": ["sub/gemini"]}})


def test_project_switch_live_and_from_file(tmp_path):
    from llmswitchboard.tracing import Tracer

    seen = []

    class Sink:
        def __call__(self, record):
            pass

        def set_project(self, name):
            seen.append(name)

    pfile = tmp_path / "project.json"
    tracer = Tracer(Sink(), project_file=pfile)
    assert tracer.set_project("  compiling   LLM ") == "compiling LLM"  # direct (API path)
    assert seen == ["compiling LLM"] and json.loads(pfile.read_text()) == {"project": "compiling LLM"}
    other = Tracer(Sink(), project_file=pfile)  # another process picks up the file
    other.sync_project()
    assert other.project == "compiling LLM"
    pfile.write_text(json.dumps({"project": "second"}))
    tracer.sync_project()
    assert seen[-1] == "second"
    tracer.set_project(None)
    assert not pfile.exists() and seen[-1] is None
    with pytest.raises(ValueError):
        tracer.set_project("bad/name")


def test_trace_view_renders_cost_request_response():
    from llmswitchboard.traceview import render

    page = render("p", [{"started_at": "t", "url": None, "status": "succeeded", "cost": 0.5, "duration_ms": 12.0,
                         "input": [{"role": "user", "content": "q"}], "output": "<b>hi</b>",
                         "attempts": [{"attempt": 1, "route": "direct", "provider": "openai", "status": "failed",
                                       "error_type": "AuthenticationError", "duration_ms": 5.0},
                                      {"attempt": 2, "route": "openrouter", "provider": "x", "status": "succeeded",
                                       "cost": 0.5, "duration_ms": 7.0}]}])
    assert "$0.500000" in page and "&lt;b&gt;hi" in page and "total $0.500000" in page
    assert "AuthenticationError" in page and "2 attempt(s)" in page
    from llmswitchboard.traceview import message_blocks

    assert message_blocks([{"role": "user", "content": [{"type": "input_text", "text": "a\nb"}]},
                           {"type": "function_call", "name": "sh", "arguments": "ls"},
                           {"type": "additional_tools", "tools": [{"name": "exec"}]}]) == [
        ("user", "a\nb"), ("tool call · sh", "ls"), ("tools available", "exec")]
    assert 'href="#r0"' in page and 'id="r0"' in page and '<details class="request">' in page  # menu, collapsed request
    assert "max-height" not in page.split("<nav>")[0].replace("nav{position:static;height:auto;max-height:40vh}", "")
    assert "<h3>Added in this request" in page  # the new items are shown in full, outside the collapsed request


def test_request_trace_has_parent_and_children():
    from dataclasses import replace
    from types import SimpleNamespace

    from llmswitchboard import LLMClient, Offer, Tracer

    events = []

    class Sink:
        wants_text = True

        def begin_request(self, model, tags, messages):
            events.append(("begin", model, messages))
            return "H"

        def end_request(self, handle, output, exc):
            events.append(("end", handle, output, exc))

        def __call__(self, record):
            events.append(("attempt", record.attempt, record.status, record._request.handles.get(self)))

    sink = Sink()
    fail = Offer("direct", "openai", "m", "openai/m", "k", 1, 1, "K")

    def transport(offer, messages, params):
        if offer is fail:
            raise RuntimeError("boom")
        return TransportResult("ok", 1, 1, 0.25)

    good = replace(fail, route="openrouter")
    client = LLMClient(selector=SimpleNamespace(rank=lambda m, **k: []), transport=transport, tracer=Tracer(sink))
    result = client.complete("m", [{"role": "user", "content": "q"}], offers=[fail, good])
    assert result.content == "ok"
    kinds = [e[0] for e in events]
    assert kinds == ["begin", "attempt", "attempt", "end"]
    assert [e[3] for e in events if e[0] == "attempt"] == ["H", "H"]  # both attempts hang off one request
    end = events[-1]
    assert end[2]["attempts"] == 2 and end[2]["cost"] == 0.25 and end[2]["status"] == "succeeded"
    assert end[2]["output"] == "ok" and end[3] is None



def test_project_scope_local_overrides_global(tmp_path):
    from llmswitchboard.tracing import Tracer

    seen = []

    class Sink:
        def __call__(self, record):
            pass

        def set_project(self, name):
            seen.append(name)

    files = {"local": tmp_path / "l.json", "global": tmp_path / "g.json"}
    tracer = Tracer(Sink(), project_files=files)
    assert tracer.set_project("G") == "G"
    assert tracer.set_project("L", scope="local") == "L"
    assert tracer.set_project("G2") == "L"  # local still wins
    assert tracer.set_project(None, scope="local") == "G2"  # clearing local falls back to global
    files["local"].write_text(json.dumps({"project": "X"}))  # another process
    tracer.sync_project()
    assert tracer.project == "X"
    with pytest.raises(ValueError):
        tracer.set_project("a", scope="elsewhere")


def test_trace_record_to_dict_ignores_unpicklable_private_fields():
    import threading

    from llmswitchboard import TraceRecord

    rec = TraceRecord(run_id="r", requested_model="m", route="direct", provider="p", provider_model_id="m",
                      litellm_model="p/m", status="succeeded", cache_hit=False, latency_ms=1.0, tags={"a": "b"})
    rec._request = threading.Lock()  # e.g. a span holding a Weave client
    data = rec.to_dict()
    assert "_request" not in data and "_text" not in data and data["tags"] == {"a": "b"} and data["model"] == "m"
    json.dumps(data)


def test_trace_view_collapses_long_blocks_without_scroll_bars():
    from llmswitchboard.traceview import LONG_CHARS, render

    long = "x" * (LONG_CHARS + 1)
    row = {"id": "a", "started_at": "2026-12-22T10:00:00", "status": "succeeded", "cost": 0.0, "api_cost": 0.01,
           "input": [{"role": "developer", "content": long}, {"role": "user", "content": "short question"}],
           "output": "answer", "attempts": []}
    page = render("p", [row])
    assert '<details class="msg developer old">' in page  # long block collapsed, with its size
    assert f"{len(long):,} chars" in page
    assert '<div class="msg user added"><div class="role">user</div><div class="text">short question' in page
    assert "$0.000000 ($0.010000)" in page
    assert "overflow:auto" not in page.split("<nav>")[0].replace("nav{position:sticky;top:0;flex:0 0 300px;height:100vh;overflow:auto", "")


def test_trace_view_highlights_only_items_added_since_the_models_last_turn():
    from llmswitchboard.traceview import added_from, render

    first = [{"role": "developer", "content": "rules"}, {"role": "user", "content": "<env>"},
             {"role": "user", "content": "hi"}]
    assert added_from(first) == 1  # first turn: the user items, not the instructions
    turn = first + [{"role": "assistant", "content": "hello"},
                    {"type": "function_call", "name": "exec", "arguments": "ls"},
                    {"type": "function_call_output", "output": "a.txt"}]
    assert added_from(turn) == 5  # only the tool result is new
    page = render("p", [{"id": "a", "started_at": "2026-12-22T10:00:00", "status": "succeeded", "cost": 0.0,
                         "input": turn, "output": "done", "attempts": [], "input_tokens": 4096,
                         "output_tokens": 3, "cached_tokens": 3968, "cached_tokens_estimated": True}])
    assert "Added in this request · 1 item(s)" in page and "5 repeated from earlier turns" in page
    assert page.count('class="msg tool code added"') == 2  # top section + highlighted inside the full request
    assert 'class="msg assistant old"' in page  # history dimmed
    assert "4,096 in (3,968 cached, est.) / 3 out tokens" in page


def test_cached_tokens_estimated_from_a_repeated_prompt_prefix():
    import types
    from llmswitchboard import LLMClient, Offer
    from llmswitchboard.client import TransportResult

    offer = Offer(route="direct", provider="openai", model_id="m", litellm_model="chatgpt/m", key="m",
                  input_cost_per_token=0.0, output_cost_per_token=0.0, api_key_env="",
                  list_input_cost_per_token=1e-6, list_output_cost_per_token=2e-6,
                  list_cache_read_cost_per_token=1e-7)
    sizes = iter([2000, 2600])
    client = LLMClient(selector=types.SimpleNamespace(rank=lambda *a, **k: []),
                       transport=lambda o, m, opts: TransportResult("ok", next(sizes), 10, cached_tokens=0))
    history = [{"role": "developer", "content": "rules"}, {"role": "user", "content": "q1"}]
    first = client.complete("m", history, offers=[offer], use_cache=False)
    assert first.cached_tokens == 0
    second = client.complete("m", history + [{"role": "assistant", "content": "a1"}, {"role": "user", "content": "q2"}],
                             offers=[offer], use_cache=False)
    # the first prompt (2000 tokens) is a prefix: 1920 of them (128-token blocks) count as cached
    assert (second.cached_tokens, second.cached_tokens_estimated) == (1920, True)
    record = client.tracer.records[-1]
    assert record.api_cost == pytest.approx((2600 - 1920) * 1e-6 + 1920 * 1e-7 + 10 * 2e-6)


def test_trace_view_handles_weave_lists_that_cannot_be_sliced():
    from llmswitchboard.traceview import render

    class NoSlice(list):  # like weave's WeaveList
        def __getitem__(self, key):
            if isinstance(key, slice):
                raise TypeError("Slices not yet supported")
            return super().__getitem__(key)

    items = NoSlice([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"},
                     {"role": "user", "content": "again"}])
    page = render("p", [{"id": "a", "started_at": "2026-12-22T10:00:00", "status": "succeeded", "input": items,
                         "output": "x", "attempts": []}])
    assert "Added in this request · 1 item(s)" in page


def test_tray_trace_project_is_per_profile(tmp_path):
    from llmswitchboard.tray import TraceProject, TrayState

    config = tmp_path / "llmswitchboard.yaml"
    config.write_text(f"trace:\n  project_file: {(tmp_path / 'global.json').as_posix()}\n"
                      "  weave:\n    project: base\n", encoding="utf-8")
    state = TrayState(tmp_path / "tray.json")
    one, two = (TraceProject(config, tmp_path / name, state) for name in ("one", "two"))
    assert one.files["local"] == tmp_path / "one" / "gateway-data" / "project.json"  # in the profile's folder
    assert one.effective() == ("base", "default")

    assert one.switch("  team   evals ") == "team evals"  # normalized, saved for this profile only
    assert one.effective() == ("team evals", "local") and two.effective() == ("base", "default")
    (tmp_path / "global.json").write_text('{"project": "shared"}', encoding="utf-8")
    assert one.effective()[0] == "team evals" and two.effective() == ("shared", "global")
    assert two.recent()[:2] == ["team evals", "shared"]  # recent picks are shared by the tray
    with pytest.raises(ValueError):
        one.switch("bad/name")
    one.reset()
    assert one.effective() == ("shared", "global")


def test_tray_profiles_are_independent(tmp_path, monkeypatch):
    from llmswitchboard import tray

    spawned = []

    class FakeProc:
        pid = 1

        def __init__(self, cmd, cwd, env, **_):
            spawned.append((cmd, Path(cwd), env))
            self.code = None

        def poll(self):
            return self.code

    monkeypatch.setattr("llmswitchboard.config.DEFAULT_PROJECT_FILE", str(tmp_path / "global.json"))
    monkeypatch.setattr(tray.subprocess, "Popen", FakeProc)
    monkeypatch.setattr(tray, "alive", lambda url, timeout=1.0: False)
    monkeypatch.setattr(tray, "kill_tree", lambda proc: setattr(proc, "code", 0))
    (tmp_path / "llmswitchboard.yaml").write_text("server:\n  port: 4001\n", encoding="utf-8")
    (tmp_path / "llmswitchboard2.yaml").write_text("server:\n  port: 4002\n", encoding="utf-8")
    (tmp_path / "llmswitchboard3.yaml").write_text("server:\n  port: 4001\n", encoding="utf-8")  # clash
    (tmp_path / "llmswitchboard.example.yaml").write_text("{}", encoding="utf-8")  # not a profile
    (tmp_path / "llmswitchboard-bad.yaml").write_text("nope: 1\n", encoding="utf-8")

    profiles = tray.Profiles(tmp_path, tmp_path / ".env")
    by_name = {p.name: p for p in profiles.all()}
    assert sorted(by_name) == ["llmswitchboard", "llmswitchboard-bad", "llmswitchboard2", "llmswitchboard3"]
    assert by_name["llmswitchboard-bad"].gateway is None and "nope" in by_name["llmswitchboard-bad"].error

    problems = profiles.autostart()
    assert any("llmswitchboard-bad" in p for p in problems) and any("port 4001" in p for p in problems)
    assert len(spawned) == 2  # llmswitchboard and llmswitchboard2; llmswitchboard3 clashes with llmswitchboard
    dirs = {env["LLMSWITCHBOARD_PROFILE"]: cwd for _, cwd, env in spawned}
    assert dirs == {"llmswitchboard": tmp_path / "gateway-data" / "profiles" / "llmswitchboard",
                    "llmswitchboard2": tmp_path / "gateway-data" / "profiles" / "llmswitchboard2"}
    assert all(env["LLMSWITCHBOARD_TRAY_STATE"] == str(tmp_path / "gateway-data" / "tray.json")
               for _, _, env in spawned)
    cmd = spawned[1][0]
    assert cmd[cmd.index("--port") + 1] == "4002" and cmd[cmd.index("--config") + 1].endswith("llmswitchboard2.yaml")
    assert cmd[cmd.index("--env-file") + 1] == str((tmp_path / ".env").resolve())

    profiles.watch()  # records every running profile's project for the trace search
    state = profiles.state.read()["profiles"]
    assert state["llmswitchboard2"] == {"autostart": True, "project": "llmgateway"}

    profiles.stop(by_name["llmswitchboard"])  # remembered: stays off at the next tray start
    assert not by_name["llmswitchboard"].running() and by_name["llmswitchboard2"].running()
    assert profiles.state.profile("llmswitchboard")["autostart"] is False
    assert profiles.start(by_name["llmswitchboard3"]) is None  # its port is free now
    assert profiles.conflict(by_name["llmswitchboard"]) == "llmswitchboard3"

    again = tray.Profiles(tmp_path, tmp_path / ".env")
    spawned.clear()
    again.autostart()
    assert sorted(env["LLMSWITCHBOARD_PROFILE"] for _, _, env in spawned) == ["llmswitchboard2", "llmswitchboard3"]


def test_tray_overall_state():
    from llmswitchboard.tray import overall

    assert overall([]) == "stopped"
    assert overall([("running", True), ("stopped", False)]) == "running"
    assert overall([("running", True), ("starting", True)]) == "starting"
    assert overall([("running", True), ("crashed", True)]) == "crashed"
    assert overall([("invalid", False), ("running", True)]) == "running"  # a broken file nobody started


def test_service_tray_command(tmp_path):
    from llmswitchboard import service

    cmd = service.tray_command(tmp_path, ".env")
    assert cmd[-7:] == ["tray", "--base-dir", str(tmp_path.resolve()), "--env-file",
                        str((tmp_path / ".env").resolve()), "--search-port", "3999"]
    search = service.serve_command(3999, "127.0.0.1", None, ".env", tmp_path, command="search")
    assert search[-9:] == ["search", "--port", "3999", "--host", "127.0.0.1", "--base-dir",
                           str(tmp_path.resolve()), "--env-file", str((tmp_path / ".env").resolve())]
    assert service.pid_path(tmp_path) == tmp_path / "gateway-data" / "tray.pid"
    assert service.run_value_name(tmp_path) == f"llmswitchboard ({tmp_path.resolve().name})"


def test_older_state_folder_is_used_until_it_is_renamed(tmp_path, monkeypatch):
    from llmswitchboard import service
    from llmswitchboard.config import project_files
    from llmswitchboard.folders import state_folder
    from llmswitchboard.tray import Profiles, TraceProject

    assert state_folder(tmp_path) == tmp_path / "gateway-data"
    old = tmp_path / ".llmgateway"
    old.mkdir()
    (tmp_path / "llmswitchboard.yaml").write_text("server:\n  port: 4001\n", encoding="utf-8")
    assert service.pid_path(tmp_path) == old / "tray.pid"
    assert Profiles(tmp_path, tmp_path / ".env").all()[0].dir == old / "profiles" / "llmswitchboard"
    assert TraceProject(None, tmp_path).files["local"] == old / "project.json"
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LLMSWITCHBOARD_STATE_DIR", raising=False)
    assert Path(project_files({})["local"]) == Path(".llmgateway/project.json")
    old.rename(tmp_path / "gateway-data")
    assert service.pid_path(tmp_path) == tmp_path / "gateway-data" / "tray.pid"
    assert Path(project_files({})["local"]) == Path("gateway-data/project.json")


def test_profile_files_sit_directly_in_its_folder(tmp_path, monkeypatch):
    from llmswitchboard.config import state_path
    from llmswitchboard.search import local_databases

    folder = tmp_path / "gateway-data" / "profiles" / "work"
    monkeypatch.delenv("LLMSWITCHBOARD_STATE_DIR", raising=False)
    assert state_path("gateway-data/traces.sqlite") == Path("gateway-data/traces.sqlite")  # not in a profile
    monkeypatch.setenv("LLMSWITCHBOARD_STATE_DIR", str(folder))
    assert state_path("gateway-data/traces.sqlite") == folder / "traces.sqlite"
    assert state_path("gateway-data") == folder
    assert state_path(".llmgateway/traces.sqlite") == folder / "traces.sqlite"  # the older name in a config
    assert state_path("other/x.db") == Path("other/x.db")
    assert state_path(tmp_path / "abs.db") == tmp_path / "abs.db"

    folder.mkdir(parents=True)
    (folder / "traces.sqlite").write_bytes(b"")
    assert local_databases(tmp_path) == {"local:work": folder / "traces.sqlite"}


def test_linux_service_units_match_the_tray(tmp_path):
    from llmswitchboard import service

    (tmp_path / "llmswitchboard1.yaml").write_text("server: {port: 4001}\n", encoding="utf-8")
    (tmp_path / "llmswitchboard work.yaml").write_text("server: {port: 4002, host: 0.0.0.0}\n", encoding="utf-8")
    (tmp_path / "llmswitchboard.example.yaml").write_text("server: {port: 4001}\n", encoding="utf-8")  # not a profile
    units = service.linux_units(tmp_path, ".env")
    assert sorted(units) == ["llmswitchboard-llmswitchboard-work.service", "llmswitchboard-llmswitchboard1.service",
                             "llmswitchboard-search.service"]
    text, folder = units["llmswitchboard-llmswitchboard1.service"]
    state = tmp_path.resolve() / "gateway-data"
    assert folder == state / "profiles" / "llmswitchboard1"
    assert f"WorkingDirectory={folder}" in text and f"StandardOutput=append:{folder / 'server.log'}" in text
    q = service._quote
    assert "Environment=LLMSWITCHBOARD_PROFILE=llmswitchboard1" in text
    assert "Environment=" + q(f"LLMSWITCHBOARD_STATE_DIR={folder}") in text
    assert "--port 4001 --host 127.0.0.1" in text and q(str(tmp_path.resolve() / ".env")) in text
    work, _ = units["llmswitchboard-llmswitchboard-work.service"]
    assert "--port 4002 --host 0.0.0.0" in work and '"' in work  # the path with a space is quoted
    search, _ = units["llmswitchboard-search.service"]
    assert " search --port 3999 --host 127.0.0.1 --base-dir " in search
    assert "llmswitchboard-search.service" not in service.linux_units(tmp_path, ".env", search_port=0)

    (tmp_path / "llmswitchboard3.yaml").write_text("server: {port: 4001}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="both use port 4001"):
        service.linux_units(tmp_path)

def test_env_file_with_byte_order_mark_loads_its_first_key(tmp_path, monkeypatch):
    from llmswitchboard.cli import load_env_file

    env = tmp_path / ".env"
    env.write_bytes(b"\xef\xbb\xbfFIRST_TEST_KEY=one\r\nSECOND_TEST_KEY='two'\r\n")  # as Notepad saves it
    monkeypatch.delenv("FIRST_TEST_KEY", raising=False)
    monkeypatch.delenv("SECOND_TEST_KEY", raising=False)
    assert load_env_file(env) == 2
    import os

    assert os.environ["FIRST_TEST_KEY"] == "one" and os.environ["SECOND_TEST_KEY"] == "two"

def test_run_foreground_starts_profiles_and_stops_them(tmp_path, monkeypatch):
    import io
    import threading

    from llmswitchboard import tray

    (tmp_path / "llmswitchboard1.yaml").write_text("server: {port: 4601}\n", encoding="utf-8")
    (tmp_path / "llmswitchboard2.yaml").write_text("server: {port: 4602}\n", encoding="utf-8")
    events = []
    monkeypatch.setattr(tray.Gateway, "start", lambda self: events.append(("start", self.url)))
    monkeypatch.setattr(tray.Gateway, "stop", lambda self: events.append(("stop", self.url)))
    monkeypatch.setattr(tray.Gateway, "watch", lambda self: None)
    monkeypatch.setattr(tray.Gateway, "state", lambda self: "running")
    stop = threading.Event()
    stop.set()  # stop at the first check
    out = io.StringIO()

    assert tray.run_foreground(tmp_path, tmp_path / ".env", 3998, None, out=out, stop=stop) == 0
    started = {url for kind, url in events if kind == "start"}
    stopped = {url for kind, url in events if kind == "stop"}
    assert started == stopped == {"http://127.0.0.1:4601", "http://127.0.0.1:4602", "http://127.0.0.1:3998"}
    assert "Ctrl+C stops everything" in out.getvalue() and "server.log" in out.getvalue()
    state = json.loads((tmp_path / "gateway-data" / "tray.json").read_text()) if (tmp_path / "gateway-data" / "tray.json").exists() else {}
    assert all(p.get("autostart", True) for p in state.get("profiles", {}).values())  # the tray's choices untouched

    events.clear()
    assert tray.run_foreground(tmp_path, tmp_path / ".env", 0, ["llmswitchboard2"], out=out, stop=stop) == 0
    assert {url for kind, url in events if kind == "start"} == {"http://127.0.0.1:4602"}  # search off, one profile
    assert tray.run_foreground(tmp_path, tmp_path / ".env", 0, ["nope"], out=out, stop=stop) == 2
    assert "no profile named nope" in out.getvalue()
    assert tray.run_foreground(tmp_path / "empty", tmp_path / ".env", 0, None, out=out, stop=stop) == 2


def test_missing_console_streams_are_replaced(monkeypatch):
    import sys

    from llmswitchboard.cli import _utf8_stdio

    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    _utf8_stdio()
    print("discarded")
    print("discarded", file=sys.stderr)
    assert sys.stdout.isatty() in (True, False)  # uvicorn asks
    sys.stdout.close()
    sys.stderr.close()

def test_settings_under_the_old_project_name_still_work(tmp_path, monkeypatch):
    import os

    from llmswitchboard import legacy
    from llmswitchboard.cli import load_env_file
    from llmswitchboard.tray import profile_files

    for name in ("API_KEY", "CACHE_DIR"):
        monkeypatch.setenv(f"LLMSWITCHBOARD_{name}", "x")  # so monkeypatch restores what adopt_env sets
        monkeypatch.delenv(f"LLMSWITCHBOARD_{name}")
        monkeypatch.setenv(f"LLMGATEWAY_{name}", "x")
        monkeypatch.delenv(f"LLMGATEWAY_{name}")
    monkeypatch.setenv("LLMSWITCHBOARD_CACHE_DIR", "new")
    (tmp_path / ".env").write_text("LLMGATEWAY_API_KEY=old-key\nLLMGATEWAY_CACHE_DIR=old\n", encoding="utf-8")
    load_env_file(tmp_path / ".env")
    assert os.environ["LLMSWITCHBOARD_API_KEY"] == "old-key"
    assert os.environ["LLMSWITCHBOARD_CACHE_DIR"] == "new"  # the new name wins

    for name in ("llmgateway-a.yaml", "llmswitchboard-b.yaml", "llmswitchboard.example.yaml", "other.yaml"):
        (tmp_path / name).write_text("{}", encoding="utf-8")
    assert [p.name for p in profile_files(tmp_path)] == ["llmgateway-a.yaml", "llmswitchboard-b.yaml"]

    new, old = tmp_path / "llmswitchboard" / "project.json", tmp_path / "llmgateway" / "project.json"
    assert legacy.user_file(new) == new
    old.parent.mkdir()
    old.write_text("{}", encoding="utf-8")
    assert legacy.user_file(new) == old
    new.parent.mkdir()
    new.write_text("{}", encoding="utf-8")
    assert legacy.user_file(new) == new
