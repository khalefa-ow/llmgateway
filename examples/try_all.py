"""Try every llmswitchboard feature. Run: uv run python examples/try_all.py [--live] [--online]

Default is fully offline (fake prices + fake transport, no keys, no network):
  1. route ranking   2. fallback on error   3. response cache   4. tracing   5. YAML config
--online  also fetches real OpenRouter/LiteLLM prices and quotes a model.
--live    also makes one real (tiny) call; needs a provider key. The client is built from
          llmswitchboard.yaml, so its trace file and wandb settings apply.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

from llmswitchboard import (
    JsonlTraceSink, PrintTraceSink, LLMClient, Offer, ResponseCache, RouteSelector, SelectionPolicy,
    StaticPriceSource, TransportResult, Tracer, build_client,
)

from llmswitchboard.cli import load_env_file

MSG = [{"role": "user", "content": "Say hi"}]
load_env_file(".env")  # MODEL and provider keys; existing environment variables win
MODEL = os.environ.get("MODEL", "gpt-4o-mini")


def offer(provider: str, price: float) -> Offer:
    return Offer(route="direct", provider=provider, model_id="demo-model", litellm_model=f"{provider}/demo-model",
                 key="demo-model", input_cost_per_token=price, output_cost_per_token=price * 4,
                 api_key_env=f"{provider.upper()}_API_KEY")


def fake_transport(offer: Offer, messages, params) -> TransportResult:
    if offer.provider == "cheap":  # cheapest route is down -> exercises fallback
        raise ConnectionError("cheap provider is down")
    return TransportResult(content=f"hi from {offer.provider}", input_tokens=5, output_tokens=3)


def offline_demo(tmp: Path) -> None:
    selector = RouteSelector(
        sources=[StaticPriceSource([offer("pricey", 3e-6), offer("cheap", 1e-6), offer("mid", 2e-6)])],
        policy=SelectionPolicy(providers=None, require_credentials=False),
    )
    client = LLMClient(selector=selector, transport=fake_transport, cache=ResponseCache(tmp / "cache.sqlite"),
                       tracer=Tracer(JsonlTraceSink(tmp / "traces.jsonl"), PrintTraceSink(sys.stdout, show_content=True)), max_attempts=3)

    print("1. ranking (cheapest first):")
    for r in client.quote("demo-model"):
        print("  ", r.offer.provider, f"{r.offer.input_cost_per_token:.1e}/tok")

    print("2. fallback: cheap fails, next cheapest answers")
    first = client.complete("demo-model", MSG)
    print("  ", first.content, "| route:", first.offer.label, "| cached:", first.cached)

    print("3. cache: same call again")
    second = client.complete("demo-model", MSG)
    print("  ", second.content, "| cached:", second.cached)

    print("4. (cost lines above) trace summary:", client.tracer.summary())
    print("   trace file lines:", len((tmp / "traces.jsonl").read_text().splitlines()), "(no prompt text, only SHA-256)")

    cfg = tmp / "llmswitchboard.yaml"
    cfg.write_text("policy:\n  providers: [openrouter, openai]\nclient:\n  max_attempts: 2\n")
    print("5. YAML config ->", type(build_client(cfg)).__name__)


def online_quote() -> None:
    print(f"\n[--online] real prices for {MODEL}:")
    for r in LLMClient().quote(MODEL, require_credentials=False)[:5]:
        print("  ", r.offer.label, f"${r.offer.estimate_cost(1000, 200):.6f} per 1k in/200 out")


def live_call(config: str = "llmswitchboard.yaml" if Path("llmswitchboard.yaml").exists() else "llmswitchboard.example.yaml") -> None:
    """Real call. The client comes from the YAML, so its trace.path (JSONL), print_cost and
    wandb settings apply, and traces persist (unlike the offline demo's temporary directory)."""

    print(f"\n[--live] real call via cheapest route (client from {config}):")
    client = build_client(config)
    r = client.complete(MODEL, MSG, max_tokens=20, temperature=0)
    print("  ", r.content, "|", r.offer.label, "| est. cost:", r.priced_cost)
    for sink in client.tracer.sinks:
        if hasattr(sink, "finish"):
            sink.finish()  # flush W&B before exit
        if hasattr(sink, "path"):
            print("   trace file:", sink.path.resolve())


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        offline_demo(Path(d))
        if "--online" in sys.argv or "--live" in sys.argv:
            online_quote()
        if "--live" in sys.argv:
            live_call()
