"""Record traces from the config file. Run: uv run python examples/tracing.py [--real]

Default is offline (fake prices + transport, no keys): traces go to a JSONL file and the console.
--real  uses llmswitchboard.yaml (copy llmswitchboard.example.yaml), so its trace.path / print_cost /
        wandb / weave settings apply, and makes two real calls with MODEL from .env.
Set `trace: {enabled: false}` in the YAML to switch every sink off.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

from llmswitchboard import Offer, RouteSelector, SelectionPolicy, StaticPriceSource, TransportResult, build_client

ASK = [{"role": "user", "content": "Name one prime number."}]


def offline_client(tmp: Path):
    offer = Offer(route="direct", provider="demo", model_id="demo-model", litellm_model="demo/demo-model",
                  key="demo-model", input_cost_per_token=1e-6, output_cost_per_token=4e-6, api_key_env="X")
    config = {"trace": {"enabled": True, "path": str(tmp / "traces.jsonl"), "print_cost": "content"}}
    return build_client(
        config, env_file=None,
        selector=RouteSelector([StaticPriceSource([offer])], SelectionPolicy(providers=None, require_credentials=False), env={}),
        transport=lambda o, m, p: TransportResult(content="7", input_tokens=9, output_tokens=1),
    ), "demo-model"


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        if "--real" in sys.argv:
            config = "llmswitchboard.yaml" if Path("llmswitchboard.yaml").exists() else "llmswitchboard.example.yaml"
            client = build_client(config)  # also loads .env
            model = os.environ.get("MODEL", "gpt-4o-mini")
        else:
            client, model = offline_client(Path(d))

        client.complete(model, ASK, tags={"job": "demo", "step": "1"})
        client.complete(model, ASK, tags={"job": "demo", "step": "2"})

        print("\nsummary:", client.tracer.summary())
        for sink in client.tracer.sinks:
            if hasattr(sink, "path"):  # the JSONL file: one metadata-only line per attempt
                rows = [json.loads(line) for line in sink.path.read_text().splitlines()]
                print(f"{sink.path}: {len(rows)} lines; first:",
                      {k: rows[0][k] for k in ("requested_model", "route", "input_tokens", "reported_cost", "priced_cost", "tags")})
                print("prompt text in file:", "Name one prime" in sink.path.read_text())
            if hasattr(sink, "finish"):
                sink.finish()  # flush W&B / Weave before exit
