# llmgateway

Call any LLM through its **cheapest available route**: OpenRouter endpoints, or direct
OpenAI / Anthropic / DeepSeek (and other LiteLLM providers), with metadata-only **tracing** and
an opt-in **response cache**. No required dependencies; `litellm` is needed only for live calls.

## Install (from another project)

```bash
uv add "llmgateway[litellm] @ git+https://github.com/khalefa-ow/llmgateway"
# or, locally:
uv add --editable /path/to/llmgateway --extra litellm
```

## Quote prices

```bash
llmgateway quote deepseek-chat                 # routes you have API keys for, cheapest first
llmgateway quote claude-sonnet-4.5 --ignore-credentials --show-rejected
llmgateway quote gpt-4o-mini --providers all --input-tokens 2000 --output-tokens 50 --json
llmgateway quote 'deepseek.*(chat|v3)' --regex --all --limit 10   # regex over model ids
llmgateway quote deepseek-chat --all                              # no filters at all
llmgateway quote deepseek-chat --providers all --allow-quantized
llmgateway quote '^deepseek' --regex --group-by-quant --limit 3    # cheapest 3 per quantization
```

`--regex` treats MODEL as a case-insensitive regular expression searched in model ids and
canonical keys. For OpenRouter it fetches endpoints for at most 40 models (cheapest listings first;
`OpenRouterSource(max_regex_models=...)`). `--all` disables provider, quantization, variant and
credential filters. A `.env` in the current directory is loaded unless `--env-file` is given;
existing environment variables win.

## Call the cheapest route

```python
from llmgateway import LLMClient, ResponseCache, Tracer, JsonlTraceSink

client = LLMClient(
    cache=ResponseCache("~/.cache/myproject/llm.sqlite"),   # optional
    tracer=Tracer(JsonlTraceSink("results/traces.jsonl")),  # optional
    max_attempts=3,                                         # fall back to next-cheapest on error
)
result = client.complete("deepseek-chat", [{"role": "user", "content": "Hello"}], temperature=0)
print(result.content, result.offer.label, result.priced_cost, result.cached)
print(client.tracer.summary())
```

`policy={...}` per call (or `RouteSelector(policy=SelectionPolicy(...))`) controls:
`providers` (default `openrouter, openai, anthropic, deepseek`; `None` = all),
`require_credentials`, `excluded_quantizations` (default `fp4, int4, fp6, int8`),
`allowed_variants` (e.g. `{"free"}`), `excluded_providers`, `min_context_length`, and the
workload shape `input_tokens` / `output_tokens` used for ranking.

## How it works

- **Prices**: OpenRouter's public models + per-endpoint API; direct prices from LiteLLM's
  `model_prices_and_context_window.json` (providers publish no pricing API). Catalogs are cached
  for 24 h under `$LLMGATEWAY_CACHE_DIR` (default `~/.cache/llmgateway`); a stale copy is used offline.
  Add negotiated/private prices with `StaticPriceSource`.
- **Name matching**: `claude-sonnet-4.5`, `anthropic/claude-sonnet-4.5` and
  `claude-sonnet-4-5-20250929` share a canonical key. A dated name only matches that snapshot.
- **OpenRouter pinning**: calls are pinned to the exact endpoint quoted
  (`provider.order=[tag], allow_fallbacks=false`) with `data_collection=deny`.
- **Traces**: one JSON line per attempt (incl. cache hits and failures): route, provider, model id,
  quoted prices, tokens, priced and reported cost, latency, status, error type, prompt SHA-256.
  Prompt/response text and credentials are never written.
- **Cache**: SQLite keyed by SHA-256 of (route identity, messages, params). `cache_scope="model"`
  lets hits survive a change of cheapest route. It stores responses — don't enable it for data
  that must not persist on disk.

Prices are catalog estimates; the trace's `reported_cost` (when the provider returns one) is the
authoritative billed amount.

## Tests

```bash
uv run --with pytest --with-editable . pytest   # offline, no keys needed
```

## YAML configuration

Copy [llmgateway.example.yaml](llmgateway.example.yaml) and load it:

```python
from llmgateway import build_client
client = build_client("llmgateway.yaml")
```

Sections: `policy` (route filters and ranking workload), `client`, `cache`, `trace`, `catalog`.
Unknown keys are rejected, and credentials in the file are refused; use provider environment
variables instead.
