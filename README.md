# llmgateway

Call any LLM through its **cheapest available route**: OpenRouter endpoints, direct
OpenAI / Anthropic / DeepSeek (and other LiteLLM providers), or Claude and Codex subscriptions, with metadata-only **tracing** and
an opt-in **response cache**. Depends on `litellm` (live calls) and `pyyaml`.

## Install (from another project)

```bash
uv add "llmgateway @ git+https://github.com/khalefa-ow/llmgateway"
# or, locally:
uv add --editable /path/to/llmgateway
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

Request a quantization in the model name with `@`: `deepseek-chat@fp8`, or several, `deepseek-chat@fp8,bf16`.
Only routes with that quantization match, and it overrides the default exclusion of fp4/int4/fp6/int8
(so `@fp4` opts in to fp4). Without `@`, behavior is unchanged. It works in `client.complete(...)` too.
Routes that don't state a quantization (e.g. direct APIs) don't match when `@` is used.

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
# pin a quantization with @ (see "Quote prices"): client.complete("deepseek-chat@fp8", ...)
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

### Print cost and log to Weights & Biases

```python
from llmgateway import PrintTraceSink, WandbTraceSink   # uv add "llmgateway[wandb]"
client = LLMClient(tracer=Tracer(PrintTraceSink(), WandbTraceSink(project="myproject")))
```

`PrintTraceSink` prints each call to stderr: route, tokens, cost (reported, else priced), running total.
Pass `show_content=True` to also print the request messages and response text (off by default, since
prompts can be sensitive). In YAML: `print_cost: content`.
`WandbTraceSink` logs the same metadata (cost, tokens, latency, route; never prompt/response text) to
W&B; set `WANDB_API_KEY`, or `WANDB_MODE=offline`. In YAML: `trace: {print_cost: true, wandb: true}`.
Run files are written to `.llmgateway/wandb` by default; override with `WandbTraceSink(dir=...)`, YAML `wandb: {dir: ...}`, or `WANDB_DIR`.

## TODO

- [ ] **Try the Claude subscription proxy end to end:** `export LITELLM_MASTER_KEY=...`,
  `CLAUDE_CODE_OAUTH_TOKEN=...`, then `client.complete("sub/anthropic/claude-sonnet-4.5", ...)`
  (auto-starts the proxy, see above). The `sub/` routing, proxy auto-start and header handling are
  covered by offline tests only; no real subscription call has been made yet.

## Try everything

```bash
uv run python examples/tracing.py                          # tracing from config: JSONL + cost + summary (offline)
uv run python examples/tracing.py --real                   # same, via llmgateway.yaml (W&B/Weave if enabled)
uv run python examples/try_all.py                          # offline: ranking, fallback, cache, trace, YAML
uv run python examples/try_all.py --online                 # + real price quote (network, no keys)
uv run python examples/try_all.py --live    # + one real call (needs a provider key)
```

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

## Claude subscription via LiteLLM proxy

Follows [LiteLLM's guide](https://docs.litellm.ai/docs/tutorials/claude_code_max_subscription).
The proxy is bundled: `llmgateway proxy` writes the config (`anthropic/*`) and runs it.

```bash
uv add "llmgateway[proxy]"                      # litellm[proxy] >= 1.81.14
export LITELLM_MASTER_KEY=sk-admin-...          # choose one
llmgateway proxy --port 4000                    # no database needed
```

Without a database the master key is the gateway key (use it as `LITELLM_PROXY_API_KEY`). For the
dashboard, virtual keys and spend logs, LiteLLM needs PostgreSQL: set `DATABASE_URL` and the
config picks it up (no SQLite option: LiteLLM's schema is Postgres-only).

With a database, create a virtual key allowing `anthropic/*` at `http://localhost:4000/ui`. Then:

```bash
export LITELLM_PROXY_API_KEY=sk-...            # LiteLLM virtual key
export CLAUDE_CODE_OAUTH_TOKEN=...             # subscription token, e.g. from `claude setup-token`
```

Per call, a model named `sub/anthropic/<model>` always goes through the subscription proxy (needs
`LITELLM_PROXY_API_KEY` and `CLAUDE_CODE_OAUTH_TOKEN`; URL from `LITELLM_PROXY_URL`, default
`http://localhost:4000`), with no API key or `subscription:` config required. If nothing answers at a
local URL, the proxy is **started automatically** (needs `llmgateway[proxy]`; `LITELLM_MASTER_KEY`, or
else `LITELLM_PROXY_API_KEY`, is its master key; log in `.llmgateway/proxy.log`) and stopped when your
Python process exits. Remote URLs are never auto-started:

```python
client.complete("sub/anthropic/claude-sonnet-4.5", [{"role": "user", "content": "Hello"}])
```

To send every direct Anthropic route through the proxy instead, enable it in the YAML config:

```yaml
subscription: {enabled: true, base_url: "http://localhost:4000"}
```

To use it from Claude Code itself:
`ANTHROPIC_BASE_URL=http://localhost:4000 ANTHROPIC_CUSTOM_HEADERS="x-litellm-api-key: Bearer $LITELLM_PROXY_API_KEY" claude`
and pick "Claude account with subscription". From Python: `LiteLLMTransport(subscription=SubscriptionProxy("http://localhost:4000"))`.
The proxy is also inferred from `LITELLM_PROXY_URL`. Direct Anthropic routes (chosen by the model name) then go through the proxy (`x-litellm-api-key` + `Authorization: Bearer`
OAuth token) and no `ANTHROPIC_API_KEY` is needed. Other routes are unchanged. LiteLLM reports
cost at API list prices even though Anthropic bills the subscription.

## Codex subscription

Use a ChatGPT plan that includes Codex through LiteLLM's native `chatgpt/` provider. Install the
required OAuth support and sign in once from an interactive terminal:

```bash
uv add "llmgateway[codex]"
uv run python -c "from litellm.llms.chatgpt.authenticator import Authenticator; Authenticator().get_access_token()"
```

The login is stored by LiteLLM under `~/.config/litellm/chatgpt/auth.json` and refreshed there.
Then pin a call to the subscription route; no `OPENAI_API_KEY` is used, and its quoted cost is zero:

```python
client.complete("sub/openai/gpt-6-luna", [{"role": "user", "content": "Hello"}])
```

Use a model available to your ChatGPT plan. For a shared local gateway, `llmgateway proxy` now also
generates `gpt-* -> chatgpt/gpt-*` and `codex-* -> chatgpt/codex-*` mappings. Sign in on the proxy
host before starting it; the proxy cannot perform the interactive device login itself. All gateway
users share that host login. ChatGPT subscription calls use the Responses API internally, while
`LLMClient.complete` uses LiteLLM's Chat Completions bridge.
