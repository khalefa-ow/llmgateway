---
name: llmgateway
description: Use when writing or debugging code that calls LLMs through the llmgateway package: build_client/LLMClient.complete, model-name syntax (sub/anthropic/..., @fp8, :free), price quotes, the Claude subscription proxy (LITELLM_MASTER_KEY, CLAUDE_CODE_OAUTH_TOKEN), YAML config, caching, and tracing.
---

# llmgateway

Python package that sends each LLM call to the **cheapest acceptable route** (OpenRouter endpoints or
direct OpenAI / Anthropic / DeepSeek via LiteLLM), with fallback, an opt-in response cache and
metadata-only tracing. Source: `src/llmgateway/`; full docs: `README.md`.

## Call a model

```python
from llmgateway import build_client

client = build_client("llmgateway.yaml")          # loads ./.env too (existing env vars win)
result = client.complete("deepseek-chat", [{"role": "user", "content": "Hello"}], temperature=0)
print(result.content, result.offer.label, result.priced_cost, result.cached)
```

- `build_client(config, env_file=".env")` takes a YAML path or dict. Pass `env_file=None` to skip `.env`.
  Without a config: `LLMClient()` (defaults) or `LLMClient(cache=..., tracer=..., max_attempts=3)`.
- `complete(model, messages, *, policy={...}, tags={...}, use_cache=True, **params)`; extra params
  (`temperature`, `max_tokens`, `response_format`) go to LiteLLM.
- Failed routes fall back to the next-cheapest, up to `max_attempts` (default 3); the last error is raised.
- Rank without calling: `client.quote(model)`; cheapest offer only: `client.cheapest(model)`.

## Model names (provider and options live in the name)

| Form | Meaning |
|---|---|
| `claude-sonnet-4.5`, `anthropic/claude-sonnet-4.5`, `openrouter/anthropic/...` | same model (canonical key; `.`/`_` become `-`) |
| `claude-sonnet-4-5-20250929` | pins a dated snapshot |
| `deepseek-chat:free` | variant (off by default; allow with `allowed_variants`) |
| `deepseek-chat@fp8`, `@fp8,bf16` | only routes with that quantization; `@fp4` opts in to fp4 |
| `sub/anthropic/<model>` | Anthropic direct route through the **subscription proxy** (see below) |

Only `sub/anthropic/...` pins a provider from the name. Otherwise the provider set comes from the
policy: `policy={"providers": ["openrouter", "anthropic"]}` per call, `policy.providers` in YAML,
`--providers` on the CLI (`all` = no filter). Model IDs change: if a call returns `not_found_error`,
try a current model rather than assuming the code is wrong.

## Quote prices (CLI)

```bash
llmgateway quote deepseek-chat --show-rejected
llmgateway quote 'deepseek.*(chat|v3)' --regex --all --limit 10
llmgateway quote deepseek-chat --providers all --input-tokens 2000 --output-tokens 50 --json
```

## Claude subscription via the bundled LiteLLM proxy

```python
client.complete("sub/anthropic/claude-sonnet-5-5", [{"role": "user", "content": "Hi"}])
```

Needed environment (put in `.env`, never in YAML; credentials in YAML are rejected):

- `CLAUDE_CODE_OAUTH_TOKEN`: from `claude setup-token`.
- `LITELLM_MASTER_KEY`: any `sk-...` string you choose; it is the proxy's master key.
- `LITELLM_PROXY_API_KEY`: must **equal** `LITELLM_MASTER_KEY` when there is no database
  (`DATABASE_URL` set means create a virtual key at `http://localhost:4000/ui` instead).
- `LITELLM_PROXY_URL` (default `http://localhost:4000`).

Behavior and pitfalls:

- A local proxy is **auto-started** on the first `sub/` call (needs `uv add "llmgateway[proxy]"`,
  litellm >= 1.81.14), stopped when Python exits, logs to `.llmgateway/proxy.log`. Remote URLs are never
  auto-started. Manual start: `llmgateway proxy --port 4000`, or `llmgateway.proxy.ensure_proxy(url)`.
- The gateway reaches the proxy via `subscription.base_url`, **not** `ANTHROPIC_BASE_URL`. That variable
  is read by the proxy for its *upstream*. If it points at another router (e.g. Weave Router) the token is
  rejected with 401 "Invalid or missing Router API key". Unset `ANTHROPIC_BASE_URL` and
  `ANTHROPIC_CUSTOM_HEADERS` (`os.environ.pop(...)`) before building the client. Never point it at the proxy itself.
- Anthropic accepts subscription OAuth tokens only for requests that identify as Claude Code; otherwise it
  returns a generic `429 rate_limit_error: "Error"` that looks like a usage limit. `SubscriptionProxy`
  prepends the Claude Code system message automatically (`identity_prompt`; `None` disables). If you see
  that 429, check this before assuming the subscription is exhausted.
- `YAML`: `subscription: {enabled: true, base_url: ..., proxy_key_env: ..., oauth_token_env: ..., identity_prompt: ...}`
  sends every direct Anthropic route through the proxy. `*_env` values are environment variable **names**.
- LiteLLM reports cost at API list prices even though the subscription is billed differently.

Working example: `examples/a.py`.

## Configuration (YAML)

Copy `llmgateway.example.yaml`. Sections: `policy`, `client`, `cache`, `trace`, `catalog`, `subscription`.
Unknown keys raise `ValueError`. Key policy fields: `providers`, `require_credentials`,
`excluded_quantizations` (default fp4, int4, fp6, int8), `allowed_variants`, `excluded_providers`,
`min_context_length`, `input_tokens` / `output_tokens` (ranking workload).

## Cache and tracing

- Cache (`cache.enabled`) stores model outputs in SQLite; keep it off for data that must not persist.
  `cache.scope: model` lets hits survive a change of cheapest route.
- Traces are metadata-only JSONL (route, provider, prices, tokens, cost, latency, status, prompt SHA-256);
  prompt/response text is never written unless `trace.print_cost: content`. Sinks: `JsonlTraceSink`,
  `PrintTraceSink`, `WandbTraceSink`, W&B Weave (`trace.wandb`, `trace.weave`; need `WANDB_API_KEY`).
  `trace.enabled: false` turns every sink off. Summary: `client.tracer.summary()`.

## Develop and test

```bash
uv run --with pytest python -m pytest -q       # offline, no keys; use a fake transport for client tests
uv run python examples/try_all.py              # offline tour; --online / --live add network / a real call
```

Tests inject `Transport` callables and `StaticPriceSource`; do not hit real APIs in tests.
