---
name: llmswitchboard
description: Use when code in this project calls LLMs through the LLMSwitchboard package or a running LLMSwitchboard gateway - LLMClient.complete / build_client, model names (sub/openai/..., sub/anthropic/..., @fp8, :free), the HTTP gateway (/v1/responses, /v1/messages, /v1/audio/*), local Whisper, profiles and policy.providers, .env keys, trace tags and trace search. Also for adding LLMSwitchboard to a project, or debugging "No eligible route", 403 policy refusals and missing keys.
---

# LLMSwitchboard

LLMSwitchboard sends each LLM call to the **cheapest acceptable route** (OpenRouter endpoints, direct
OpenAI / Anthropic / DeepSeek and other LiteLLM providers, or a ChatGPT / Claude subscription at $0),
falls back to the next route on failure, and records metadata traces. A project uses it in one of two ways:

| Way | When | What the code does |
| --- | --- | --- |
| **HTTP gateway** (usually already running) | Any language; several apps sharing one set of keys, subscriptions and traces | Point an OpenAI or Anthropic SDK at `http://127.0.0.1:4001` |
| **Python library** | A Python project that wants routing in-process, no server | `build_client(...)` then `client.complete(...)` |

Prefer the gateway when one is running on the machine (check `curl -s http://127.0.0.1:4001/traces`
returns 200): keys stay in the gateway's `.env`, and every call shows up in trace search.

## Gateway: call it over HTTP

Callers on the same machine need **no key**. From another machine send
`Authorization: Bearer $LLMSWITCHBOARD_API_KEY` (Claude SDKs: header `x-llmswitchboard-key`). Each profile is its
own port (4001, 4002, ...); trace search for all of them is on 3999.

### Any model, cheapest route: OpenAI Responses API

```python
from openai import OpenAI

gw = OpenAI(base_url="http://127.0.0.1:4001/v1", api_key="local")   # any non-empty key on localhost
r = gw.responses.create(
    model="gpt-6-luna",                 # see "Model names"
    input="Summarize in one line: ...", # a string, or the full list of input items
    store=False,                        # required: the gateway keeps no conversation state
    extra_body={"trace": {"name": "summarize", "task": "ingest"}},   # optional trace tags
)
print(r.output_text)
```

- Send the **whole history** every call. `previous_response_id`, `conversation`, `background` and
  `store: true` are refused (400).
- Passed through: `instructions`, `tools` (function tools; no remote MCP), `tool_choice`,
  `parallel_tool_calls`, `reasoning`, `text`, `max_output_tokens`, `temperature`, `top_p`, `include`,
  `stream`, `truncation`, `prompt_cache_key`, `service_tier`. Anything else is dropped.
- `stream=True` gives the normal Responses SSE events. A failed route falls back to the next cheapest one
  only until streaming has started.
- There is **no** `/v1/chat/completions`: use the Responses API (`client.responses`), not `client.chat`.
- Errors: 400 bad request or `No eligible route`, 404 model not in the gateway's `--model` allowlist,
  502 every route failed.

### Claude: Anthropic Messages API, passed through

```python
import anthropic

claude = anthropic.Anthropic(base_url="http://127.0.0.1:4001")   # root URL, no /v1; uses ANTHROPIC_API_KEY
msg = claude.messages.create(model="claude-sonnet-4-5", max_tokens=500,
                             messages=[{"role": "user", "content": "Hello"}],
                             extra_headers={"X-Trace-Name": "my-app"})
```

The request goes to Anthropic unchanged with **the caller's own** API key (or Claude subscription
login) and is traced. The profile must allow it in `policy.providers`: `anthropic` for API keys,
`sub/anthropic` for subscriptions, otherwise 403 `permission_error`. Claude Code itself:
`ANTHROPIC_BASE_URL=http://127.0.0.1:4001`.

### Audio

```python
with open("memo.mp3", "rb") as f:
    text = gw.audio.transcriptions.create(model="local/whisper-small", file=f).text   # free, on the gateway's machine
gw.audio.speech.create(model="tts-1", voice="alloy", input="Hello").write_to_file("hello.mp3")
```

- `local/whisper-<size>` (`tiny`, `base`, `small`, `medium`, `large-v3`, `turbo`, `distil-large-v3`, `.en`
  variants): free, offline, allowed by every profile, transcription only. The first call of a size
  downloads it (tiny ~75 MB, small ~0.5 GB) and is slow; later calls are fast.
- Provider models (`whisper-1`, `gpt-4o-transcribe`, `tts-1`, `gpt-4o-mini-tts`, `groq/whisper-large-v3`)
  need that provider's key in the gateway's `.env` and the provider in `policy.providers` (else 403).
  Subscriptions do not cover audio. No routing or fallback: the named model is called.
- Upload limit 25 MB. Transcription `response_format`: `json` (default), `text`, `srt`, `vtt`,
  `verbose_json`. Speech `response_format`: `mp3` (default), `opus`, `aac`, `flac`, `wav`, `pcm`.

### Trace tags

Tag calls so they can be found later: body `"trace": {"name": ..., ...}` (Responses API) or headers
`X-Trace-<key>: <value>` (any endpoint, any SDK via `default_headers` / `extra_headers`). Values must be
plain strings or numbers. `name` becomes the call's name. Every call is also tagged with its `profile`.
Find them at `http://127.0.0.1:3999` or `GET http://127.0.0.1:3999/v1/admin/traces?q=<words>&since=2h`.

## Library: call it in-process

```bash
uv add "llmswitchboard @ git+https://github.com/khalefa-ow/llmgateway"
# extras as needed: llmswitchboard[wandb], [weave], [codex] (ChatGPT subscription), [proxy] (Claude subscription)
```

```python
from llmswitchboard import build_client, NoOfferError

client = build_client("llmswitchboard.yaml")   # also loads ./.env; existing environment variables win
try:
    result = client.complete(
        "deepseek-chat",
        [{"role": "user", "content": "Hello"}],
        temperature=0,                     # other kwargs go to the provider (max_tokens, response_format, ...)
        tags={"name": "greet"},            # trace tags
    )
except NoOfferError:
    ...                                    # no route matches the model and policy (often: no API key set)
print(result.content, result.offer.label, result.priced_cost, result.reported_cost, result.cached)
```

- `client.quote(model)` lists ranked routes without calling anything; `uv run llmswitchboard quote MODEL`
  does the same from the shell.
- `complete(..., policy={"providers": ["openai"]})` overrides the policy for one call;
  `use_cache=False` skips the response cache for one call.
- If every route fails, the **last provider error is raised** (after `client.max_attempts` routes).
- No YAML needed for a quick script: `LLMClient()` uses the default policy and providers with keys in
  the environment.

## Model names

| Name | Meaning |
| --- | --- |
| `gpt-6-luna`, `deepseek-chat`, `claude-sonnet-4.5` | Any route for that model; cheapest first |
| `anthropic/claude-sonnet-4.5`, `claude-sonnet-4-5`, `openrouter/anthropic/claude-sonnet-4.5` | The same model (one canonical key) |
| `claude-sonnet-4-5-20250929` | Only that dated snapshot |
| `deepseek-chat@fp8`, `deepseek-chat@fp8,bf16` | Only routes with that quantization (fp4/int4/fp6/int8 are excluded unless asked for) |
| `meta-llama/llama-3.3-70b-instruct:free` | Only the `free` variant |
| `sub/openai/gpt-6-luna` (alias `sub/chatgpt/...`) | ChatGPT/Codex subscription only, $0 |
| `sub/anthropic/claude-sonnet-4.5` | Claude subscription only (through the bundled LiteLLM proxy), $0 |

A plain name also tries subscriptions first, at $0, when the policy lists `sub`, `sub/openai` or
`sub/anthropic`; paid providers listed after them are fallbacks.

## Configuration

A profile is one YAML file (gateway profiles are `llmswitchboard*.yaml` in one folder, each with its own
`server.port`). Minimal:

```yaml
server: {host: 127.0.0.1, port: 4001}   # gateway only
policy:
  providers: [sub/openai, openai, openrouter]   # which routes this profile may use, in order
  require_credentials: true                     # skip paid routes whose key is missing
trace: {enabled: true, path: gateway-data/traces.jsonl}
cache: {enabled: false}                         # response cache stores outputs on disk; off for sensitive data
```

**Keys never go in YAML** (a config containing one is refused). They come from the environment or a
`.env` next to the profiles: one `NAME=value` per line, the first line for a name wins, a missing line
break corrupts the entry before it. Common names: `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`,
`OPENROUTER_API_KEY`, `DEEPSEEK_API_KEY`, `GROQ_API_KEY`, `WANDB_API_KEY` (W&B / Weave traces),
`LLMSWITCHBOARD_API_KEY` (callers from other machines), `CLAUDE_CODE_OAUTH_TOKEN` (Claude subscription).
The ChatGPT subscription needs no key: it uses LiteLLM's saved login. After changing a profile or `.env`,
restart the gateway (tray **Restart**, or `llmswitchboard service restart`).

## Debugging

| Symptom | Likely cause |
| --- | --- |
| 400 `No eligible route` / `NoOfferError` | The model has no route the policy allows: missing provider key with `require_credentials: true`, a provider not in `policy.providers`, or a misspelled model |
| 403 `does not allow ...` | `policy.providers` lacks that provider (`anthropic`, `sub/anthropic`, `openai`, `groq`, ...) |
| 401 `Invalid gateway key` | Caller is on another machine and sent no or the wrong `LLMSWITCHBOARD_API_KEY` |
| 404 `{"detail":"Not Found"}` or `Not found` | Wrong path (e.g. `/v1/chat/completions`, or `/v1` added to an Anthropic base URL), or an old gateway build |
| 502 | Every route failed; the gateway log has the provider error: `gateway-data/profiles/<profile>/server.log` |
| Slow first audio call | Local Whisper downloading and loading the model size |

## Ports

| Service | Default |
| --- | --- |
| Gateway profiles | 4001, 4002, ... (`server.port`) |
| Trace search, all profiles | 3999 |
| LiteLLM proxy (Claude subscription) | 4000 |

Full reference: the repository's `README.md` and `llms.txt` (https://github.com/khalefa-ow/llmgateway).
