# LLMSwitchboard

> Called `llmgateway` until 2026-12-31. Existing setups keep working: `LLMGATEWAY_*` variables, `llmgateway*.yaml`
> profiles and the `x-llmgateway-key` header are still accepted, and installing replaces the old startup entries.
> Python code must import `llmswitchboard`. Trace names and the default W&B project are still `llmgateway`, so old
> and new traces stay together.

Call any LLM through its **cheapest available route**: OpenRouter endpoints, direct
OpenAI / Anthropic / DeepSeek (and other LiteLLM providers), or Claude and Codex subscriptions, with metadata-only **tracing** and
an opt-in **response cache**. Depends on `litellm` (live calls) and `pyyaml`.

For coding agents, see [Codex CLI](#codex-cli) and [Claude Code](#claude-code).

## Use it from another codebase (skill for coding agents)

[`skills/llmswitchboard/SKILL.md`](skills/llmswitchboard/SKILL.md) teaches a coding agent working in *another*
project how to use LLMSwitchboard: the HTTP gateway (Responses API, Claude Messages, audio and local Whisper),
the Python library, model names, profiles and `policy.providers`, `.env` keys, trace tags, and what common
errors mean. This repository is also a Claude Code plugin, so a project can install the skill in one step:

```text
/plugin install llmswitchboard --marketplace khalefa-ow/llmswitchboard
```

On older Claude Code versions use `/plugin marketplace add khalefa-ow/llmswitchboard`, then
`/plugin install llmswitchboard@llmswitchboard`; `/plugin marketplace update llmswitchboard` fetches changes. Without
the plugin system, copy the `skills/llmswitchboard/` folder into the project's `.claude/skills/` (or another
agent's skills folder).

## Install (from another project)

```bash
uv add "llmswitchboard @ git+https://github.com/khalefa-ow/llmgateway"
# or, locally:
uv add --editable /path/to/llmswitchboard
```

## Quote prices

```bash
uv run llmswitchboard quote deepseek-chat                 # routes you have API keys for, cheapest first
uv run llmswitchboard quote claude-sonnet-4.5 --ignore-credentials --show-rejected
uv run llmswitchboard quote gpt-4o-mini --providers all --input-tokens 2000 --output-tokens 50 --json
uv run llmswitchboard quote 'deepseek.*(chat|v3)' --regex --all --limit 10   # regex over model ids
uv run llmswitchboard quote deepseek-chat --all                              # no filters at all
uv run llmswitchboard quote deepseek-chat --providers all --allow-quantized
uv run llmswitchboard quote '^deepseek' --regex --group-by-quant --limit 3    # cheapest 3 per quantization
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
from llmswitchboard import LLMClient, ResponseCache, Tracer, JsonlTraceSink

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
  for 24 h under `$LLMSWITCHBOARD_CACHE_DIR` (default `~/.cache/llmswitchboard`); a stale copy is used offline.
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
from llmswitchboard import PrintTraceSink, WandbTraceSink   # uv add "llmswitchboard[wandb]"
client = LLMClient(tracer=Tracer(PrintTraceSink(), WandbTraceSink(project="myproject")))
```

`PrintTraceSink` prints each call to stderr: route, tokens, cost (reported, else priced), running total.
Pass `show_content=True` to also print the request messages and response text (off by default, since
prompts can be sensitive). In YAML: `print_cost: content`.
`WandbTraceSink` logs the same metadata (cost, tokens, latency, route; never prompt/response text) to
W&B; set `WANDB_API_KEY`, or `WANDB_MODE=offline`. In YAML: `trace: {print_cost: true, wandb: true}`.
Run files are written to `gateway-data/wandb` by default; override with `WandbTraceSink(dir=...)`, YAML `wandb: {dir: ...}`, or `WANDB_DIR`.

**Tag and name each call.** Per-call tags go in every trace. In Weave they are call attributes you can filter
on, and the `name` tag replaces the default call name `llmgateway.call`:

```python
client.complete("gpt-4o-mini", messages, tags={"name": "summarize", "user": "u1"})
```

Through `llmswitchboard serve`, send the tags as a `"trace": {...}` object in the request body, or as
`X-Trace-<key>: <value>` headers for clients that cannot add body fields (such as Codex).
If both set the same key, the body value is used. To name calls from a different tag, set
`trace: {weave: {name_tag: task}}`.

## TODO

- [ ] **Try the Claude subscription proxy end to end:** `export LITELLM_MASTER_KEY=...`,
  `CLAUDE_CODE_OAUTH_TOKEN=...`, then `client.complete("sub/anthropic/claude-sonnet-4.5", ...)`
  (auto-starts the proxy, see above). The `sub/` routing, proxy auto-start and header handling are
  covered by offline tests only; no real subscription call has been made yet.

## Try everything

```bash
uv run python examples/tracing.py                          # tracing from config: JSONL + cost + summary (offline)
uv run python examples/tracing.py --real                   # same, via your llmswitchboard.yaml, else the example (W&B/Weave if enabled)
uv run python examples/try_all.py                          # offline: ranking, fallback, cache, trace, YAML
uv run python examples/try_all.py --online                 # + real price quote (network, no keys)
uv run python examples/try_all.py --live    # + one real call (needs a provider key)
```

## Tests

```bash
uv run --extra dev pytest   # offline, no keys needed
```

## YAML configuration

Copy [llmswitchboard.example.yaml](llmswitchboard.example.yaml) to `llmswitchboard.yaml` and load it. Git ignores your
copies (`llmswitchboard*.yaml` and `policy.yaml` in the repository root), so they never get committed:

```bash
cp llmswitchboard.example.yaml llmswitchboard.yaml
```

```python
from llmswitchboard import build_client
client = build_client("llmswitchboard.yaml")
```

Sections: `policy_file` / `policy` (route filters and ranking workload), `client`, `cache`, `trace`, `catalog`.
Unknown keys are rejected, and credentials in the file are refused; use provider environment
variables instead.

### Routing policy file

The default routing policy lives in [policy.example.yaml](policy.example.yaml) and is loaded with
`policy_file: policy.example.yaml` in the main config (relative to that config file). To change it, copy it
to `policy.yaml` and set `policy_file: policy.yaml`. Keys under an inline `policy:` section override it.

`providers` may include subscription entries: `sub/openai` (alias `sub/chatgpt`) for the ChatGPT/Codex
subscription, `sub/anthropic` for the Claude subscription, or `sub` for both. For a plain model name such as
`gpt-5.6-luna`, subscription routes are quoted at $0 and tried first; the paid providers listed after them
are fallbacks, up to `client.max_attempts`. Remove the `sub/...` entries to never use a subscription. A model a
subscription does not offer (for example a GPT model on `sub/anthropic`) simply skips that entry. Explicit
`sub/<provider>/<model>` names still pin one subscription.

## Trace viewer and project switching

```bash
# HTML of the latest calls from W&B Weave: request, response, cost, tokens, latency
uv run llmswitchboard traces --limit 20 -o traces.html          # --project NAME to pick another project
uv run llmswitchboard traces --port 4002 -q egypt -o hits.html    # search the traces of the gateway running on that port (or --url http://host:port)
# or open http://127.0.0.1:4002/traces in a browser: a search form served by the gateway itself (no key needed from this machine)
curl -H "Authorization: Bearer $LLMSWITCHBOARD_API_KEY" 'http://127.0.0.1:4002/v1/admin/traces?q=kv+cache&since=2h'   # JSON; add &format=html for the page
uv run llmswitchboard traces -q "kv cache" --model luna --since 2h --status succeeded -o hits.html   # query: words, model, status, time, --min-cost
# Windows: prefer -o over `>` (PowerShell re-encodes redirected output); `serve --host 0.0.0.0` to reach a WSL gateway

# send NEW traces to another W&B/Weave project, no gateway restart (a separator for your work)
uv run llmswitchboard project "compiling LLM"                   # shared file; the gateway picks it up on the next call
uv run llmswitchboard project                                   # show the active project
uv run llmswitchboard project --reset                           # back to the config's project
uv run llmswitchboard project "compiling LLM" --url http://127.0.0.1:4001   # via the running gateway
```

Scopes: `--scope global` (default) is one user-level setting, `~/.config/llmswitchboard/project.json`, shared by
every gateway and directory. `--scope local` writes `gateway-data/project.json` in the current directory and
overrides global for a gateway started from that directory; `--reset --scope local` falls back to global.
`uv run llmswitchboard project` prints the active project, and each scope's value on stderr.

```bash
uv run llmswitchboard project "compiling LLM"                  # global
uv run llmswitchboard project "scratch" --scope local          # this directory only, wins over global
uv run llmswitchboard project --reset --scope local            # drop the local override
```

Another application can call the gateway directly (same `Authorization: Bearer $LLMSWITCHBOARD_API_KEY`):
`PUT /v1/admin/project` with `{"project": "compiling LLM", "scope": "global"}` (`scope` defaults to global;
`"project": null` clears that scope), and `GET /v1/admin/project` to read the project in effect.
Files can be moved with `trace.project_file` (global; or `LLMSWITCHBOARD_PROJECT_FILE`) and `trace.local_project_file`.
Choices survive restarts. Project names are 1-128 characters without `/ \ # ? % :`.
`traces` shows request/response text only when `trace.weave.content: true`.

## Claude subscription via LiteLLM proxy

Follows [LiteLLM's guide](https://docs.litellm.ai/docs/tutorials/claude_code_max_subscription).
The proxy is bundled: `uv run llmswitchboard proxy` writes the config (`anthropic/*`) and runs it.

```bash
uv add "llmswitchboard[proxy]"                      # litellm[proxy] >= 1.81.14
export LITELLM_MASTER_KEY=sk-admin-...          # choose one
uv run llmswitchboard proxy --port 4000                    # no database needed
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
local URL, the proxy is **started automatically** (needs `llmswitchboard[proxy]`; `LITELLM_MASTER_KEY`, or
else `LITELLM_PROXY_API_KEY`, is its master key; log in `gateway-data/proxy.log`) and stopped when your
Python process exits. Remote URLs are never auto-started:

```python
client.complete("sub/anthropic/claude-sonnet-4.5", [{"role": "user", "content": "Hello"}])
```

To send every direct Anthropic route through the proxy instead, enable it in the YAML config:

```yaml
subscription: {enabled: true, base_url: "http://localhost:4000"}
```

For interactive use, see [Claude Code](#claude-code). From Python: `LiteLLMTransport(subscription=SubscriptionProxy("http://localhost:4000"))`.
The proxy is also inferred from `LITELLM_PROXY_URL`. Direct Anthropic routes (chosen by the model name) then go through the proxy (`x-litellm-api-key` + `Authorization: Bearer`
OAuth token) and no `ANTHROPIC_API_KEY` is needed. Other routes are unchanged. LiteLLM reports
cost at API list prices even though Anthropic bills the subscription.

## Codex subscription

Use a ChatGPT plan that includes Codex through LiteLLM's native `chatgpt/` provider. Install the
required OAuth support and sign in once from an interactive terminal:

```bash
uv add "llmswitchboard[codex]"
uv run python -c "from litellm.llms.chatgpt.authenticator import Authenticator; Authenticator().get_access_token()"
```

The login is stored by LiteLLM under `~/.config/litellm/chatgpt/auth.json` and refreshed there.
Then pin a call to the subscription route; no `OPENAI_API_KEY` is used, and its quoted cost is zero:

```python
client.complete("sub/chatgpt/gpt-6-luna", [{"role": "user", "content": "Hello"}])
```

Use a model available to your ChatGPT plan. For a shared local gateway, `uv run llmswitchboard proxy` now also
generates `gpt-* -> chatgpt/gpt-*` and `codex-* -> chatgpt/codex-*` mappings. Sign in on the proxy
host before starting it; the proxy cannot perform the interactive device login itself. All gateway
users share that host login. ChatGPT subscription calls use the Responses API internally, while
`LLMClient.complete` uses LiteLLM's Chat Completions bridge.

## Coding agent setup

Run these Bash examples from the repository root with `uv`, `openssl`, `curl`, and the
CLI you want to use installed. Use a separate terminal for each agent. Keep each
agent and its server in the same shell so they share the generated key.

| CLI | Start command | Client base URL | Request path |
| --- | --- | --- | --- |
| [Codex CLI](#codex-cli) | `uv run llmswitchboard serve` | `http://127.0.0.1:4001/v1` | `/v1/responses` |
| [Claude Code](#claude-code) | `uv run llmswitchboard serve` | `http://127.0.0.1:4001` | `/v1/messages` |

Codex uses the native gateway's routing, tracing and optional cache. Claude Code
goes through the same gateway, which passes its requests to Anthropic unchanged and
traces them. One gateway (or tray profile) can serve both. Install their dependencies once from this checkout.

```bash
uv sync --extra server --extra codex --extra proxy
```

### Codex CLI

**1. Sign in and start the server.** For a ChatGPT subscription, use a model in the catalog that your plan supports.
The following example uses `gpt-6-luna` (`gpt-5` is no longer served and fails with `NotFoundError`). Run the login command once on the server.

```bash


uv run python -c "from litellm.llms.chatgpt.authenticator import Authenticator; Authenticator().get_access_token()"
export LLMSWITCHBOARD_API_KEY="$(openssl rand -hex 32)"
uv run llmswitchboard serve --config llmswitchboard.example.yaml &
gateway_pid=$!
```

**2. Configure the [Codex profile](https://developers.openai.com/codex/config-advanced/#profiles).** Save the following as `~/.codex/gateway.config.toml` for Codex CLI 0.163.0.
Keep the key out of version control. Remove any legacy `[profiles.gateway]` table
you added for this profile from the main Codex config before using the file.

```toml
model_provider = "llmswitchboard"
model = "sub/openai/gpt-6-luna"

[model_providers.llmswitchboard]
name = "Local gateway"
base_url = "http://127.0.0.1:4001/v1"
env_key = "LLMSWITCHBOARD_API_KEY"
wire_api = "responses"
# Optional trace tags: each "X-Trace-<key>" header becomes tag <key>.
# X-Trace-Name sets the call's name in Weave (default: llmgateway.call).
http_headers = { "X-Trace-Name" = "codex" }
```

**3. Verify authentication and launch Codex.** Wait for startup, then run these
commands in the same shell. An empty model list is expected by default. Send a
short prompt and check the server log for `POST /v1/responses` with HTTP 200.

```bash
curl -fsS -H "Authorization: Bearer $LLMSWITCHBOARD_API_KEY" http://127.0.0.1:4001/v1/models
codex --profile gateway
```

After exiting Codex, run `kill "$gateway_pid"` and `unset LLMSWITCHBOARD_API_KEY`.
Plain `codex` continues to use your default configuration.

Each request must supply `model`. Change the client model without restarting the
server. Retries use the same model ID, so a dated snapshot must be requested
explicitly. Both `sub/chatgpt/` and `sub/openai/` use the server's ChatGPT login. An unprefixed
ID such as `gpt-5` can incur API charges using the server's credentials.

**Keys:** callers on the same machine (127.0.0.1 / ::1) need no key. Other machines (`--host 0.0.0.0`) must
send `Authorization: Bearer $LLMSWITCHBOARD_API_KEY`, and `serve` refuses a non-local `--host` without that key.

By default, anyone who may call the gateway can request any eligible model.
To restrict access, pass `--model` once per allowed ID at startup.
`GET /v1/models` lists only those explicit restrictions.

The server accepts full input history with `store=false`, including function calls
and tool results. It forwards live SSE events when `stream=true`. Route fallback
stops once streaming begins. Provider support for tools and reasoning varies.
Stored conversations, background jobs, hosted MCP servers and WebSockets are
unsupported. The example config enables local metadata tracing. Optional SQLite
caching stores complete outputs including tool arguments and replays identical
requests, so leave it disabled for sensitive or side-effecting tasks.

### Claude Code

Point Claude Code at the gateway, or at a tray profile's port. Nothing else changes: Claude Code
keeps its own login (subscription or API key), and the gateway forwards each request to Anthropic
unchanged, streaming the reply back. Every request is traced like a Codex one, with its profile,
tokens, cost (free on a subscription, with the API price alongside) and, with content tracing on,
the prompt and reply. It then shows up in trace search. Token counting and Claude Code's other
calls are forwarded without being traced.

```powershell
$env:ANTHROPIC_BASE_URL = "http://127.0.0.1:4001"   # the gateway's root URL, without /v1
$env:ANTHROPIC_CUSTOM_HEADERS = "X-Trace-Name: my-project"   # optional trace tags
claude
```

On Linux or macOS, use `ANTHROPIC_BASE_URL=http://127.0.0.1:4001 claude`. To make it permanent, put
the same variables under `"env"` in `~/.claude/settings.json`. Callers on the same machine need
no gateway key. From another machine, send the key in its own header, because `Authorization`
carries Claude Code's Anthropic login:
`ANTHROPIC_CUSTOM_HEADERS="x-llmswitchboard-key: <LLMSWITCHBOARD_API_KEY>"`. Set
`LLMSWITCHBOARD_ANTHROPIC_URL` on the gateway to forward somewhere other than `https://api.anthropic.com`.

#### Through the LiteLLM proxy (alternative)

This bypasses the gateway's tracing.

**1. Start the local proxy.** This example uses a single-user proxy without
PostgreSQL. Its master key doubles as the client key. For a shared proxy, use
a scoped virtual key as described [above](#claude-subscription-via-litellm-proxy).

```bash
export LITELLM_PROXY_API_KEY="sk-$(openssl rand -hex 32)"
LITELLM_MASTER_KEY="$LITELLM_PROXY_API_KEY" uv run llmswitchboard proxy --port 4000 &
```

**2. Check the proxy and launch Claude Code.** Wait for startup, then run the
following in the same shell. The subshell keeps your usual Claude settings intact.
Use the root URL because Claude Code adds the Messages API path itself.

```bash
curl -fsS -H "Authorization: Bearer $LITELLM_PROXY_API_KEY" http://127.0.0.1:4000/v1/models
(
  unset ANTHROPIC_AUTH_TOKEN ANTHROPIC_API_KEY ANTHROPIC_MODEL
  export ANTHROPIC_BASE_URL=http://127.0.0.1:4000
  export ANTHROPIC_CUSTOM_HEADERS="x-litellm-api-key: Bearer $LITELLM_PROXY_API_KEY"
  claude
)
```

**3. Verify the subscription.** Choose **Claude account with subscription** if
prompted, complete browser sign-in, then use `/model` to select an available
Claude model. Send a short prompt and check the proxy log for a successful
`POST /v1/messages`. Claude Code supplies its own OAuth login. The custom header
authenticates to LiteLLM. You can skip `claude setup-token` for this workflow.

If Claude Code still selects API billing, check `apiKeyHelper` and authentication
variables in your user and project settings. See the
[LiteLLM subscription guide](https://docs.litellm.ai/docs/tutorials/claude_code_max_subscription).
For a 401 from either local server, check that the client and server share the
same key. Rerunning a key generation command changes the client key.

After exiting Claude Code, use `jobs` to find the proxy job, bring it to the
foreground with `fg %1` (replace `1` with its job number), and press Ctrl+C.
Run `unset LITELLM_PROXY_API_KEY` to clear the shell variable.


### Audio

The gateway also serves OpenAI's audio API, so any OpenAI SDK or `curl` can use it:
`POST /v1/audio/transcriptions` (speech to text) and `POST /v1/audio/speech` (text to speech).

```bash
curl -s http://127.0.0.1:4001/v1/audio/transcriptions -F model=whisper-1 -F file=@memo.mp3
curl -s http://127.0.0.1:4001/v1/audio/speech -H "Content-Type: application/json" \
  -d '{"model": "tts-1", "voice": "alloy", "input": "Hello"}' -o hello.mp3
```

Name the model as LiteLLM does: `whisper-1`, `gpt-4o-transcribe`, `tts-1`, `gpt-4o-mini-tts`, or
`groq/whisper-large-v3` and other `<provider>/<model>` ids. That model is called as named, without
route ranking or fallback. The gateway needs the provider's API key (`OPENAI_API_KEY`, `GROQ_API_KEY`), and
the profile's `policy.providers` must list the provider. Subscriptions don't cover audio. Uploads are
limited to 25 MB. Each call is traced with its cost and, with content tracing on, the transcript or the
spoken text; the audio itself is never stored.

**Local Whisper (free, offline).** `local/whisper-<size>` transcribes on the gateway's own machine with
[faster-whisper](https://github.com/SYSTRAN/faster-whisper): no key, no cost, and every profile allows it.
Install it with `uv sync --extra whisper`; the Windows exe includes it.

```bash
curl -s http://127.0.0.1:4001/v1/audio/transcriptions -F model=local/whisper-small -F file=@memo.mp3
```

Sizes: `tiny`, `base`, `small`, `medium`, `large-v3`, `turbo`, `distil-large-v3`, and English-only `.en`
variants. Each one downloads once from Hugging Face (tiny about 75 MB, small 0.5 GB, large-v3 3 GB) and stays
loaded, so the first call is slower. On a CPU, `small` or `turbo` is a good balance. Set
`LLMSWITCHBOARD_WHISPER_DEVICE` (`auto`, `cpu`, `cuda`), `LLMSWITCHBOARD_WHISPER_COMPUTE` (`auto`, `int8`, `float16`)
or `LLMSWITCHBOARD_WHISPER_DIR` (download folder) to tune it. Local Whisper only transcribes; speech needs a
provider model such as `tts-1`.

## Run without installing

Run every `llmswitchboard*.yaml` profile of a folder straight from this repository, in the foreground: no exe, no
service, no startup entry, nothing written outside the repository and that folder. Trace search starts on
3999 (and the subscription proxy on 4000 when a profile enables it). Ctrl+C stops them all. Only
[`uv`](https://docs.astral.sh/uv/) is needed; the first run sets up the dependencies.

```powershell
.\windows\run.ps1 -BaseDir C:\trace                # Windows; -Profiles a,b for some profiles, -Tray for the icon
```

```bash
uv run --extra server llmswitchboard run --base-dir ~/llmswitchboard   # Linux or macOS; --profile NAME for some profiles
```

The script calls `llmswitchboard run --base-dir DIR [--profile NAME ...] [--search-port N]`, which works on any system:
each profile is set up exactly as the tray and the services set it up (its own state folder, `profile` tag,
`gateway-data/profiles/<name>/server.log`), crashed ones are restarted, and their state is printed as it
changes. A profile whose port is already taken, for example by an installed tray or service, is reported as
"port in use by another program" and the others still start. To run a single config without any of this:
`uv run llmswitchboard serve --config llmswitchboard.yaml`.

## Run as a background service

```bash
uv run llmswitchboard service install --base-dir .    # Windows: one tray for every llmswitchboard*.yaml here
                                                  # Linux: one systemd user unit per llmswitchboard*.yaml + trace search
uv run llmswitchboard service status | stop | start | restart | uninstall
uv run llmswitchboard service print                    # Linux: show the units without installing
```

On Windows, `service install` adds one per-user startup entry (`HKCU\...\Run`, **no Administrator rights
needed**) that starts **one tray icon** for the `--base-dir` folder at logon, and starts it now (needs
`uv pip install -e ".[tray]"`). Run `llmswitchboard tray --base-dir C:\trace` to get the icon without installing
anything.

**Profiles.** Every `llmswitchboard*.yaml` in the folder is a profile (`*.example.yaml` is skipped). Give each its
own `server.port`. The tray runs each profile as a hidden `serve` process:

- Right-click → a profile → **Start / Stop / Restart**, its **Trace project**, **Open log**, **Open config**,
  **Open state folder**. **Start all / Stop all** act on every profile. A profile you stop stays stopped
  the next time the tray starts; **Quit** stops them all but restores them at the next start.
- **Independent traces.** Each profile runs in `gateway-data\profiles\<name>\`, so relative paths in its
  config (JSONL traces, response cache, W&B files) and its log (`server.log`) never mix with another
  profile's. Picking a trace project in one profile's menu moves only that profile. A profile with no
  pick of its own follows `llmswitchboard project` (user-wide), then its config's `trace.weave.project`.
- **One trace search, its own service.** The tray also runs `llmswitchboard search` on port **3999**
  (`--search-port N` on `tray` / `service install`; `0` turns it off): <http://127.0.0.1:3999/traces>.
  It searches every profile's traces at once and stays up even when no gateway runs. Click the icon (or
  **Open trace search**) to open it; its own menu entry starts, stops and restarts it and opens
  `gateway-data\search\search.log`. Every request is tagged `profile=<name>`; use the **Profile** box (or
  `llmswitchboard traces --profile NAME`) to narrow it down. It needs `WANDB_API_KEY` in the folder's `.env`
  (or `wandb login`). Run it without the tray with `llmswitchboard search --base-dir C:\trace --port 3999`.
  The list loads without prompts and responses (Codex sends ~1.5 MB of history per request); each
  request's content loads as you scroll to it, and search words are matched by Weave itself.
- **Older installs.** `gateway-data` was called `.llmgateway` before 2026-12-30. A folder that only has the old
  one keeps using it, and old `.llmgateway/<x>` paths in a profile's config still work. To switch, quit the
  tray, rename the folder, and install again if the app itself is inside it.
- New, edited and deleted YAML files are picked up while the tray runs. An edit to a running profile
  applies on **Restart**.

The icon is green while profiles answer, amber while one starts, red when one you started keeps crashing
(a crashed server is restarted up to 5 times). `service stop | start` stop and start the tray;
`uninstall` also removes the startup entry. `install` also removes startup entries left over from older
versions (one per port, `llmswitchboard-4001`).

`--base-dir` (default: the current directory) must hold your `llmswitchboard*.yaml` files and a `.env` with provider
keys, shared by every profile (plus `LLMSWITCHBOARD_API_KEY` if a profile's `host` lets other machines in).
On Linux, `service install` writes one systemd user unit per profile, `llmswitchboard-<profile>.service`, set up
like the tray's children: the same state folder, `profile` tag and `server.log`. It also writes
`llmswitchboard-search.service` for trace search on 3999, then enables and (re)starts them all. Units of profiles
that no longer exist are removed. Run `install` again after adding or removing a profile or changing its port;
`restart` picks up an edited profile or `.env`. `loginctl enable-linger $USER` keeps them running without a
login session.

### Linux installer

[`linux/install.sh`](linux/install.sh) installs the app and the services in one step, without root. It needs
[`uv`](https://docs.astral.sh/uv/) and a systemd user session (most desktop and server distributions; WSL with
systemd enabled).

```bash
git clone https://github.com/khalefa-ow/llmgateway && cd llmgateway
bash linux/install.sh                              # profiles in ~/llmswitchboard, app in ~/.local/share/llmswitchboard
bash linux/install.sh --config-dir /srv/trace --linger   # another folder; keep running after logout, start at boot
bash linux/install.sh --uninstall                  # removes the services and the app, keeps profiles and traces
```

It installs the exact versions in `uv.lock` into a private environment (the repository can be deleted
afterwards) with the `server`, `wandb`, `weave` and `whisper` extras (`--extras "..."` to change them, for
example adding `proxy` and `codex` for subscriptions), and links `~/.local/bin/llmswitchboard`. If the folder has no
`llmswitchboard*.yaml` yet, it writes a starter profile on port 4001 that needs no keys, plus `policy.yaml` (a copy of
`policy.example.yaml`). If
there is no `.env`, it creates an empty one that only you can read. Then it runs `llmswitchboard service install`.
Without systemd (a container, WSL without systemd) it installs the app and prints the commands to start
profiles by hand. Run it again after `git pull` to update: it reinstalls and restarts the services.

### Windows executable (no Python on the target machine)

The build machine needs Windows, `uv`, and Python. The target machine only needs the files produced by PyInstaller.

Everything for it is in [`windows/`](windows/): `build.ps1` (the build), `llmswitchboard.spec` (what PyInstaller
bundles) and `install.ps1` (the installer). Build a self-contained folder from the repository root:

```powershell
.\windows\build.ps1
```

The result is `dist\llmswitchboard\llmswitchboard.exe`. Copy the entire `dist\llmswitchboard\` folder; do not copy only the executable because its bundled DLLs and libraries are required. Add the recipient's own YAML configuration, policy files, and `.env` to a separate working directory such as `C:\trace`.

The build also creates `dist\install-windows.ps1`. Run it to install the executable and remember both the
installation folder and configuration folder in `HKCU\Software\llmswitchboard`:

```powershell
.\dist\install-windows.ps1 -ConfigDir C:\trace
```

The installer defaults to `%LOCALAPPDATA%\llmswitchboard`, registers the per-user startup service, and starts the
tray immediately when it finds a profile. Later `service` and `tray` commands reuse the remembered configuration
folder when `--base-dir` is omitted. Add `-NoService` to install files without starting the tray.

Never distribute your real `.env`: it contains credentials. Each recipient should create their own `.env`, for example:

```text
LLMSWITCHBOARD_API_KEY=replace-with-a-local-key
WANDB_API_KEY=replace-with-their-wandb-key
```

Put every profile (`llmswitchboard.yaml`, `llmswitchboard2.yaml`, …) in that folder, then install the tray startup
entry from PowerShell:

```powershell
.\llmswitchboard.exe service install --base-dir C:\trace --env-file .env
```

The tray icon then runs and controls every profile without Python. Use `service start`, `service stop`,
`service status`, or `service uninstall` with the same `--base-dir`. To add a profile, drop another
`llmswitchboard*.yaml` with its own `server.port` into the folder; the tray shows it within a few seconds.

This is a per-user startup entry in `HKCU\Software\Microsoft\Windows\CurrentVersion\Run`, not a Windows
`services.msc` service. It requires no Administrator rights and starts when that user logs in.
The tray starts with no window on Windows 11 24H2 or later. Older versions open a console window for it; closing
that window stops the tray and every gateway.
