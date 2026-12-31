"""Call a small Codex model through a ChatGPT subscription.

One-time setup:
  uv add "llmswitchboard[codex]"
  uv run python -c "from litellm.llms.chatgpt.authenticator import Authenticator; Authenticator().get_access_token()"

Run with: uv run python examples/codex.py
"""

import os
from pathlib import Path

from llmswitchboard import build_client

root = Path(__file__).resolve().parent.parent

# build_client loads .env (existing environment variables win) and reads your llmswitchboard.yaml
# (a copy of llmswitchboard.example.yaml), or the example itself if there is no copy.
# Codex subscription authentication comes from LiteLLM's saved ChatGPT OAuth login, not an API key.
config = root / "llmswitchboard.yaml" if (root / "llmswitchboard.yaml").exists() else root / "llmswitchboard.example.yaml"
client = build_client(config, env_file=root / ".env")

# Luna is the most efficient current subscription model for focused tasks. Override with
# CODEX_MODEL if your plan or workspace exposes a different catalog.
model = os.environ.get("CODEX_MODEL", "gpt-6-luna")
result = client.complete(
    f"sub/openai/{model}",
    [{"role": "user", "content": "Reply with exactly: Hi"}],
)
print(result.content)
