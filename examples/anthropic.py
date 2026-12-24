import os
from pathlib import Path

from llmgateway import build_client

root = Path(__file__).resolve().parent.parent

# Send the proxy's upstream traffic straight to Anthropic, not through the Weave Router.
for var in ("ANTHROPIC_BASE_URL", "ANTHROPIC_CUSTOM_HEADERS"):
    os.environ.pop(var, None)

# build_client loads .env (existing environment variables win) and reads llmgateway.yaml.
client = build_client(root / "llmgateway.yaml", env_file=root / ".env")

# .env has no proxy key: pick one. Without a database both must be the same value.
os.environ.setdefault("LITELLM_MASTER_KEY", "sk-admin-xxxx")
os.environ.setdefault("LITELLM_PROXY_API_KEY", os.environ["LITELLM_MASTER_KEY"])

result = client.complete("sub/anthropic/claude-sonnet-5-5", [{"role": "user", "content": "Hi"}])
print(result.content)
