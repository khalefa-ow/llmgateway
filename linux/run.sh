#!/usr/bin/env bash
# Run llmgateway straight from this repository, without installing anything: no services, no files
# outside the repository and the profile folder. Every llmgateway*.yaml profile in the folder starts in
# this terminal, with trace search on port 3999; Ctrl+C stops them all. uv sets up the dependencies on
# the first run (it may take a minute).
#
#   linux/run.sh                         # profiles in the current folder
#   linux/run.sh ~/llmgateway            # profiles in another folder
#   linux/run.sh ~/llmgateway --profile llmgateway1 --profile llmgateway2   # only some profiles
#   EXTRAS="server whisper" linux/run.sh # choose the optional parts (default: server wandb weave whisper)
#
# Each profile logs to <folder>/.llmgateway/profiles/<profile>/server.log. A profile whose port is
# already taken (for example by the installed services) is reported as "port in use by another program".
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE="."
if [ $# -gt 0 ] && [ "${1#-}" = "$1" ]; then BASE="$1"; shift; fi
BASE="$(cd "$BASE" && pwd)"

for dir in "$HOME/.local/bin" "$HOME/.cargo/bin"; do  # where uv's own installer puts it, if not on PATH yet
    if ! command -v uv >/dev/null 2>&1 && [ -x "$dir/uv" ]; then PATH="$dir:$PATH"; fi
done
if ! command -v uv >/dev/null 2>&1; then
    echo "error: uv is required: curl -LsSf https://astral.sh/uv/install.sh | sh  (then open a new shell)" >&2
    exit 1
fi

# A checkout shared with Windows (WSL on /mnt/c) has a Windows .venv: leave it alone, use a Linux one.
if [ -z "${UV_PROJECT_ENVIRONMENT:-}" ] && [ -d "$REPO/.venv/Scripts" ]; then
    export UV_PROJECT_ENVIRONMENT="${XDG_CACHE_HOME:-$HOME/.cache}/llmgateway/venv"
fi

extra_args=()
for extra in ${EXTRAS:-server wandb weave whisper}; do extra_args+=(--extra "$extra"); done
# `uv run` adds missing packages but never removes any, so other extras already installed stay.
exec uv run --project "$REPO" "${extra_args[@]}" llmgateway run --base-dir "$BASE" "$@"
