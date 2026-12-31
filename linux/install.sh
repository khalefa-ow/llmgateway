#!/usr/bin/env bash
# Install llmswitchboard on Linux and run every gateway profile in the background.
#
#   linux/install.sh                        # app in ~/.local/share/llmswitchboard, profiles in ~/llmswitchboard
#   linux/install.sh --config-dir /srv/trace --linger
#   linux/install.sh --uninstall            # stop and remove the app; profiles, .env and traces stay
#
# What it does:
#   1. installs the locked dependencies into a private virtual environment with uv (no root needed);
#   2. links ~/.local/bin/llmswitchboard to it;
#   3. creates the profile folder, with a starter llmswitchboard.yaml and an empty .env (mode 600) if missing;
#   4. runs `llmswitchboard service install`: one systemd user unit per llmswitchboard*.yaml profile
#      (llmswitchboard-<profile>.service) plus llmswitchboard-search.service (trace search on port 3999).
# Run it again after pulling a new version: it reinstalls and restarts the services.
set -euo pipefail

SOURCE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
INSTALL_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/llmswitchboard"
CONFIG_DIR="$HOME/llmswitchboard"
# The project's old name: keep using an existing profile folder.
if [ ! -d "$CONFIG_DIR" ] && [ -d "$HOME/llmgateway" ]; then CONFIG_DIR="$HOME/llmgateway"; fi
BIN_DIR="$HOME/.local/bin"
EXTRAS="server wandb weave whisper"
SERVICE=1
LINGER=0
UNINSTALL=0

usage() {
    sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'
    cat <<EOF

Options:
  --config-dir DIR    folder holding llmswitchboard*.yaml profiles and .env (default: $CONFIG_DIR)
  --install-dir DIR   where the app goes (default: $INSTALL_DIR)
  --extras "LIST"     optional parts to install (default: "$EXTRAS"; add proxy for the Claude
                      subscription proxy, codex for the ChatGPT login; drop whisper to skip local Whisper)
  --no-service        install the app only; start profiles yourself with: llmswitchboard serve --config ...
  --linger            keep the services running after you log out and start them at boot
                      (loginctl enable-linger; may ask for your password)
  --uninstall         stop and remove the services and the app (profiles, .env and traces are kept)
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --config-dir) CONFIG_DIR="$2"; shift 2 ;;
        --install-dir) INSTALL_DIR="$2"; shift 2 ;;
        --extras) EXTRAS="$2"; shift 2 ;;
        --no-service) SERVICE=0; shift ;;
        --linger) LINGER=1; shift ;;
        --uninstall) UNINSTALL=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown option: $1 (see --help)" >&2; exit 2 ;;
    esac
done

VENV="$INSTALL_DIR/venv"
APP="$VENV/bin/llmswitchboard"
has_systemd() { command -v systemctl >/dev/null 2>&1 && systemctl --user show-environment >/dev/null 2>&1; }

if [ "$UNINSTALL" = 1 ]; then
    if [ -x "$APP" ] && has_systemd; then
        "$APP" service uninstall || true
    fi
    [ -L "$BIN_DIR/llmswitchboard" ] && rm -f "$BIN_DIR/llmswitchboard"
    rm -rf "$VENV"
    rmdir "$INSTALL_DIR" 2>/dev/null || true
    echo "removed the app from $INSTALL_DIR; your profiles, .env and traces in $CONFIG_DIR are untouched"
    exit 0
fi

for dir in "$HOME/.local/bin" "$HOME/.cargo/bin"; do  # where uv's own installer puts it, if not on PATH yet
    if ! command -v uv >/dev/null 2>&1 && [ -x "$dir/uv" ]; then PATH="$dir:$PATH"; fi
done
if ! command -v uv >/dev/null 2>&1; then
    echo "error: uv is required. Install it, open a new shell, and run this again:" >&2
    echo "  curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
    exit 1
fi
[ -f "$SOURCE_DIR/pyproject.toml" ] || { echo "error: run this from the llmswitchboard repository (linux/install.sh)" >&2; exit 1; }

# 1. The app: the exact versions in uv.lock, installed (not linked) into a private environment,
#    so the repository can be moved or deleted afterwards.
echo "installing llmswitchboard into $VENV (extras: $EXTRAS)"
extra_args=()
for extra in $EXTRAS; do extra_args+=(--extra "$extra"); done
mkdir -p "$INSTALL_DIR"
(cd "$SOURCE_DIR" && UV_PROJECT_ENVIRONMENT="$VENV" uv sync --frozen --no-dev --no-editable "${extra_args[@]}")
"$APP" --help >/dev/null

# 2. On PATH.
mkdir -p "$BIN_DIR"
ln -sfn "$APP" "$BIN_DIR/llmswitchboard"
case ":$PATH:" in
    *":$BIN_DIR:"*) ;;
    *) echo "note: add $BIN_DIR to PATH to run 'llmswitchboard' directly (e.g. in ~/.bashrc: export PATH=\"$BIN_DIR:\$PATH\")" ;;
esac

# 3. The profile folder.
mkdir -p "$CONFIG_DIR"
shopt -s nullglob
profiles=("$CONFIG_DIR"/llmswitchboard*.yaml "$CONFIG_DIR"/llmswitchboard*.yml "$CONFIG_DIR"/llmgateway*.yaml "$CONFIG_DIR"/llmgateway*.yml)
shopt -u nullglob
if [ ${#profiles[@]} -eq 0 ]; then
    # Works with nothing set up: no keys, no W&B, no subscription. Edit it, or add more llmswitchboard*.yaml.
    [ -f "$CONFIG_DIR/policy.yaml" ] || cp "$SOURCE_DIR/policy.example.yaml" "$CONFIG_DIR/policy.yaml"
    cat > "$CONFIG_DIR/llmswitchboard.yaml" <<'EOF'
# A gateway profile: one llmswitchboard*.yaml = one gateway on its own port. Full reference:
# llmswitchboard.example.yaml in the repository. Keys go in .env next to this file, never here.
server:
  host: 127.0.0.1      # 0.0.0.0 to accept other machines (then set LLMSWITCHBOARD_API_KEY in .env)
  port: 4001

policy_file: policy.yaml
# policy:
#   providers: [sub/openai, openai, anthropic, openrouter]   # sub/... = ChatGPT or Claude subscription

trace:
  enabled: true
  path: gateway-data/traces.jsonl   # this profile's folder: gateway-data/profiles/<profile>/
  print_cost: true
  # wandb: true                    # needs WANDB_API_KEY in .env
EOF
    echo "created a starter profile: $CONFIG_DIR/llmswitchboard.yaml (port 4001) and policy.yaml"
fi
if [ ! -f "$CONFIG_DIR/.env" ]; then
    (umask 077 && cat > "$CONFIG_DIR/.env" <<'EOF'
# Keys for the gateway, one NAME=value per line. Kept private (mode 600); never commit this file.
# LLMSWITCHBOARD_API_KEY=      needed only if a profile listens on another address than 127.0.0.1
# OPENAI_API_KEY=
# ANTHROPIC_API_KEY=
# OPENROUTER_API_KEY=
# WANDB_API_KEY=
EOF
    )
    echo "created $CONFIG_DIR/.env (empty; add your provider keys there)"
fi

# 4. The services.
if [ "$SERVICE" = 0 ]; then
    echo "done (no service). Start a profile with: llmswitchboard serve --config $CONFIG_DIR/llmswitchboard.yaml"
    exit 0
fi
if ! has_systemd; then
    echo "note: no systemd user session here (e.g. WSL without systemd, or a container), so nothing was" >&2
    echo "registered. Start profiles yourself:  llmswitchboard serve --config $CONFIG_DIR/<profile>.yaml" >&2
    echo "and trace search with:               llmswitchboard search --base-dir $CONFIG_DIR" >&2
    exit 0
fi
"$APP" service install --base-dir "$CONFIG_DIR"
if [ "$LINGER" = 1 ]; then
    loginctl enable-linger "$USER" && echo "services keep running after logout and start at boot"
fi

echo
echo "installed. Profiles in $CONFIG_DIR run as systemd user services:"
systemctl --user list-units --no-pager --no-legend 'llmswitchboard-*' || true
echo
echo "  trace search:  http://127.0.0.1:3999"
echo "  status:        llmswitchboard service status"
echo "  after editing a profile or .env:  llmswitchboard service restart"
echo "  after adding or removing a profile, or changing its port:  llmswitchboard service install --base-dir $CONFIG_DIR"
echo "  logs:          $CONFIG_DIR/gateway-data/profiles/<profile>/server.log"
