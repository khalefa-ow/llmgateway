"""Where the gateway keeps its own files (traces, cache, logs, tray settings)."""

from __future__ import annotations

from pathlib import Path

STATE_DIR = "gateway-data"
LEGACY_STATE_DIR = ".llmgateway"  # the name before 2026-12-30; still used where it already exists


def state_folder(base: str | Path = ".") -> Path:
    """``<base>/gateway-data``, or ``<base>/.llmswitchboard`` when only that older folder exists."""

    folder, legacy = Path(base) / STATE_DIR, Path(base) / LEGACY_STATE_DIR
    return legacy if legacy.is_dir() and not folder.is_dir() else folder
