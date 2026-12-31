"""The project was called ``llmgateway`` until 2026-12-31. What users set up under that name keeps working:
environment variables, profile files, the key header, and the startup entries that a new install replaces."""

from __future__ import annotations

import os
from pathlib import Path

NAME = "llmgateway"
ENV_PREFIX, LEGACY_ENV_PREFIX = "LLMSWITCHBOARD_", "LLMGATEWAY_"
KEY_HEADER = "x-llmgateway-key"
REGISTRY_KEY = r"Software\llmgateway"


def adopt_env() -> None:
    """Give every ``LLMGATEWAY_<X>`` its new name, unless the new name is already set."""

    for key, value in list(os.environ.items()):
        if key.startswith(LEGACY_ENV_PREFIX):
            os.environ.setdefault(ENV_PREFIX + key.removeprefix(LEGACY_ENV_PREFIX), value)


def user_file(new: Path) -> Path:
    """``new``, or the same file in the old per-user folder when only that one exists."""

    old = new.parent.with_name(NAME) / new.name
    return old if old.is_file() and not new.is_file() else new
