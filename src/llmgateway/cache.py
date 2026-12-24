"""Opt-in SQLite response cache.

The cache stores model responses. Do not enable it for data that must not persist on disk
(e.g. sealed test sets or credentials embedded in prompts).
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any


def _stable_default(obj: Any) -> Any:
    if hasattr(obj, "model_json_schema"):  # pydantic model class used as response_format
        return {"__schema__": obj.model_json_schema()}
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    return repr(obj)


def stable_hash(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, default=_stable_default, ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


class ResponseCache:
    def __init__(self, path: str | Path, ttl_seconds: float | None = None) -> None:
        self.path = Path(path).expanduser()
        self.ttl_seconds = ttl_seconds
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, created REAL, value TEXT)"
        )
        self._conn.commit()

    def get(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT created, value FROM responses WHERE key = ?", (key,)
            ).fetchone()
        if row is None:
            return None
        created, value = row
        if self.ttl_seconds is not None and time.time() - created > self.ttl_seconds:
            return None
        return json.loads(value)

    def put(self, key: str, value: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO responses (key, created, value) VALUES (?, ?, ?)",
                (key, time.time(), json.dumps(value)),
            )
            self._conn.commit()

    def clear(self) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM responses")
            self._conn.commit()

    def close(self) -> None:
        self._conn.close()
