"""SQLite-backed LLM response cache keyed by SHA-256 of request parameters."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agentpitwall.llm.base import LLMRequest, LLMResponse


@dataclass
class CacheStats:
    """In-memory counters for cache effectiveness."""

    hits: int = 0
    misses: int = 0

    @property
    def total(self) -> int:
        return self.hits + self.misses

    @property
    def hit_rate(self) -> float:
        if self.total == 0:
            return 0.0
        return self.hits / self.total


def build_cache_key(
    provider: str, request: LLMRequest, extra_params: dict[str, Any] | None = None
) -> str:
    """Return a deterministic SHA-256 key for `(provider, model, messages, params)`."""
    payload = {
        "provider": provider,
        "model": request.model,
        "messages": request.messages,
        "params": {
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            "json_mode": request.json_mode,
            "seed": request.seed,
            **(extra_params or {}),
        },
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


class SQLiteCache:
    """Thread-safe persistent SQLite cache for normalized LLM responses."""

    def __init__(self, path: str | Path = ".agentpitwall/cache.sqlite") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.stats = CacheStats()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS llm_cache (
                cache_key TEXT PRIMARY KEY,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                response_json TEXT NOT NULL,
                simulated INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            )
            """
        )
        self._conn.commit()

    def get(self, key: str) -> LLMResponse | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT response_json FROM llm_cache WHERE cache_key = ?",
                (key,),
            ).fetchone()
            if row is None:
                self.stats.misses += 1
                return None
            self.stats.hits += 1
        data = json.loads(row[0])
        response = LLMResponse.model_validate(data)
        return response.model_copy(update={"cache_hit": True, "retries": 0})

    def set(self, key: str, response: LLMResponse) -> None:
        now = datetime.now(timezone.utc).isoformat()
        payload = response.model_copy(update={"cache_hit": False}).model_dump_json()
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO llm_cache
                (cache_key, provider, model, response_json, simulated, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    key,
                    response.provider,
                    response.model,
                    payload,
                    1 if response.simulated else 0,
                    now,
                ),
            )
            self._conn.commit()

    def count(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) FROM llm_cache").fetchone()
            return int(row[0]) if row else 0

    def clear(self) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM llm_cache")
            self._conn.commit()
            self.stats = CacheStats()

    def close(self) -> None:
        with self._lock:
            self._conn.close()
