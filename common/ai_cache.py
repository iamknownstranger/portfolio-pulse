"""Bounded local DuckDB cache for JSON-compatible results and embeddings."""
import hashlib
import json
import time
from pathlib import Path
from threading import Lock

import duckdb


def cache_key(namespace, payload):
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False,
    )
    return f"{namespace}:{hashlib.sha256(encoded.encode()).hexdigest()}"


class AICache:
    def __init__(self, path=None, max_entries=512, ttl_seconds=3600):
        if max_entries < 1 or ttl_seconds <= 0:
            raise ValueError("max_entries and ttl_seconds must be positive")
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self.hits = 0
        self.misses = 0
        self._lock = Lock()
        try:
            if path is not None:
                Path(path).parent.mkdir(parents=True, exist_ok=True)
            self._db = self._connect(str(path) if path is not None else ":memory:")
        except (OSError, duckdb.Error):
            self._db = self._connect(":memory:")

    @staticmethod
    def _connect(path):
        db = duckdb.connect(path, config={"enable_external_access": "false", "threads": "1"})
        try:
            db.execute("""
                CREATE TABLE IF NOT EXISTS ai_cache_entries (
                    key VARCHAR PRIMARY KEY, value VARCHAR NOT NULL,
                    expires DOUBLE NOT NULL, accessed DOUBLE NOT NULL
                )
            """)
        except Exception:
            db.close()
            raise
        return db

    def get(self, key):
        with self._lock:
            now = time.time()
            row = self._db.execute(
                "SELECT value, expires FROM ai_cache_entries WHERE key = ?", [key],
            ).fetchone()
            if row is None or row[1] <= now:
                if row is not None:
                    self._db.execute("DELETE FROM ai_cache_entries WHERE key = ?", [key])
                self.misses += 1
                return None
            self._db.execute("UPDATE ai_cache_entries SET accessed = ? WHERE key = ?", [now, key])
            self.hits += 1
            return json.loads(row[0])

    def set(self, key, value):
        encoded = json.dumps(value, allow_nan=False)
        with self._lock:
            now = time.time()
            self._db.execute("DELETE FROM ai_cache_entries WHERE expires <= ?", [now])
            self._db.execute(
                "INSERT OR REPLACE INTO ai_cache_entries VALUES (?, ?, ?, ?)",
                [key, encoded, now + self.ttl_seconds, now],
            )
            self._db.execute("""
                DELETE FROM ai_cache_entries WHERE key IN (
                    SELECT key FROM ai_cache_entries ORDER BY accessed DESC, key DESC OFFSET ?
                )
            """, [self.max_entries])

    def close(self):
        with self._lock:
            self._db.close()
