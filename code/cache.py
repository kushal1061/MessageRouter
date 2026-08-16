import hashlib
import json
import os
from pathlib import Path
from typing import Any, Optional

from config import CACHE_DIR


def hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def hash_text(text: str) -> str:
    return hash_bytes(text.encode("utf-8"))


def canonical_json(obj: Any) -> str:
    """Stable JSON serialization used as part of cache keys (sorted keys, no extra whitespace)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _path_for(namespace: str, key: str) -> Path:
    return CACHE_DIR / namespace / f"{key}.json"


def cache_get(namespace: str, key: str) -> Optional[dict]:
    path = _path_for(namespace, key)
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


def cache_set(namespace: str, key: str, value: dict) -> None:
    """Atomic write: write to a temp file then os.replace, so a crash mid-write can't corrupt the cache."""
    path = _path_for(namespace, key)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)
