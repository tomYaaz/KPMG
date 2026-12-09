"""Catalog sentence vectors on disk. A question is never written."""

from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path


def load_catalog_vectors(path: Path, allowed: set[str] | None = None) -> dict[str, list[float]]:
    """Load sentence vectors. Keys outside the catalog are dropped."""
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(raw, dict):
        return {}
    loaded: dict[str, list[float]] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or (allowed is not None and key not in allowed):
            continue
        if not isinstance(value, list) or not value:
            continue
        if not all(isinstance(item, (int, float)) for item in value):
            continue
        loaded[key] = [float(item) for item in value]
    return loaded


def save_catalog_vector(path: Path, text: str, vector: list[float], allowed: set[str]) -> None:
    """Store one catalog sentence. Any other text, including a question, is ignored."""
    if not text or text not in allowed or not vector:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(path.name + ".lock")
    with lock_path.open("a", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            current = load_catalog_vectors(path, allowed)
            current[text] = [float(item) for item in vector]
            temporary = path.with_name(path.name + ".tmp")
            temporary.write_text(json.dumps(current, ensure_ascii=False), encoding="utf-8")
            os.replace(temporary, path)
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
