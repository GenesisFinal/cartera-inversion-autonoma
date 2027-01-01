"""Shared path, JSON I/O, and timezone utilities."""

from __future__ import annotations

import json
import math
import os
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT_DIR / "config"
DATA_DIR = ROOT_DIR / "data"
PROMPTS_DIR = ROOT_DIR / "prompts"

ART_TZ = ZoneInfo("America/Argentina/Buenos_Aires")


def now_art() -> datetime:
    """Return current timezone-aware datetime in Buenos Aires (ART)."""
    return datetime.now(ART_TZ)


def ensure_dirs() -> None:
    """Ensure standard runtime directories exist."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    PROMPTS_DIR.mkdir(parents=True, exist_ok=True)


def load_json(path: Path, default: Any = None) -> Any:
    """Load JSON safely from path or return default if missing/corrupt."""
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def sanitize_json_value(obj: Any) -> Any:
    """Recursively convert non-finite floats (NaN/Infinity) to None for strict RFC-8259 JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_json_value(v) for v in obj]
    if isinstance(obj, tuple):
        return [sanitize_json_value(v) for v in obj]
    return obj


def save_json(path: Path, payload: Any, indent: int = 2) -> None:
    """Atomically write strict RFC-8259 JSON (no NaN/Infinity) with UTF-8 encoding."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    clean = sanitize_json_value(payload)
    tmp_path.write_text(
        json.dumps(clean, indent=indent, ensure_ascii=False, allow_nan=False, default=str),
        encoding="utf-8",
    )
    os.replace(tmp_path, path)


def load_config(name: str) -> Any:
    """Load a JSON config file from config/."""
    return load_json(CONFIG_DIR / name, default={})
