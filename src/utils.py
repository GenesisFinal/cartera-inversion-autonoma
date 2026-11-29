"""Shared path, JSON I/O, and timezone utilities."""

from __future__ import annotations

import json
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


def save_json(path: Path, payload: Any, indent: int = 2) -> None:
    """Atomically write JSON with UTF-8 encoding."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=indent, ensure_ascii=False, default=str), encoding="utf-8")
    os.replace(tmp_path, path)


def load_config(name: str) -> Any:
    """Load a JSON config file from config/."""
    return load_json(CONFIG_DIR / name, default={})
