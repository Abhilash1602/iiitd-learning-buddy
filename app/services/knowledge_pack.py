"""Read-only access to the shareable knowledge pack (see scripts/build_knowledge_pack.py).

The runtime reads institutional data only from here. Files are parsed once and
cached in memory, keyed by modification time, so a rebuilt pack is picked up
without a restart and requests no longer re-read CSVs from disk.
"""

from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

from app.core.config import PROJECT_ROOT, settings

logger = logging.getLogger(__name__)

_LEGACY_DIR = PROJECT_ROOT / "data" / "processed"


@lru_cache(maxsize=1)
def data_dir() -> Path:
    """The knowledge pack directory, or data/processed for a maintainer without a pack."""
    pack = Path(settings.KNOWLEDGE_PACK_DIR)
    if (pack / "manifest.json").exists():
        return pack
    logger.warning("Knowledge pack not found at %s; falling back to %s", pack, _LEGACY_DIR)
    return _LEGACY_DIR


def pack_path(filename: str) -> Path:
    return data_dir() / filename


@lru_cache(maxsize=64)
def _read_csv_cached(path: str, mtime: float) -> pd.DataFrame:
    return pd.read_csv(path).fillna("")


@lru_cache(maxsize=16)
def _read_json_cached(path: str, mtime: float) -> Any:
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def read_csv(filename: str) -> pd.DataFrame:
    """Return a copy of a pack CSV (empty frame when the file is absent)."""
    path = pack_path(filename)
    if not path.exists():
        return pd.DataFrame()
    return _read_csv_cached(str(path), path.stat().st_mtime).copy()


def read_json(filename: str, default: Any = None) -> Any:
    path = pack_path(filename)
    if not path.exists():
        return {} if default is None else default
    try:
        return _read_json_cached(str(path), path.stat().st_mtime)
    except Exception as error:
        logger.warning("Could not read %s: %s", path, error)
        return {} if default is None else default


def manifest() -> dict[str, Any]:
    data = read_json("manifest.json")
    return data if isinstance(data, dict) else {}
