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


# Files derived from IIITD grade, placement, resume and Superset records. They are never
# committed: the maintainer's build writes them to <pack>/private/ (gitignored), and a public
# clone falls back to the synthetic look-alikes in <pack>/sample/ (scripts/make_sample_pack.py).
PRIVATE_FILES = (
    "company_placement_stats.csv",
    "company_skill_signals.csv",
    "placed_skill_profile.csv",
    "course_cohort_stats.csv",
    "course_coenrollment.csv",
    "grades_review.csv",
    "project_list.csv",
    "superset_company_data.csv",
    "trajectory_stats.json",
)
PRIVATE_SUBDIR = "private"
SAMPLE_SUBDIR = "sample"


def pack_path(filename: str) -> Path:
    """Where to read ``filename``: the private copy, the pack itself, then the synthetic sample."""
    base = data_dir()
    if filename in PRIVATE_FILES:
        for candidate in (base / PRIVATE_SUBDIR / filename, base / filename, base / SAMPLE_SUBDIR / filename):
            if candidate.exists():
                return candidate
    return base / filename


def data_source() -> str:
    """'private' when the real institutional aggregates are present, 'sample' when the app runs on
    synthetic data (a public clone), 'partial' for a mix."""
    sources = {pack_path(name).parent.name == SAMPLE_SUBDIR for name in PRIVATE_FILES if pack_path(name).exists()}
    if not sources:
        return "missing"
    if sources == {True}:
        return "sample"
    return "private" if sources == {False} else "partial"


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
