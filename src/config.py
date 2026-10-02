"""Loads ``config.yaml`` and resolves its paths against the project root.

Import ``CFG`` anywhere; it is read once per process.
"""

from __future__ import annotations

import datetime as dt
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"


@lru_cache(maxsize=1)
def load_config(path: Path | None = None) -> dict[str, Any]:
    """Read ``config.yaml`` once and return it as a plain dict."""
    with open(path or CONFIG_PATH, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


CFG: dict[str, Any] = load_config()


def resolve(key: str) -> Path:
    """Absolute path for a ``paths:`` entry, creating the directory if needed.

    >>> resolve("raw_power").name
    'power'
    """
    try:
        relative = CFG["paths"][key]
    except KeyError as exc:
        raise KeyError(f"unknown path key {key!r}; known keys: {sorted(CFG['paths'])}") from exc
    path = PROJECT_ROOT / relative
    path.mkdir(parents=True, exist_ok=True)
    return path


def season_window(season: str, year: int, *, to_cutoff: bool = False) -> tuple[dt.date, dt.date]:
    """Calendar dates of a cultivation season.

    ``year`` labels the season: Maha 2024 is the 2024/25 Maha season, which
    spans a year boundary. ``to_cutoff=True`` truncates the window at the
    mid-season cut-off, giving the weather actually observable at forecast time.

    >>> season_window("Maha", 2024)
    (datetime.date(2024, 10, 1), datetime.date(2025, 3, 31))
    >>> season_window("Maha", 2024, to_cutoff=True)
    (datetime.date(2024, 10, 1), datetime.date(2024, 12, 31))
    >>> season_window("Yala", 2024)
    (datetime.date(2024, 4, 1), datetime.date(2024, 9, 30))
    """
    try:
        spec = CFG["seasons"][season]
    except KeyError as exc:
        raise KeyError(f"unknown season {season!r}; expected one of {sorted(CFG['seasons'])}") from exc

    start_spec = spec["start"]
    end_spec = spec["midseason_cutoff"] if to_cutoff else spec["end"]

    start = dt.date(year + start_spec["year_offset"], start_spec["month"], start_spec["day"])
    end = dt.date(year + end_spec["year_offset"], end_spec["month"], end_spec["day"])
    if end < start:
        raise ValueError(f"{season} {year}: window ends ({end}) before it starts ({start})")
    return start, end


SEASONS: tuple[str, ...] = tuple(CFG["seasons"])
SEED: int = CFG["project"]["random_seed"]
TARGET: str = CFG["project"]["target"]
