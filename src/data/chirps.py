"""CHIRPS daily rainfall per district, via the ClimateSERV API.

Why replace NASA POWER rainfall
-------------------------------
POWER serves MERRA-2 on a 0.5 deg x 0.625 deg grid (~55 x 69 km). Sri Lanka is
small enough that this merges districts together and, worse, *compresses the
rainfall gradient*: measured against the Department of Agriculture's own
figures, POWER over-estimates the dry zone by ~41% and under-estimates the wet
zone by ~31%, retaining only about a quarter of the true cross-district range
(D-02).

CHIRPS - Climate Hazards Group InfraRed Precipitation with Stations - blends
satellite estimates with ground gauge data at **0.05 deg (~5.5 km)**, roughly
100x the areal resolution, and is built for agricultural and drought
monitoring. Validated against the same official figures on five contrasting
districts, its regression slope against official rainfall is **1.004** versus
POWER's 0.396: CHIRPS reproduces the true spatial gradient almost exactly.

CHIRPS runs high in absolute terms (a positive bias against the DoA figures),
so it is used for *relative* rainfall - how this district-season compares with
its own norm and with other districts - not as an absolute measurement. That is
the same discipline applied to POWER in D-02, but on a series that actually
preserves the structure.

Rainfall only. CHIRPS is a precipitation product; temperature and humidity
continue to come from POWER, where the coarse grid matters far less because
temperature fields are smooth.

Run directly::

    python -m src.data.chirps                 # all districts, cached and resumable
    python -m src.data.chirps Kurunegala      # one district
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd
import requests

from src.config import CFG, resolve
from src.data.districts import DISTRICT_NAMES
from src.data.spatial import load_district_shapes

API = "https://climateserv.servirglobal.net/api"
CHIRPS_DATATYPE = 0      # UCSB CHIRPS rainfall
INTERVAL_DAILY = 0
OPERATION_AVERAGE = 5    # spatial mean over the polygon

# ClimateSERV rejects very large geometries, and a district outline of ~1,500
# vertices carries no useful extra information at a 5.5 km grid.
MAX_VERTICES = 60

# Requests are chunked; a whole 45-year request times out.
CHUNK_YEARS = 5

# CHIRPS uses a large negative sentinel for no-data.
MISSING_BELOW = -1.0


class ChirpsError(RuntimeError):
    """A ClimateSERV request failed or returned nothing usable."""


def _cache_path(district: str) -> Path:
    return resolve("raw_chirps") / f"{district.replace(' ', '_')}.csv"


def simplified_polygon(district: str, max_vertices: int = MAX_VERTICES) -> dict:
    """District outline, decimated to a vertex count the API accepts.

    Uses the largest polygon of a multi-part district, so small offshore
    islands do not replace the mainland outline.
    """
    shapes = load_district_shapes()
    largest = max(shapes[district], key=lambda polygon: len(polygon[0]))
    ring = list(largest[0])

    step = max(1, len(ring) // max_vertices)
    reduced = ring[::step]
    if reduced[0] != reduced[-1]:
        reduced.append(reduced[0])

    return {"type": "Polygon", "coordinates": [[[round(x, 4), round(y, 4)] for x, y in reduced]]}


def _request_chunk(geometry: dict, start_year: int, end_year: int, timeout: int = 180) -> list[dict]:
    """Submit one date-range request and poll until the result is ready."""
    response = requests.get(
        f"{API}/submitDataRequest/",
        params={
            "datatype": CHIRPS_DATATYPE,
            "begintime": f"01/01/{start_year}",
            "endtime": f"12/31/{end_year}",
            "intervaltype": INTERVAL_DAILY,
            "operationtype": OPERATION_AVERAGE,
            "geometry": json.dumps(geometry),
        },
        timeout=timeout,
    )
    response.raise_for_status()
    payload = response.json()
    job_id = payload[0] if isinstance(payload, list) else payload

    for _ in range(200):
        progress = requests.get(f"{API}/getDataRequestProgress/", params={"id": job_id}, timeout=60).json()
        if isinstance(progress, list) and progress and progress[0] == 100:
            break
        if isinstance(progress, list) and progress and progress[0] < 0:
            raise ChirpsError(f"ClimateSERV reported failure for job {job_id}")
        time.sleep(2)
    else:
        raise ChirpsError(f"job {job_id} did not complete in time")

    data = requests.get(f"{API}/getDataFromRequest/", params={"id": job_id}, timeout=timeout).json()
    rows = data.get("data", [])
    if not rows:
        raise ChirpsError(f"job {job_id} returned no rows")
    return rows


def fetch_district(district: str, *, force: bool = False, verbose: bool = True) -> pd.DataFrame:
    """One district's CHIRPS daily rainfall series, cached and extended in place.

    Incremental by design. When the configured period grows - as it does when a
    new season becomes forecastable - only the missing tail is requested and
    appended, rather than re-downloading four decades to gain one year.
    """
    path = _cache_path(district)
    first_year = int(CFG["period"]["power_first_date"][:4])
    last_year = CFG["period"]["last_year"]

    existing: pd.DataFrame | None = None
    if path.exists() and not force:
        existing = pd.read_csv(path, parse_dates=["date"])
        cached_to = existing["date"].max().year
        if cached_to >= last_year:
            return existing
        first_year = cached_to + 1          # fetch only what is missing
        if verbose:
            print(f"    {district}: extending cache {cached_to} -> {last_year}", flush=True)

    geometry = simplified_polygon(district)

    collected: list[dict] = []
    for start in range(first_year, last_year + 1, CHUNK_YEARS):
        end = min(start + CHUNK_YEARS - 1, last_year)
        for attempt in range(3):
            try:
                collected.extend(_request_chunk(geometry, start, end))
                break
            except (requests.RequestException, ChirpsError) as exc:
                if attempt == 2:
                    raise ChirpsError(f"{district} {start}-{end}: {exc}") from exc
                time.sleep(5 * (attempt + 1))
        if verbose:
            print(f"    {district}: {start}-{end} ok ({len(collected):,d} days)", flush=True)

    frame = pd.DataFrame(
        {
            "district": district,
            "date": pd.to_datetime([row["isodate"] for row in collected], format="%m/%d/%Y"),
            "CHIRPS_RAIN": [row["raw_value"] for row in collected],
        }
    )
    frame.loc[frame["CHIRPS_RAIN"] < MISSING_BELOW, "CHIRPS_RAIN"] = pd.NA
    if existing is not None:
        frame = pd.concat([existing, frame], ignore_index=True)
    frame = frame.drop_duplicates("date").sort_values("date").reset_index(drop=True)
    frame.to_csv(path, index=False)
    return frame


def fetch_all(*, force: bool = False, verbose: bool = True) -> pd.DataFrame:
    """Populate the cache for all 25 districts and write the combined series."""
    frames = []
    for index, district in enumerate(DISTRICT_NAMES, start=1):
        cached = _cache_path(district).exists() and not force
        frame = fetch_district(district, force=force, verbose=verbose and not cached)
        frames.append(frame)
        if verbose:
            state = "cached" if cached else "downloaded"
            print(f"[{index:2d}/25] {district:<14} {state:<11} {len(frame):>6,d} days", flush=True)

    combined = pd.concat(frames, ignore_index=True)
    output = resolve("interim") / "chirps_daily.csv"
    combined.to_csv(output, index=False)
    if verbose:
        print(f"\nWritten -> {output}")
    return combined


def _main(argv: list[str]) -> int:
    if argv:
        frame = fetch_district(argv[0])
        print(f"{argv[0]}: {len(frame):,d} days, "
              f"{frame['date'].min():%Y-%m-%d} to {frame['date'].max():%Y-%m-%d}")
    else:
        fetch_all()
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
