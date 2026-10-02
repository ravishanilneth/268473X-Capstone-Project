"""Maps districts onto the MERRA-2 grid that NASA POWER serves.

Why this module exists
----------------------
A single centroid request per district is not good enough here. NASA POWER
serves MERRA-2 on a 0.5 deg latitude x 0.625 deg longitude grid (~55 x 69 km at
this latitude), and Sri Lanka is small enough that six groups of district
centroids fall inside the *same* grid cell and therefore receive byte-identical
weather:

    Ampara + Badulla + Monaragala, Batticaloa + Polonnaruwa, Colombo + Gampaha,
    Kandy + Matale, Kegalle + Nuwara Eliya, Mullaitivu + Vavuniya

Twenty-five districts collapsed to eighteen distinct series. Ampara is coastal
dry zone and Badulla is highland, so that is not a limitation worth a footnote -
it is a defect that would suppress exactly the weather signal RQ2 exists to
test.

The fix is to represent each district by *every* grid cell that overlaps it,
weighted by how much of the district each cell covers. Overlap is measured by
laying a fine lattice over the district polygon and counting the in-polygon
lattice points that fall in each cell - a simple, transparent area
approximation that needs no GIS dependency.

Boundaries come from geoBoundaries (gbOpen, LKA ADM2, 2017 boundaries, Open
Data Commons ODbL 1.0), cached in ``data/raw/reference/``. Point-in-polygon is
plain ray casting, so ``shapely``/``geopandas`` are not required.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from functools import lru_cache
from pathlib import Path

import requests

from src.config import resolve
from src.data.districts import DISTRICT_NAMES, standardize_district_name

# MERRA-2 native grid spacing. Cell centres sit on exact multiples of these.
GRID_LAT_STEP = 0.5
GRID_LON_STEP = 0.625

# Lattice spacing for the area approximation, in degrees (~5.5 km).
# Colombo, the smallest district (~699 km2), still receives ~20 lattice points.
LATTICE_STEP = 0.05

BOUNDARY_FILE = "geoBoundaries-LKA-ADM2.geojson"
BOUNDARY_SOURCE_URL = (
    "https://github.com/wmgeolab/geoBoundaries/raw/9469f09/"
    "releaseData/gbOpen/LKA/ADM2/geoBoundaries-LKA-ADM2.geojson"
)

# Official agro-ecological regions, used to assign climatic zones to districts.
AER_FILE = "agro_ecological_regions_LKA.geojson"
AER_WEBMAP_URL = (
    "https://www.arcgis.com/sharing/rest/content/items/5930c6e8be824effa1b6d40e319968f8/data?f=json"
)
AER_LAYER_TITLE = "final_agro_eco_wo_water"
AER_SOURCE_CITATION = (
    "Agro-ecological Regions in Sri Lanka. Natural Resources Management Centre, "
    "Department of Agriculture, Sri Lanka (ArcGIS Online item 5930c6e8be824effa1b6d40e319968f8)."
)

Ring = list[tuple[float, float]]
Polygon = list[Ring]           # [outer_ring, hole, hole, ...]
Cell = tuple[float, float]     # (centre_lat, centre_lon)


def snap_to_grid(latitude: float, longitude: float) -> Cell:
    """Centre of the MERRA-2 cell containing a point.

    >>> snap_to_grid(6.87, 79.95)          # Colombo centroid
    (7.0, 80.0)
    >>> snap_to_grid(7.15, 80.00)          # Gampaha centroid - same cell
    (7.0, 80.0)
    """
    return (
        round(round(latitude / GRID_LAT_STEP) * GRID_LAT_STEP, 4),
        round(round(longitude / GRID_LON_STEP) * GRID_LON_STEP, 4),
    )


def _point_in_ring(x: float, y: float, ring: Ring) -> bool:
    """Ray-casting test for a point against a single closed ring."""
    inside = False
    count = len(ring)
    j = count - 1
    for i in range(count):
        xi, yi = ring[i]
        xj, yj = ring[j]
        if (yi > y) != (yj > y):
            x_cross = (xj - xi) * (y - yi) / (yj - yi) + xi
            if x_cross > x:
                inside = not inside
        j = i
    return inside


def _point_in_polygon(x: float, y: float, polygon: Polygon) -> bool:
    """Inside the outer ring and outside every hole."""
    outer, *holes = polygon
    if not _point_in_ring(x, y, outer):
        return False
    return not any(_point_in_ring(x, y, hole) for hole in holes)


def _point_in_shape(x: float, y: float, shape: list[Polygon]) -> bool:
    return any(_point_in_polygon(x, y, polygon) for polygon in shape)


@lru_cache(maxsize=1)
def load_district_shapes() -> dict[str, list[Polygon]]:
    """District name -> list of polygons (islands handled via MultiPolygon)."""
    path = resolve("external") / BOUNDARY_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download it from {BOUNDARY_SOURCE_URL} "
            f"(see data/README.md for provenance)."
        )

    with open(path, encoding="utf-8") as fh:
        collection = json.load(fh)

    shapes: dict[str, list[Polygon]] = {}
    for feature in collection["features"]:
        name = standardize_district_name(feature["properties"]["shapeName"])
        geometry = feature["geometry"]
        if geometry["type"] == "Polygon":
            polygons = [geometry["coordinates"]]
        elif geometry["type"] == "MultiPolygon":
            polygons = geometry["coordinates"]
        else:
            raise ValueError(f"{name}: unexpected geometry type {geometry['type']!r}")
        shapes[name] = [[[(pt[0], pt[1]) for pt in ring] for ring in poly] for poly in polygons]

    missing = set(DISTRICT_NAMES) - set(shapes)
    if missing:
        raise ValueError(f"boundary file is missing districts: {sorted(missing)}")
    return shapes


def _point_in_rings_even_odd(x: float, y: float, rings: list[Ring]) -> bool:
    """Even-odd containment across an unseparated ring list.

    ArcGIS geometries list outer rings and holes together without marking
    which is which. Under the even-odd rule a point inside a hole is crossed
    an even number of times and correctly reported as outside, so holes are
    handled without needing ring-orientation logic.
    """
    return sum(_point_in_ring(x, y, ring) for ring in rings) % 2 == 1


def _web_mercator_to_wgs84(x: float, y: float) -> tuple[float, float]:
    """EPSG:3857 -> (longitude, latitude). Avoids a pyproj dependency."""
    radius = 6378137.0
    longitude = math.degrees(x / radius)
    latitude = math.degrees(2.0 * math.atan(math.exp(y / radius)) - math.pi / 2.0)
    return longitude, latitude


def fetch_agro_ecological_regions(*, force: bool = False) -> dict:
    """Download the official agro-ecological regions layer, cached as GeoJSON.

    Source: "Agro-ecological Regions in Sri Lanka", published by the Natural
    Resources Management Centre (``nrmcenter``), Department of Agriculture,
    Sri Lanka. 48 polygons carrying the Department's climatic-zone
    classification (Wet / Intermediate / Dry), the agro-ecological region code
    (e.g. ``WU1``, ``DL1``), and the Department's own mean annual rainfall
    figure for each region.

    The layer is published as an embedded feature collection inside an ArcGIS
    web map rather than as a downloadable file, so it is extracted from the
    web map payload once, reprojected from Web Mercator to WGS84, and cached.
    """
    path = resolve("external") / AER_FILE
    if path.exists() and not force:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)

    response = requests.get(AER_WEBMAP_URL, timeout=180, headers={"User-Agent": "Mozilla/5.0"})
    response.raise_for_status()

    layers = [
        layer for layer in response.json().get("operationalLayers", [])
        if layer.get("title") == AER_LAYER_TITLE
    ]
    if not layers:
        raise ValueError(f"layer {AER_LAYER_TITLE!r} not found in the ArcGIS web map payload")

    feature_set = layers[0]["featureCollection"]["layers"][0]["featureSet"]
    keep = ("ZONE", "CLIMATIC_Z", "AGRO_ECO_R", "AGRO_ECO_Z", "AnualRFmm")

    features = []
    for feature in feature_set["features"]:
        rings = [
            [_web_mercator_to_wgs84(point[0], point[1]) for point in ring]
            for ring in feature["geometry"]["rings"]
        ]
        features.append(
            {
                "type": "Feature",
                "properties": {key: feature["attributes"].get(key) for key in keep},
                "geometry": {"type": "Polygon", "coordinates": rings},
            }
        )

    collection = {
        "type": "FeatureCollection",
        "source": AER_SOURCE_CITATION,
        "retrieved": "2026-09-14",
        "features": features,
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(collection, fh)
    return collection


def district_climate_profile(step: float = LATTICE_STEP):
    """Each district's climatic-zone composition, from the official regions.

    Districts genuinely straddle zones - the Department's classification is
    sub-district - so a single label per district is a simplification. This
    returns both: ``climate_zone`` is the dominant zone by area share, and the
    per-zone shares are kept alongside it so the simplification is visible
    rather than hidden.

    ``official_annual_rainfall_mm`` is the area-weighted mean of the
    Department's own rainfall figure for the regions covering the district -
    an independent, citable reference series against which the NASA POWER
    rainfall bias can be quantified (see ``docs/DECISIONS.md`` D-02).
    """
    import pandas as pd

    regions = fetch_agro_ecological_regions()["features"]
    prepared = []
    for feature in regions:
        rings = [[(point[0], point[1]) for point in ring] for ring in feature["geometry"]["coordinates"]]
        xs = [p[0] for ring in rings for p in ring]
        ys = [p[1] for ring in rings for p in ring]
        properties = feature["properties"]
        try:
            rainfall = float(str(properties.get("AnualRFmm") or "").strip() or "nan")
        except ValueError:
            rainfall = float("nan")
        prepared.append(
            {
                "rings": rings,
                "bbox": (min(xs), min(ys), max(xs), max(ys)),
                "zone": str(properties.get("CLIMATIC_Z") or "").title().replace(" Zone", "").strip(),
                "rainfall": rainfall,
            }
        )

    shapes = load_district_shapes()
    rows = []
    for name, shape in shapes.items():
        min_x, min_y, max_x, max_y = _bounding_box(shape)
        tally: Counter[str] = Counter()
        rainfall_total = 0.0
        rainfall_weight = 0

        steps_y = int((max_y - min_y) / step) + 1
        steps_x = int((max_x - min_x) / step) + 1
        for iy in range(steps_y + 1):
            y = min_y + iy * step
            for ix in range(steps_x + 1):
                x = min_x + ix * step
                if not _point_in_shape(x, y, shape):
                    continue
                for region in prepared:
                    bx0, by0, bx1, by1 = region["bbox"]
                    if not (bx0 <= x <= bx1 and by0 <= y <= by1):
                        continue
                    if _point_in_rings_even_odd(x, y, region["rings"]):
                        tally[region["zone"]] += 1
                        if region["rainfall"] == region["rainfall"]:
                            rainfall_total += region["rainfall"]
                            rainfall_weight += 1
                        break

        total = sum(tally.values())
        row = {
            "district": name,
            "climate_zone": tally.most_common(1)[0][0] if total else None,
            "zone_points_matched": total,
            "official_annual_rainfall_mm": round(rainfall_total / rainfall_weight, 1) if rainfall_weight else None,
        }
        for zone in ("Wet", "Intermediate", "Dry"):
            row[f"{zone.lower()}_zone_share"] = round(tally[zone] / total, 4) if total else None
        rows.append(row)

    return pd.DataFrame(rows)


def _bounding_box(shape: list[Polygon]) -> tuple[float, float, float, float]:
    xs = [pt[0] for polygon in shape for ring in polygon for pt in ring]
    ys = [pt[1] for polygon in shape for ring in polygon for pt in ring]
    return min(xs), min(ys), max(xs), max(ys)


def district_cell_weights(step: float = LATTICE_STEP) -> dict[str, dict[Cell, float]]:
    """District -> {grid cell: fraction of the district covered by that cell}.

    Weights sum to 1.0 per district. A district whose polygon is too small to
    capture a lattice point falls back to its single containing cell, so the
    function never returns an empty mapping.
    """
    shapes = load_district_shapes()
    weights: dict[str, dict[Cell, float]] = {}

    for name, shape in shapes.items():
        min_x, min_y, max_x, max_y = _bounding_box(shape)
        counts: Counter[Cell] = Counter()

        steps_y = int((max_y - min_y) / step) + 1
        steps_x = int((max_x - min_x) / step) + 1
        for iy in range(steps_y + 1):
            y = min_y + iy * step
            for ix in range(steps_x + 1):
                x = min_x + ix * step
                if _point_in_shape(x, y, shape):
                    counts[snap_to_grid(y, x)] += 1

        if not counts:
            counts[snap_to_grid((min_y + max_y) / 2, (min_x + max_x) / 2)] = 1

        total = sum(counts.values())
        weights[name] = {cell: count / total for cell, count in sorted(counts.items())}

    return weights


def all_required_cells(step: float = LATTICE_STEP) -> list[Cell]:
    """Every distinct grid cell needed to cover all 25 districts, sorted.

    Deduplicated across districts: neighbouring districts share cells, so the
    number of API requests is far below 25 x (cells per district).
    """
    cells: set[Cell] = set()
    for mapping in district_cell_weights(step).values():
        cells.update(mapping)
    return sorted(cells)


def _main() -> int:
    weights = district_cell_weights()
    cells = all_required_cells()

    print(f"{len(cells)} distinct MERRA-2 cells cover all {len(weights)} districts\n")
    print(f"{'district':<14} {'cells':>5}  composition")
    print("-" * 72)
    for name in DISTRICT_NAMES:
        mapping = weights[name]
        composition = "  ".join(
            f"({lat:g},{lon:g})={share:.0%}"
            for (lat, lon), share in sorted(mapping.items(), key=lambda kv: -kv[1])
        )
        print(f"{name:<14} {len(mapping):>5}  {composition}")

    singles = [n for n, m in weights.items() if len(m) == 1]
    print(f"\ndistricts represented by a single cell: {len(singles)} {sorted(singles)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
