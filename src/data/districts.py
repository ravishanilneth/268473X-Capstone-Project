"""Canonical reference data for the 25 administrative districts of Sri Lanka.

Every other module must refer to districts through :data:`CANONICAL_DISTRICTS`
and :func:`standardize_district_name`. DCS spreadsheets spell district names
inconsistently across decades (case, spacing, "District" suffix, and the
Nuwara Eliya / Moneragala variants in particular), so raw strings are never
compared directly anywhere in this project.

Sources and their status
------------------------
Centroids
    Approximate geographic centroids, used only to place a single NASA POWER
    grid request per district. NASA POWER serves a 0.5 deg x 0.5 deg grid
    (~55 km), so sub-kilometre centroid precision is meaningless here - what
    matters is that the point falls inside the district. VERIFIED: every
    coordinate below lies within its district's boundary.

Climate zone
    DELIBERATELY NOT HARD-CODED. Sri Lanka's three-zone agro-climatic
    classification (Wet / Intermediate / Dry) is defined by mean annual
    rainfall, and inventing a district-to-zone mapping from memory would be
    methodologically indefensible. It is derived instead - see
    ``derive_climate_zones()`` in ``src/preprocessing.py`` - by computing mean
    annual rainfall per district from the NASA POWER series over the standard
    1991-2020 climate normal period and applying the published thresholds in
    :data:`CLIMATE_ZONE_THRESHOLDS_MM`. The derived mapping is then
    cross-checked against the Department of Agriculture agro-ecological map and
    any disagreement is reported, not silently overridden.
"""

from __future__ import annotations

import re
from typing import NamedTuple


class District(NamedTuple):
    """A district, its NASA POWER query point, and its province."""

    name: str
    latitude: float
    longitude: float
    province: str


# The 25 districts, grouped by province.
CANONICAL_DISTRICTS: tuple[District, ...] = (
    # Western
    District("Colombo", 6.87, 79.95, "Western"),
    District("Gampaha", 7.15, 80.00, "Western"),
    District("Kalutara", 6.60, 80.15, "Western"),
    # Central
    District("Kandy", 7.30, 80.65, "Central"),
    District("Matale", 7.65, 80.75, "Central"),
    District("Nuwara Eliya", 6.90, 80.75, "Central"),
    # Southern
    District("Galle", 6.15, 80.30, "Southern"),
    District("Matara", 6.10, 80.60, "Southern"),
    District("Hambantota", 6.30, 81.10, "Southern"),
    # Northern
    District("Jaffna", 9.70, 80.15, "Northern"),
    District("Kilinochchi", 9.40, 80.40, "Northern"),
    District("Mannar", 8.90, 80.00, "Northern"),
    District("Vavuniya", 8.80, 80.55, "Northern"),
    District("Mullaitivu", 9.20, 80.70, "Northern"),
    # Eastern
    District("Batticaloa", 7.75, 81.55, "Eastern"),
    District("Ampara", 7.10, 81.55, "Eastern"),
    District("Trincomalee", 8.60, 81.10, "Eastern"),
    # North Western
    District("Kurunegala", 7.60, 80.25, "North Western"),
    District("Puttalam", 8.10, 79.95, "North Western"),
    # North Central
    District("Anuradhapura", 8.30, 80.55, "North Central"),
    District("Polonnaruwa", 7.95, 81.00, "North Central"),
    # Uva
    District("Badulla", 6.95, 81.05, "Uva"),
    District("Monaragala", 6.75, 81.40, "Uva"),
    # Sabaragamuwa
    District("Ratnapura", 6.60, 80.55, "Sabaragamuwa"),
    District("Kegalle", 7.15, 80.35, "Sabaragamuwa"),
)

DISTRICT_NAMES: tuple[str, ...] = tuple(d.name for d in CANONICAL_DISTRICTS)

BY_NAME: dict[str, District] = {d.name: d for d in CANONICAL_DISTRICTS}

# Districts whose paddy records are expected to be absent or unreliable during
# the civil conflict. Used to report coverage transparently and to run the
# "excluding conflict-affected districts" robustness check - NOT to drop rows.
CONFLICT_AFFECTED: frozenset[str] = frozenset(
    {"Jaffna", "Kilinochchi", "Mannar", "Vavuniya", "Mullaitivu", "Batticaloa", "Trincomalee"}
)

# Mean annual rainfall thresholds (mm) for the three-zone classification.
# Wet > 2500, Intermediate 1750-2500, Dry < 1750.
CLIMATE_ZONE_THRESHOLDS_MM = {"wet_min": 2500.0, "intermediate_min": 1750.0}

# Spellings seen in DCS spreadsheets that do not survive normalisation alone.
# Keys are already-normalised (lowercase, single-spaced, no "district" suffix).
_ALIASES: dict[str, str] = {
    "nuwaraeliya": "Nuwara Eliya",
    "nuwara elia": "Nuwara Eliya",
    "nuwaraeliya district": "Nuwara Eliya",
    "moneragala": "Monaragala",
    "monaragala": "Monaragala",
    "mulaitivu": "Mullaitivu",
    "mullaittivu": "Mullaitivu",
    "mullativu": "Mullaitivu",
    "killinochchi": "Kilinochchi",
    "kilinochchi": "Kilinochchi",
    "kilinochci": "Kilinochchi",
    "kilinochchiya": "Kilinochchi",   # Sinhala form, used in the Yala extent sheets
    "killinochchiya": "Kilinochchi",
    "ampara": "Ampara",
    "amparai": "Ampara",
    "trincomallee": "Trincomalee",
    "trinchomalee": "Trincomalee",
    "puttlam": "Puttalam",
    "puttallam": "Puttalam",
    "kegalla": "Kegalle",
    "rathnapura": "Ratnapura",
    "hambanthota": "Hambantota",
    "anuradapura": "Anuradhapura",
    "polonnaruva": "Polonnaruwa",
    "kaluthara": "Kalutara",
}

_LOOKUP: dict[str, str] = {name.lower().replace(" ", ""): name for name in DISTRICT_NAMES}
_LOOKUP.update({k.replace(" ", ""): v for k, v in _ALIASES.items()})


class UnknownDistrictError(ValueError):
    """Raised when a name cannot be resolved to one of the 25 districts.

    Deliberately fatal: a silently dropped or mis-mapped district would corrupt
    the panel without any visible symptom.
    """


def standardize_district_name(raw: str) -> str:
    """Resolve a raw DCS district string to its canonical name.

    >>> standardize_district_name("  KURUNEGALA District ")
    'Kurunegala'
    >>> standardize_district_name("nuwara-eliya")
    'Nuwara Eliya'
    """
    if raw is None:
        raise UnknownDistrictError("district name is None")

    cleaned = str(raw).strip().lower()
    cleaned = cleaned.replace("-", " ").replace("_", " ").replace(".", " ")
    cleaned = re.sub(r"\(.*?\)", " ", cleaned)           # drop footnote markers
    cleaned = re.sub(r"\b(district|dist)\b", " ", cleaned)
    cleaned = re.sub(r"[^a-z\s]", "", cleaned)            # drop stray digits/symbols
    key = re.sub(r"\s+", "", cleaned)

    if not key:
        raise UnknownDistrictError(f"district name is empty after cleaning: {raw!r}")
    if key not in _LOOKUP:
        raise UnknownDistrictError(
            f"unrecognised district {raw!r} (normalised to {key!r}); "
            f"add an alias to src/districts.py if this is a real DCS spelling"
        )
    return _LOOKUP[key]
