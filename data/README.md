# Data provenance

Every file under `data/raw/` must have a row in the tables below before it is
used. No file enters the pipeline undocumented.

Flow: `raw/` (byte-for-byte as downloaded) → `interim/` (normalised, one tidy
table per source) → `processed/` (the single modelling table). Nothing is ever
edited in place in `raw/`.

---

## `raw/dcs/` — Department of Census and Statistics, Sri Lanka

Portal: https://www.statistics.gov.lk/Agriculture/StaticalInformation/PaddyStatistics

Licence: Official Sri Lankan government statistics, published for public use.
Cite as: Department of Census and Statistics, Sri Lanka — Paddy Statistics.

Methodology, as published by DCS (record this — it is likely viva material):
- Paddy **extent** is recorded through complete enumeration.
- Average **yield** is estimated through crop-cutting surveys, currently
  sampling ~4,000 paddy tracts for Maha and ~4,000 for Yala.
- **Production** is derived as harvested extent × average yield.

**These portal URLs return `.xlsx` files directly** — the page *is* the file.
There is no HTML table and no separate download link, so `src/data/dcs.py` requests
the URL and reads the bytes as a workbook. Downloaded 2026-09-13.

| File | Contents | Season | Years | Status |
|---|---|---|---|---|
| `yield_kg_ha_Maha.xlsx` | Average yield, kg/ha, by irrigation scheme | Maha | 1978/79–2025/26 | ✅ |
| `yield_kg_ha_Yala.xlsx` | Average yield, kg/ha, by irrigation scheme | Yala | 1979–2025 | ✅ |
| `sown_area_ha_Maha.xlsx` | Sown extent, ha, by irrigation scheme | Maha | 1978/79–2025/26 | ✅ |
| `sown_area_ha_Yala.xlsx` | Sown extent, ha, by irrigation scheme | Yala | 1979–2025 | ✅ |
| `harvested_area_ha_Maha.xlsx` | Harvested extent, ha, by irrigation scheme | Maha | 1978/79–2025/26 | ✅ |
| `harvested_area_ha_Yala.xlsx` | Harvested extent, ha, by irrigation scheme | Yala | 1979–2025 | ✅ |
| `production_000mt_Yala.xlsx` | Production, '000 Mt | Yala | 1979–2025 | ✅ |
| *Production, Maha* | — | Maha | — | ❌ **broken link at source** |

URL pattern: `{portal}/PaddyStatistics/{slug}`, slugs listed in `src/data/dcs.py`.
The portal's own spelling `Average_Yeild` is reproduced verbatim in the slug.

**Bonus:** the yield and extent workbooks break every year down by irrigation
scheme (Major / Minor / Rainfed / Total), so `major_irrigation_share` is
computed *per season-year* rather than fixed at one reference year as the plan
originally assumed.

### Source-data hazards actually found (all handled in `src/data/dcs.py`)

| Hazard | Detail | Handling |
|---|---|---|
| Two sheet layouts | Yield/extent use a 2-row header with 4 columns per year; production is flat, 1 column per year | Layout detected, not assumed |
| Year-label typos | Yala production labels 1980 as `198`; Maha yield and sown extent label 2020 as `2000` | Sequence validated for consecutiveness and repaired from column position, with a warning |
| Non-district rows | `SRI LANKA`, `UDAWALAWE`, `MAHAWELI 'H'`, `HIGHLAND PADDY` interleaved with the 25 districts | Excluded by name; anything else unrecognised raises |
| Spelling variants | `KILINOCHCHIYA` for Kilinochchi, `MONERAGALA` for Monaragala | Alias table in `src/data/districts.py` |
| Missing coded as zero | 21 district-seasons with yield `0`, 16 of them alongside a non-zero harvested extent | Converted to NaN and flagged — see `docs/DECISIONS.md` D-07 |
| Missing values | Written as `-` | Converted to NaN at parse time |
| Series inconsistency | Production ≠ harvested extent × yield, by a stable ~13% | Production dropped as a feature — D-06 |

---

## `raw/power/` — NASA POWER

API: https://power.larc.nasa.gov/api/temporal/daily/point
Docs: https://power.larc.nasa.gov/docs/services/api/temporal/daily/

Licence: Free and open, no API key required. Cite as: NASA Prediction of
Worldwide Energy Resources (POWER) Project.

Coverage: daily, 1981-01-01 → near-real-time. Underlying data are MERRA-2,
served on a **0.5° latitude × 0.625° longitude** grid (~55 × 69 km at Sri
Lanka's latitude). Note this is *not* 0.5° × 0.5°; the API response header
states the cell size explicitly and it was verified against it.

Parameters requested (AG community):

| Parameter | Meaning | Unit |
|---|---|---|
| `PRECTOTCORR` | Precipitation, bias-corrected | mm/day |
| `T2M` | Temperature at 2 m | °C |
| `T2M_MAX` | Maximum temperature at 2 m | °C |
| `T2M_MIN` | Minimum temperature at 2 m | °C |
| `RH2M` | Relative humidity at 2 m | % |

Cached as one CSV per **grid cell**, named `cell_{lat}_{lon}.csv`, not per
district — that is the finest unit the source resolves, and it deduplicates downloads between
neighbouring districts. 28 cells cover all 25 districts. The cache is resumable
and never re-downloaded once complete.

Each district's daily series (`data/interim/weather_daily.csv`) is the
**area-weighted mean** of its overlapping cells, weighted by the share of the
district each cell covers. See `docs/DECISIONS.md` D-03 for why a single
centroid per district was rejected.

Status: **complete**. 25 districts × 16,685 days (1981-01-01 → 2026-09-06),
zero missing dates, zero null values. Verified in
`reports/tables/weather_coverage.csv`.

---

## `raw/chirps/` — CHIRPS daily rainfall, via ClimateSERV

API: https://climateserv.servirglobal.net/api
Product: UCSB CHIRPS v2.0 — Climate Hazards Group InfraRed Precipitation with
Stations, satellite estimates blended with ground gauge data.

Licence: Public domain. Cite as: Funk et al. (2015), *The climate hazards
infrared precipitation with stations*, Scientific Data 2:150066. Served by
SERVIR Global / NASA.

Resolution **0.05° (~5.5 km)**, roughly 100× the areal resolution of NASA
POWER. One CSV per district, cached as `{District}.csv`, each the spatial mean
of CHIRPS cells over that district's polygon.

**Why rainfall comes from here and not from POWER.** Both products carry
precipitation, and POWER was used first. Measured against the Department of
Agriculture's own regional figures, POWER over-estimates the dry zone by ~41%
and under-estimates the wet zone by ~31% — it compresses the rainfall gradient
to about a quarter of its true range, and because the bias *reverses sign*
between zones no district effect can absorb it. On the same five contrasting
districts CHIRPS regresses against the official figures with a slope of
**1.004**, against POWER's 0.396. See `docs/DECISIONS.md` D-16.

CHIRPS runs high in absolute terms, so it is used for *relative* rainfall — how
a district-season compares with its own norm — not as an absolute measurement.
POWER still supplies temperature, humidity and soil wetness, where the coarse
grid matters far less because those fields are smooth.

### Source-data hazards actually found (all handled in `src/data/chirps.py`)

| Hazard | Handling |
|---|---|
| ClimateSERV rejects large geometries | District outlines (~1,500 vertices) are simplified to at most 60, which carries no useful loss at a 5.5 km grid |
| A whole 45-year request times out | Requests are chunked into 5-year spans |
| The API is a **job queue**, not a direct response | A request returns a job id, which is then polled for progress before the data is collected |
| No-data is a large negative sentinel, not a null | Values below −1.0 mm are converted to NaN at the parse boundary |
| A partial run would otherwise restart from scratch | The per-district cache is resumable and never re-downloaded once complete |

Status: **complete**. 25 districts × 16,679 days (1981-01-01 → 2026-08-31),
416,975 rows, zero nulls.

---

## `raw/enso/` — NOAA Physical Sciences Laboratory, NINO3.4 anomaly

| File | Contents | Source | Licence | Downloaded |
|---|---|---|---|---|
| `nina34.anom.data` | Monthly NINO3.4 sea-surface temperature anomaly, °C, 1948–present | [NOAA PSL](https://psl.noaa.gov/data/correlation/nina34.anom.data) | US Government work — public domain | 2026-09-18 |

Region 5°N–5°S, 170°W–120°W. Built on ERSST v6. Cited as: Huang et al., *Extended
Reconstructed Sea Surface Temperature*, NOAA/NCEI; index series distributed by
NOAA Physical Sciences Laboratory.

**Why this source is here.** D-26 established that the weather materially related
to yield is the ripening-quarter rain, which falls *after* the forecast cut-off.
ENSO is the only signal with enough persistence to see that quarter in advance.
The pre-registered test is D-29; the gate result is recorded there.

### Source-data hazards actually found (all handled in `src/data/enso.py`)

| Hazard | Handling |
|---|---|
| Missing months carry `-99.99` | Converted to NaN at the parse boundary, before the plausibility check — reversing that order would reject every missing month as implausible |
| Four trailer lines follow the data (`-99.99`, `NINA34`, the region, the SST version) | The header's year range fixes how many data rows exist, so trailers are discarded by construction rather than by pattern-matching |
| The endpoint takes **no date parameters** and serves the whole series | "Incremental" here means skipping the download when the cache is already current, not requesting a tail. The module documents this explicitly rather than presenting it as chunking |
| **The file is rewritten in place every month** | Raw bytes are cached and the download date recorded above. Two runs weeks apart see different content, so a bare re-run is not reproducible without the cache |
| A bad download could overwrite a good cache | The response is parsed successfully *before* anything is written |
| A year gap would misalign the whole series by twelve months | Year consecutiveness is validated per row and raises, mirroring `src/data/dcs.py` |
| Anomaly base period differs from CPC's operational ONI, which uses sliding 30-year baselines | Classifications near ±0.5 can disagree with the published CPC table. Only affects the reporting labels, never a model feature |

Status: **complete**. 944 observed months, 1948-01 → 2026-08. Season-level
windows in `data/interim/enso_seasonal.csv` (92 rows, 1981–2026); the Maha 2026
cut-off window is correctly empty because October–December 2026 has not happened.

---

## `external/` — reference layers

These are not measurements. They decide which grid cells belong to which
district and which climatic zone a district sits in, so they are kept apart
from the four measured sources above. (They were under `raw/reference/` until
the restructure; `external/` is the Cookiecutter Data Science name for
third-party reference data, and it is what `config.yaml` now resolves.)

| File | Contents | Source | Licence | Downloaded |
|---|---|---|---|---|
| `geoBoundaries-LKA-ADM2.geojson` | Sri Lanka district boundaries, 25 features, 2017 | [geoBoundaries gbOpen LKA ADM2](https://www.geoboundaries.org/api/current/gbOpen/LKA/ADM2/) | ODbL 1.0 | 2026-09-13 |
| `agro_ecological_regions_LKA.geojson` | Agro-ecological regions, 48 polygons, each carrying the Department's climatic zone (Wet / Intermediate / Dry), region code and mean annual rainfall | "Agro-ecological Regions in Sri Lanka", Natural Resources Management Centre, Department of Agriculture | Sri Lankan government publication | 2026-09-18 |

Both are read by `src/data/spatial.py`: the boundaries to compute
district↔grid-cell overlap weights, the regions to assign `climate_zone` and
`official_annual_rainfall_mm` per district.

### Source-data hazards actually found

| Hazard | Handling |
|---|---|
| The agro-ecological layer is **not published as a file** — it is embedded in an ArcGIS web map payload | Extracted from the web map once, reprojected Web Mercator → WGS84, and cached. The cached GeoJSON is committed, so the pipeline does not depend on that web map staying up |
| Districts span several agro-ecological regions | A district takes the zone of the region covering the largest share of its area, with the shares themselves retained as `wet_zone_share` / `intermediate_zone_share` / `dry_zone_share` |
| Deriving the zone from POWER rainfall instead of this layer was tried | It gives a wrong answer, and the layer is the Department's own classification. See `docs/DECISIONS.md`, D-02 |
