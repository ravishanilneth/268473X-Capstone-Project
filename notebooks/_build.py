"""Generate the analysis notebooks.

The notebooks are the readable surface over ``src/``. They import from it and
narrate; they do not carry their own copies of the logic. That is deliberate:
there is one tested implementation, and a notebook that duplicates it will
drift from it silently.

Generated from this script rather than hand-edited so that a structural change
- a renamed module, a moved artefact - can be applied to all of them at once.
Running it rewrites every notebook; executing them is a separate step:

    python notebooks/_build.py
    jupyter nbconvert --execute --inplace notebooks/0*.ipynb
"""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent

# Every notebook opens with this: notebooks live one level below the project
# root, so src/ is not importable without it.
BOOTSTRAP = """\
import sys, warnings
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parent))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.config import CFG, TARGET, resolve

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 40)
"""


def notebook(cells: list[tuple[str, str]]) -> nbf.NotebookNode:
    book = nbf.v4.new_notebook()
    book.cells = [
        nbf.v4.new_markdown_cell(body) if kind == "md" else nbf.v4.new_code_cell(body)
        for kind, body in cells
    ]
    book.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python",
                       "name": "python3"},
        "language_info": {"name": "python", "version": sys.version.split()[0]},
    }
    return book


def write(name: str, cells: list[tuple[str, str]]) -> None:
    path = HERE / name
    nbf.write(notebook(cells), path)
    print(f"  wrote {name}  ({len(cells)} cells)")


# --------------------------------------------------------------------------- #

def build_01() -> None:
    write("01_data_collection.ipynb", [
        ("md", """# 01 — Data collection

Four public sources, joined on district, season and year. This notebook shows
what each one provides, how far back it reaches, and what had to be handled to
make them usable.

Every source is fetched and cached by a module in `src/data/`, so this notebook
reads the cached result rather than downloading anything."""),
        ("code", BOOTSTRAP),
        ("md", """## The sources

| Source | Provides | Module |
|---|---|---|
| Department of Census and Statistics | Yield, sown and harvested extent, by district and season | `src/data/dcs.py` |
| CHIRPS (via ClimateSERV) | Daily gauge-blended rainfall, ~5 km | `src/data/chirps.py` |
| NASA POWER | Daily temperature, humidity, soil wetness | `src/data/power.py` |
| NOAA PSL | Monthly NINO3.4 anomaly (ENSO state) | `src/data/enso.py` |

Boundary and agro-ecological polygons in `data/external/` are reference layers
rather than measurements: they decide which grid cells belong to which
district."""),
        ("code", '''panel = pd.read_csv(resolve("interim") / "dcs_panel.csv")
observed = panel[panel[TARGET].notna()]

print(f"DCS panel      {len(panel):,d} rows, {len(observed):,d} with a recorded yield")
print(f"               {int(panel.year.min())}-{int(panel.year.max())}, "
      f"{panel.district.nunique()} districts, {panel.season.nunique()} seasons")
panel.head()'''),
        ("md", """## Coverage, and where it is thin

The conflict years in the Northern and Eastern provinces are the obvious gap.
They are reported rather than quietly dropped, because a district with missing
seasons is a different thing from a district with zero yield."""),
        ("code", '''coverage = (panel.assign(has_yield=panel[TARGET].notna())
            .groupby("district").has_yield.agg(["sum", "size"]))
coverage["pct"] = (100 * coverage["sum"] / coverage["size"]).round(1)
coverage = coverage.sort_values("pct")
print("Least complete districts:")
print(coverage.head(8).to_string())
print(f"\\nOverall: {100 * panel[TARGET].notna().mean():.1f}% of district-seasons have a yield")'''),
        ("code", '''weather = pd.read_csv(resolve("interim") / "weather_daily.csv", usecols=["date"])
rain = pd.read_csv(resolve("interim") / "chirps_daily.csv", usecols=["date"])
enso = pd.read_csv(resolve("interim") / "enso_monthly.csv").dropna(subset=["nino34_anom"])

print(f"NASA POWER   {weather.date.min()[:10]} to {weather.date.max()[:10]}")
print(f"CHIRPS       {rain.date.min()[:10]} to {rain.date.max()[:10]}")
print(f"NINO3.4      {enso.date.min()[:7]} to {enso.date.max()[:7]}  ({len(enso):,d} months)")
print(f"\\nModelling period: {CFG['period']['first_year']}-{CFG['period']['last_year']}")
print("Weather starts in 1981 and lagged features consume one further season,")
print("which is what sets the start at 1982 rather than 1979.")'''),
        ("md", """## Why rainfall comes from CHIRPS rather than NASA POWER

Both sources carry precipitation. CHIRPS is used because it is gauge-blended
and much finer (~5 km against ~55 km), and because POWER's bias over Sri Lanka
*reverses sign* between the wet and dry zones — which no district effect can
absorb. The comparison is recorded in `docs/DECISIONS.md` D-16.

POWER still supplies temperature, humidity and soil wetness, which CHIRPS does
not provide."""),
        ("code", '''enso["date"] = pd.to_datetime(enso["date"])
recent = enso[enso.date >= "2015-01-01"]

fig, ax = plt.subplots(figsize=(11, 2.8))
ax.fill_between(recent.date, 0, recent.nino34_anom,
                where=recent.nino34_anom >= 0, color="#c2683a", alpha=.65, label="El Nino")
ax.fill_between(recent.date, 0, recent.nino34_anom,
                where=recent.nino34_anom < 0, color="#1d6b5a", alpha=.65, label="La Nina")
ax.axhline(0, color="#555", lw=.8)
for level in (0.5, -0.5):
    ax.axhline(level, color="#999", lw=.7, ls="--")
ax.set_title("NINO3.4 anomaly — the climate state each forecast is issued into")
ax.set_ylabel("degrees C"); ax.legend(frameon=False, ncol=2, fontsize=8)
plt.tight_layout(); plt.show()

latest = enso.iloc[-1]
print(f"Most recent: {latest.date:%Y-%m}  {latest.nino34_anom:+.2f}")'''),
        ("md", """### Interpretation

The agricultural record is long but uneven, and the unevenness is structural
rather than random — it tracks the conflict. Weather is complete from 1981 on
both products. The ENSO series is the only one that reaches back before the
study period, which matters because the climate state at a forecast's cut-off
is one of the few things knowable about the season still to come."""),
    ])


def build_02() -> None:
    write("02_data_cleaning.ipynb", [
        ("md", """# 02 — Cleaning and integration

Three problems in the source data, each handled explicitly in
`src/data/preprocessing.py`, and each visible below:

1. yields recorded as **zero** where a harvest clearly occurred;
2. records the source **cannot have measured** — impossible extents, repeated
   figures, negligible areas;
3. joining four sources onto one district-season grid without silently losing
   rows."""),
        ("code", BOOTSTRAP),
        ("code", '''from src.data.preprocessing import clean_dcs_panel

raw = pd.read_csv(resolve("interim") / "dcs_panel.csv")
zeros = raw[raw[TARGET] == 0]
print(f"Yields recorded as exactly zero in the source: {len(zeros)}")
print(zeros[["district", "year", "season", "harvested_area_ha"]].to_string(index=False))'''),
        ("code", '''cleaned = clean_dcs_panel(raw, verbose=False)
converted = cleaned.yield_was_zero_coded
print(f"Converted to missing: {int(converted.sum())}, "
      f"years {int(cleaned.loc[converted, 'year'].min())}-{int(cleaned.loc[converted, 'year'].max())}")
print(f"Of these, {int((cleaned.loc[converted, 'harvested_area_ha'].fillna(0) > 0).sum())} "
      f"report a non-zero harvested extent — the impossible combination.\\n")
print(cleaned.loc[converted, "district"].value_counts().to_string())'''),
        ("md", """A yield of exactly zero alongside a **non-zero harvested extent** is not a
harvest failure — a field that was harvested cannot average 0 kg/ha. These are
missing observations written as zero. They become `NaN` rather than being
deleted, so they stay visible in coverage reporting.

All but one sit in Northern and Eastern districts between 1985 and 1994, which
is where and when crop-cutting surveys could not be run. Leaving them in would
drag district means down and teach the model a relationship that never
existed."""),
        ("code", '''flagged = cleaned
summary = pd.DataFrame({
    "rule": ["harvested extent exceeds sown",
             "yield repeated to the kilogram",
             "harvested extent under 100 ha"],
    "rows": [int(flagged.invalid_extent.sum()),
             int(flagged.carried_forward.sum()),
             int(flagged.negligible_extent.sum())],
})
print(summary.to_string(index=False))
print(f"\\nExcluded from modelling: {int(flagged.invalid_row.sum())} of {len(flagged):,d} rows "
      f"({100 * flagged.invalid_row.mean():.1f}%)")'''),
        ("md", """These three rules are narrow on purpose. They remove records the source
**cannot have measured**, not records that are merely extreme.

An earlier experiment removed statistical outliers by z-score instead. It is
worth seeing the result rather than taking the rule on trust.

The carried-forward rule matters most. Those rows flatter any persistence
baseline, because persistence predicts a repeated figure exactly."""),
        ("code", '''outliers = pd.read_csv(resolve("tables") / "outlier_experiment.csv")
test = (outliers[outliers.split == "test"]
        .pivot_table(index="treatment", columns="model", values="mae")
        .round(1))
baseline_row = test.loc["none (current)"]
print(test.to_string())
print("\\nChange against keeping every row (negative = better):")
print((test - baseline_row).round(1).to_string())'''),
        ("md", """Read the second table carefully, because it does not say what a tidy story
would want it to say.

**Dropping** rows is unhelpful and inconsistent. Every drop rule makes linear
regression worse, and the three outlier rules make all three models worse.
`drop extreme level` — removing Hambantota's high yields and the post-war
northern recovery — is the clearest case, because those are real agronomy and
cutting them gives the model a narrower picture of how paddy behaves. Dropping
the conflict-affected districts helps both tree models on this split while
making linear regression worse; models disagreeing on a single four-year window,
with no interval, is the signature of noise rather than a real improvement.

**Winsorising** the training target at 1–99% does help all three, by 0.4–2%.
It is reported as an ablation rather than adopted: these are single-split test
figures, a ~1% gain is well inside the spread the rolling-origin backtest shows
between configurations, and it is not worth buying with a transformation of the
target that every later result would then have to account for.

This is why the cleaning rules in this notebook test *impossibility*, not
*unusualness* — they remove 26 records the source cannot have measured, and
nothing that is merely extreme. The reasoning is recorded in
`docs/DECISIONS.md` D-21."""),
        ("code", '''integrated = pd.read_csv(resolve("interim") / "integrated_panel.csv")
print(f"Integrated panel: {len(integrated):,d} rows x {integrated.shape[1]} columns")
print(f"Join key: district x year x season — unique: "
      f"{not integrated.duplicated(['district', 'year', 'season']).any()}")

blocks = {"agriculture": ["yield_kg_ha", "sown_area_ha", "harvested_area_ha"],
          "weather (to cut-off)": [c for c in integrated.columns if c.endswith("_cutoff")][:4],
          "static context": ["climate_zone", "major_irrigation_share"]}
for name, columns in blocks.items():
    present = [c for c in columns if c in integrated.columns]
    filled = integrated[present].notna().mean().mean() if present else 0
    print(f"  {name:22} {len(present)} columns shown, {filled:.0%} populated")'''),
        ("md", """### Interpretation

Cleaning removed 1.1% of rows, and the accuracy barely moved — it got
*marginally worse*, which is the expected direction. Carried-forward rows were
trivially easy to predict, so removing them makes the remaining test harder.

This principle carries into evaluation: a cleaning step that improves the
headline number warrants more scrutiny than one that does not."""),
    ])

def build_03() -> None:
    write("03_eda.ipynb", [
        ("md", """# 03 — Exploratory data analysis

What the data looks like before any modelling, source by source.

| Part | Source | Question |
|---|---|---|
| A | DCS agriculture | How does yield move, and how much of it is even predictable? |
| B | CHIRPS rainfall | Does rain explain yield, and which rain? |
| C | NASA POWER | Do temperature, humidity and soil wetness add anything? |
| D | NOAA NINO3.4 | Can a climate index see the part of the season the forecast cannot? |
| E | External layers | What do the zones and irrigation shares do? |

Each part ends with the consequence it had for the design, and the notebook
closes with the five that shaped everything downstream."""),
        ("code", BOOTSTRAP),
        ("code", '''panel = pd.read_csv(resolve("interim") / "integrated_panel.csv")
weather = pd.read_csv(resolve("interim") / "weather_features.csv")
panel = panel.merge(weather, on=["district", "year", "season"], how="left")
observed = panel[panel[TARGET].notna()].copy()

ZONES = ["Wet", "Intermediate", "Dry"]
ZONE_COLOUR = {"Wet": "#2a6f97", "Intermediate": "#c2683a", "Dry": "#9b7a2f"}
SEASON_COLOUR = {"Maha": "#1d6b5a", "Yala": "#c2683a"}

print(f"{len(observed):,d} district-seasons with a recorded yield, "
      f"{int(observed.year.min())}-{int(observed.year.max())}")'''),
        ("md", """---
## A. The agricultural record

### A1. The national trend"""),
        ("code", '''def national(frame, column=TARGET):
    return (frame.dropna(subset=[column])
            .groupby(["year", "season"])
            .apply(lambda d: np.average(d[column], weights=d.harvested_area_ha.fillna(1)),
                   include_groups=False)
            .rename(column).reset_index())

trend = national(observed)

fig, axes = plt.subplots(2, 1, figsize=(11, 5.6), sharex=True,
                         gridspec_kw={"height_ratios": [2, 1]})
for season, colour in SEASON_COLOUR.items():
    block = trend[trend.season == season]
    axes[0].plot(block.year, block[TARGET], color=colour, lw=2, marker="o", ms=3, label=season)
axes[0].axvspan(2021, 2025, color="#b5502f", alpha=.10)
axes[0].text(2023, 2700, "agrochemical ban", ha="center", fontsize=8, color="#b5502f")
axes[0].set_ylabel("kg/ha"); axes[0].legend(frameon=False)
axes[0].set_title("National paddy yield, extent-weighted")

extent = observed.groupby(["year", "season"]).harvested_area_ha.sum().reset_index()
for season, colour in SEASON_COLOUR.items():
    block = extent[extent.season == season]
    axes[1].plot(block.year, block.harvested_area_ha / 1e3, color=colour, lw=1.6)
axes[1].set_ylabel("'000 ha"); axes[1].set_xlabel("year")
axes[1].set_title("Harvested extent", fontsize=10)
plt.tight_layout(); plt.show()'''),
        ("code", '''# Compared on a constant set of districts. The all-district total is
# contaminated by coverage: the north re-enters the record after the conflict,
# so part of any apparent growth is simply districts reappearing.
years_each = observed.groupby("district").year.nunique()
constant = observed[observed.district.isin(years_each[years_each == years_each.max()].index)]
print(f"Compared on the {constant.district.nunique()} districts recorded "
      f"in every year.\\n")

for label, (start, end) in {"1982-86": (1982, 1986), "2016-20": (2016, 2020)}.items():
    block = constant[constant.year.between(start, end)]
    area = block.groupby(["year", "season"]).harvested_area_ha.sum().mean()
    yields = np.average(block[TARGET], weights=block.harvested_area_ha.fillna(1))
    print(f"  {label}   yield {yields:7,.0f} kg/ha    extent {area / 1e3:5,.0f}k ha")

def growth(column, weights=False):
    early = constant[constant.year.between(1982, 1986)]
    late = constant[constant.year.between(2016, 2020)]
    if weights:
        a = np.average(early[TARGET], weights=early.harvested_area_ha.fillna(1))
        b = np.average(late[TARGET], weights=late.harvested_area_ha.fillna(1))
    else:
        a = early.groupby(["year", "season"])[column].sum().mean()
        b = late.groupby(["year", "season"])[column].sum().mean()
    return 100 * (b / a - 1)

print(f"\\n  yield  {growth(TARGET, weights=True):+.0f}%")
print(f"  extent {growth('harvested_area_ha'):+.0f}%")
print("\\nBoth grew, but yield grew close to twice as fast. The increase is")
print("mostly intensification rather than expansion — though not purely so,")
print("and a national production figure would reflect both.")'''),
        ("md", """The trend is the single most important fact for the modelling design. A model
predicting the *level* of yield would spend most of its capacity predicting the
trend, and a tree model — which cannot extrapolate beyond the range it was
trained on — would systematically under-predict every future season.

It is why the models predict the **change** from the previous same season.
Notebook 06 tests that choice rather than assuming it."""),
        ("md", """### A2. Coverage, and the shape of what is missing"""),
        ("code", '''grid = (observed.pivot_table(index="district", columns="year",
                             values=TARGET, aggfunc="count")
        .reindex(columns=range(int(observed.year.min()), int(observed.year.max()) + 1)))

fig, ax = plt.subplots(figsize=(12, 5))
ax.imshow(grid.fillna(0).values, aspect="auto", cmap="YlGn", vmin=0, vmax=2,
          interpolation="nearest")
ax.set_yticks(range(len(grid)), grid.index, fontsize=7.5)
years = list(grid.columns)
ticks = [i for i, y in enumerate(years) if y % 5 == 0]
ax.set_xticks(ticks, [years[i] for i in ticks], fontsize=8)
ax.set_title("Seasons recorded per district-year  (dark = both, pale = one, white = none)")
plt.tight_layout(); plt.show()'''),
        ("code", '''gaps = grid.fillna(0).lt(2).sum(axis=1).sort_values(ascending=False)
print("Districts with the most incomplete years:")
print(gaps[gaps > 0].to_string())
print("\\nSeasons recorded for the worst-affected district:")
print(observed[observed.district == gaps.index[0]].season.value_counts().to_string())'''),
        ("md", """The gap is structural, not random: it tracks the conflict in the Northern and
Eastern provinces, and it falls overwhelmingly on **Yala**. Jaffna has 42 Maha
seasons and 3 Yala ones — it is effectively a Maha-only district in this
record, because Yala there depends on irrigation infrastructure that was not
operating.

A district with missing seasons is a different thing from a district with low
yield, and notebook 02 is where those two were separated. It is also why the
lags are taken within district *and* season: Jaffna has no usable Yala series
to lag against."""),
        ("md", """### A3. How much of the variance is actually up for prediction

This is the number that sets expectations for everything after it. Yield
variance splits into a part that lives **between** districts — Jaffna is simply
not Polonnaruwa — and a part that lives **within** a district over time.

The between part is free: district identity, or last season's yield, captures
it without any modelling. Only the within part is genuinely being forecast."""),
        ("code", '''rows = []
for season in ("Maha", "Yala"):
    subset = observed[observed.season == season]
    means = subset.groupby("district")[TARGET].transform("mean")
    between, within = means.var(), (subset[TARGET] - means).var()
    rows.append({"season": season, "n": len(subset),
                 "between_district": between / (between + within),
                 "within_district": within / (between + within),
                 "within_sd_kg_ha": np.sqrt(within)})
decomp = pd.DataFrame(rows)
print(decomp.round(3).to_string(index=False))

print(f"\\nSo roughly half the variance is the easy half. The within-district")
print(f"standard deviation is about {decomp.within_sd_kg_ha.mean():.0f} kg/ha —")
print("that is the scale a forecast error should be judged against, not the")
print("overall spread of the data.")'''),
        ("md", """Keep that figure in mind. The deployed model reaches an MAE of 306 kg/ha
against a within-district standard deviation of about 580. A headline that
sounds unimpressive against the full spread of the data looks different against
the part that was ever predictable."""),
        ("md", """### A4. Predictive strength of the previous season

If yield were strongly autocorrelated, persistence would be hard to beat and
there would be little left for a model to do."""),
        ("code", '''series = observed.sort_values(["district", "season", "year"])
series["prev"] = series.groupby(["district", "season"])[TARGET].shift(1)
series["change"] = series[TARGET] - series["prev"]
paired = series.dropna(subset=["prev"])

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
axes[0].scatter(paired.prev, paired[TARGET], s=6, alpha=.25, color="#1d6b5a")
lims = [paired.prev.min(), paired.prev.max()]
axes[0].plot(lims, lims, color="#b5502f", lw=1)
axes[0].set_xlabel("previous same season, kg/ha"); axes[0].set_ylabel("this season, kg/ha")
axes[0].set_title(f"Lag-1 autocorrelation  r = {paired.prev.corr(paired[TARGET]):.3f}")

axes[1].hist(paired.change, bins=60, color="#1d6b5a", alpha=.75)
axes[1].axvline(0, color="#b5502f", lw=1)
axes[1].set_xlabel("change from last same season, kg/ha")
axes[1].set_title("The modelling target")
plt.tight_layout(); plt.show()

print(f"Change: mean {paired.change.mean():+.0f}, sd {paired.change.std():.0f} kg/ha")
print(f"Within +/-10% of last season: {(paired.change.abs() / paired.prev < .10).mean():.0%}")'''),
        ("code", '''by_zone = (paired.assign(abs_change=paired.change.abs())
           .groupby("climate_zone")
           .agg(n=("abs_change", "size"), persistence_mae=("abs_change", "mean"))
           .reindex(ZONES).round(1))
print(by_zone.to_string())
print("\\nPersistence is a much weaker rule in the Dry zone than the Wet one,")
print("which is the first sign that one pooled relationship will not serve")
print("every district equally.")'''),
        ("md", """### A5. Districts are not interchangeable"""),
        ("code", '''levels = (observed.groupby(["district", "climate_zone"])[TARGET]
          .agg(["mean", "std"]).reset_index().sort_values("mean"))

fig, ax = plt.subplots(figsize=(9, 5))
ax.barh(levels.district, levels["mean"],
        xerr=levels["std"], color=[ZONE_COLOUR[z] for z in levels.climate_zone],
        alpha=.9, error_kw={"lw": .7, "ecolor": "#888"})
handles = [plt.Rectangle((0, 0), 1, 1, color=ZONE_COLOUR[z]) for z in ZONES]
ax.legend(handles, ZONES, frameon=False, fontsize=8, loc="lower right")
ax.set_xlabel("mean yield, kg/ha  (bars show one standard deviation)")
ax.set_title("District mean yield, coloured by climatic zone")
plt.tight_layout(); plt.show()

print(f"Spread: {levels['mean'].min():,.0f} to {levels['mean'].max():,.0f} kg/ha, "
      f"a factor of {levels['mean'].max() / levels['mean'].min():.1f}")'''),
        ("code", '''irrigation = observed.dropna(subset=["major_irrigation_share"])
fig, ax = plt.subplots(figsize=(6.5, 3.8))
for zone in ZONES:
    block = irrigation[irrigation.climate_zone == zone]
    ax.scatter(block.major_irrigation_share, block[TARGET], s=7, alpha=.35,
               color=ZONE_COLOUR[zone], label=zone)
ax.set_xlabel("share of extent under major irrigation")
ax.set_ylabel("yield, kg/ha"); ax.legend(frameon=False, fontsize=8)
ax.set_title(f"Irrigation and yield   r = "
             f"{irrigation.major_irrigation_share.corr(irrigation[TARGET]):+.3f}")
plt.tight_layout(); plt.show()'''),
        ("md", """Irrigation share is the strongest single piece of static district context, and
it is the reason the next part has to be read carefully: the districts that
receive the least rain are the ones that do not depend on it.

---
## B. Rainfall (CHIRPS)

### B1. Why rainfall comes from CHIRPS and not from NASA POWER

Both products carry precipitation, and POWER was used first. The test is
whether each one reproduces the Department of Agriculture's own published
rainfall figures across districts."""),
        ("code", '''chirps = pd.read_csv(resolve("interim") / "chirps_daily.csv", parse_dates=["date"])
power = pd.read_csv(resolve("interim") / "weather_daily.csv", parse_dates=["date"],
                    usecols=["district", "date", "PRECTOTCORR", "T2M", "T2M_MAX",
                             "RH2M", "GWETROOT"])

def annual_mean(frame, column, first=1991, last=2020):
    block = frame[frame.date.dt.year.between(first, last)]
    return (block.groupby(["district", block.date.dt.year])[column].sum()
            .groupby("district").mean())

compare = pd.concat([
    observed.groupby("district").official_annual_rainfall_mm.first().rename("official"),
    annual_mean(chirps, "CHIRPS_RAIN").rename("chirps"),
    annual_mean(power, "PRECTOTCORR").rename("power"),
], axis=1).dropna()

fig, ax = plt.subplots(figsize=(6.5, 5))
for name, colour in (("chirps", "#1d6b5a"), ("power", "#b5502f")):
    slope, intercept = np.polyfit(compare.official, compare[name], 1)
    xs = np.linspace(compare.official.min(), compare.official.max(), 50)
    ax.scatter(compare.official, compare[name], s=26, color=colour, alpha=.75,
               label=f"{name.upper()}  slope {slope:.2f}, r {compare.official.corr(compare[name]):.2f}")
    ax.plot(xs, slope * xs + intercept, color=colour, lw=1.3)
lims = [compare.official.min(), compare.official.max()]
ax.plot(lims, lims, color="#555", ls="--", lw=1, label="1:1")
ax.set_xlabel("Department of Agriculture figure, mm/yr")
ax.set_ylabel("product estimate, mm/yr")
ax.set_title("Which product reproduces the rainfall gradient?")
ax.legend(frameon=False, fontsize=8); plt.tight_layout(); plt.show()'''),
        ("code", '''spread = compare.max() - compare.min()
print(f"Cross-district range:  official {spread.official:,.0f} mm | "
      f"CHIRPS {spread.chirps:,.0f} mm | POWER {spread.power:,.0f} mm")
print(f"POWER retains {spread.power / spread.official:.0%} of the true range.")
print("\\nPOWER does not merely run high or low — it compresses. The bias")
print("reverses sign between the wet and dry zones, so no district effect can")
print("absorb it. CHIRPS runs high in absolute terms but keeps the gradient,")
print("which is why it is used for *relative* rainfall. See DECISIONS.md D-16.")'''),
        ("md", """### B2. The two monsoons

Maha and Yala are not two halves of one rainfall regime. They are driven by
different monsoons arriving from opposite directions, which is why the seasons
are modelled with their own cut-offs rather than as one series."""),
        ("code", '''monthly = (chirps.assign(month=chirps.date.dt.month)
           .merge(observed[["district", "climate_zone"]].drop_duplicates(), on="district")
           .groupby(["climate_zone", "month"]).CHIRPS_RAIN
           .agg(lambda s: s.sum() / chirps.date.dt.year.nunique()).reset_index())

fig, ax = plt.subplots(figsize=(10, 3.4))
for zone in ZONES:
    block = monthly[monthly.climate_zone == zone]
    ax.plot(block.month, block.CHIRPS_RAIN, marker="o", ms=4,
            color=ZONE_COLOUR[zone], label=zone)
ax.axvspan(10, 12, color="#1d6b5a", alpha=.08)
ax.axvspan(4, 7, color="#c2683a", alpha=.08)
ax.text(11, ax.get_ylim()[1] * .92, "Maha sowing", ha="center", fontsize=8, color="#1d6b5a")
ax.text(5.5, ax.get_ylim()[1] * .92, "Yala sowing", ha="center", fontsize=8, color="#c2683a")
ax.set_xticks(range(1, 13)); ax.set_xlabel("month")
ax.set_ylabel("mean rainfall, mm"); ax.legend(frameon=False, fontsize=8)
ax.set_title("Monthly rainfall climatology by zone, 1981-2026")
plt.tight_layout(); plt.show()'''),
        ("md", """The Dry zone's rain arrives almost entirely in the North-East monsoon
(October–January), which is Maha. The Wet zone receives the South-West monsoon
(May–September) on top of it, and so has no genuinely dry season.

That asymmetry is why Yala in the Dry zone is almost entirely irrigated, and it
is the key to the next figure."""),
        ("md", """### B3. The rainfall–yield relationship is confounded by geography"""),
        ("code", '''zonal = (observed.groupby(["climate_zone", "season"])
         .agg(yield_mean=(TARGET, "mean"),
              rain_season=("rain_total_season", "mean"),
              irrigation=("major_irrigation_share", "mean"))
         .round(1).reindex(ZONES, level=0).reset_index())
print(zonal.to_string(index=False))'''),
        ("code", '''fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
for ax, zone in zip(axes, ZONES):
    block = observed[observed.climate_zone == zone].dropna(subset=["rain_total_season"])
    ax.scatter(block.rain_total_season, block[TARGET], s=7, alpha=.4,
               color=ZONE_COLOUR[zone], edgecolors="none")
    slope, intercept = np.polyfit(block.rain_total_season, block[TARGET], 1)
    xs = np.linspace(block.rain_total_season.min(), block.rain_total_season.max(), 50)
    ax.plot(xs, slope * xs + intercept, color="#333", lw=1.4)
    ax.set_title(f"{zone}   r = {block.rain_total_season.corr(block[TARGET]):+.2f}", fontsize=10)
    ax.set_xlabel("seasonal rainfall, mm")
axes[0].set_ylabel("yield, kg/ha")
fig.suptitle("Yield response to rainfall, within each zone", y=1.03, fontsize=11)
plt.tight_layout(); plt.show()

raw = observed.dropna(subset=["rain_total_season"])
print(f"Pooled across all districts: r = {raw.rain_total_season.corr(raw[TARGET]):+.3f}")
print("Negative — which would say, absurdly, that rain reduces paddy yield.")'''),
        ("md", """The pooled correlation is **negative**, and it is an artefact. In Yala the Dry
zone receives the least rain and produces the *highest* yield, because it is
irrigated while the Wet zone is largely rainfed. A raw rainfall-versus-yield
correlation across Sri Lanka mostly measures irrigation infrastructure.

Any weather analysis therefore has to work **within** a district: how does this
season compare with this district's own normal? The next figure does that, and
it is also the figure that bears on the scenario choice."""),
        ("code", '''WEATHER_BASE = ["rain_total", "rain_days", "temp_avg", "temp_max",
                "temp_min", "humidity_avg"]
rows = []
for base in WEATHER_BASE:
    for window in ("season", "cutoff"):
        column = f"{base}_{window}"
        centred = (observed.groupby(["district", "season"])[[column, TARGET]]
                   .transform(lambda s: s - s.mean()))
        rows.append({"feature": base, "window": window,
                     "within_district": centred[column].corr(centred[TARGET]),
                     "raw": observed[column].corr(observed[TARGET])})
correlation = pd.DataFrame(rows)
pivot = correlation.pivot(index="feature", columns="window",
                          values="within_district").reindex(WEATHER_BASE)

fig, ax = plt.subplots(figsize=(8, 3.8))
y = np.arange(len(pivot))
ax.barh(y + .19, pivot["season"], height=.34, color="#2a6f97",
        label="full season (known only afterwards)")
ax.barh(y - .19, pivot["cutoff"], height=.34, color="#c2683a",
        label="to the cut-off (known at forecast time)")
ax.set_yticks(y, [f.replace("_", " ") for f in pivot.index], fontsize=9)
ax.axvline(0, color="#555", lw=1)
ax.set_xlabel("Pearson r, deviations from each district-season's own mean")
ax.set_title("How much weather signal survives truncation at the cut-off")
ax.legend(frameon=False, fontsize=8); plt.tight_layout(); plt.show()

print(correlation.round(3).to_string(index=False))'''),
        ("md", """Two things to take from this.

Centring **flips the sign** of the rainfall correlation, from −0.24 pooled to
about +0.15 within district. The confounding was doing all the work.

And the cut-off bars are **as strong as or stronger than** the full-season
bars. Weather known at forecast time correlates with yield about as well as
the whole season's weather does, which is what makes a mid-season forecast
worth attempting at all.

The strongest signal is not rainfall *total* but **rain days** — how often it
rained, r ≈ 0.39 — with humidity next at 0.26. Both are better measures of
whether a crop was watered steadily than a seasonal sum, which a single
cyclone can inflate without helping anything.

These are moderate correlations, not weak ones. Whether they convert into
forecasting accuracy is a different question, and notebook 06 answers it
less encouragingly than this figure suggests."""),
        ("md", """### B4. Rainfall is more than a seasonal total

CHIRPS is daily, so the season can be described by its *shape* — dry spells,
heavy-rain days, how the rain is distributed across the season — not only by
how much fell."""),
        ("code", '''indices = {"x_rain_total": "total rainfall to cut-off, mm",
           "x_max_dry_spell": "longest dry spell, days",
           "x_heavy_rain_days": "days over 50 mm",
           "x_rain_cv": "day-to-day variability (CV)"}
available = {k: v for k, v in indices.items() if k in observed.columns}

fig, axes = plt.subplots(1, len(available), figsize=(3 * len(available), 3.2))
for ax, (column, label) in zip(np.atleast_1d(axes), available.items()):
    block = observed.dropna(subset=[column])
    centred = (block.groupby(["district", "season"])[[column, TARGET]]
               .transform(lambda s: s - s.mean()))
    ax.scatter(centred[column], centred[TARGET], s=5, alpha=.2, color="#1d6b5a")
    ax.axhline(0, color="#999", lw=.7); ax.axvline(0, color="#999", lw=.7)
    ax.set_title(f"r = {centred[column].corr(centred[TARGET]):+.3f}", fontsize=9.5)
    ax.set_xlabel(label, fontsize=8)
np.atleast_1d(axes)[0].set_ylabel("yield, centred")
fig.suptitle("Agronomic rainfall indices against yield, within district-season",
             y=1.04, fontsize=11)
plt.tight_layout(); plt.show()'''),
        ("md", """Every one of these is small, and that is the finding. The season's *shape* at
the cut-off does not separate good years from bad any better than its total
does.

What it does do is define what "an unusual season" means, which becomes the
basis for the tail analysis in notebook 06 — where weather proves to matter
substantially.

---
## C. Temperature, humidity and soil wetness (NASA POWER)"""),
        ("code", '''power["year"] = power.date.dt.year
annual = power[power.year.between(1982, 2025)].groupby("year")[["T2M", "T2M_MAX", "RH2M"]].mean()

fig, axes = plt.subplots(1, 2, figsize=(11, 3.2))
axes[0].plot(annual.index, annual.T2M, color="#b5502f", lw=1.8, label="mean")
axes[0].plot(annual.index, annual.T2M_MAX, color="#c2683a", lw=1.2, ls="--", label="daily max")
slope = np.polyfit(annual.index, annual.T2M, 1)[0]
axes[0].set_title(f"National mean temperature   {slope * 10:+.2f} °C per decade")
axes[0].set_ylabel("°C"); axes[0].legend(frameon=False, fontsize=8)

axes[1].plot(annual.index, annual.RH2M, color="#2a6f97", lw=1.8)
axes[1].set_title("Relative humidity"); axes[1].set_ylabel("%")
plt.tight_layout(); plt.show()

print(f"Warming over the record: {slope * (annual.index.max() - annual.index.min()):+.2f} °C "
      f"({slope * 10:+.3f} °C/decade)")
print("\\nSmall, and far smaller than the year-to-year swings around it. Over")
print("the same period yield rose by more than a third, so temperature is not")
print("a plausible driver of the trend — and a model given both `year` and a")
print("temperature feature would be attributing that trend to whichever one")
print("it happened to pick up. Another reason to anchor on last season.")'''),
        ("code", '''thermal = {"x_temp_max": "mean daily maximum, °C",
           "x_heat_stress_days": "days over 35 °C",
           "x_gdd": "growing degree days",
           "x_soil_root": "root-zone soil wetness"}
available = {k: v for k, v in thermal.items() if k in observed.columns}

summary = []
for column, label in available.items():
    block = observed.dropna(subset=[column])
    centred = (block.groupby(["district", "season"])[[column, TARGET]]
               .transform(lambda s: s - s.mean()))
    summary.append({"index": label, "mean": block[column].mean(),
                    "sd": block[column].std(),
                    "r_within_district": centred[column].corr(centred[TARGET])})
print(pd.DataFrame(summary).round(3).to_string(index=False))'''),
        ("md", """Heat stress is **rare** in this record — a mean of about 2 days per season
over 35 °C, and most district-seasons have none at all. Sri Lanka's paddy
districts sit near sea level in the tropics, where the daily maximum is high
but remarkably stable. A heat-stress count has very little variation to work
with, and it correlates with yield at −0.05.

**Root-zone soil wetness is the strongest thing POWER contributes**, at
r = +0.29 — stronger than rainfall total, and close to rain days. That makes
sense: soil moisture integrates rainfall over time and accounts for what
drains away, so it is nearer to what the plant actually experiences than any
count of millimetres.

So POWER earns its place through humidity, temperature and soil moisture, and
not at all through rainfall. That division of labour between the two products
is the substance of D-16.

---
## D. ENSO (NOAA NINO3.4)

The forecast is issued at the cut-off and cannot see the rest of the season.
The question for this source is narrow and specific: **can a climate index see
what the forecast cannot?**"""),
        ("code", '''enso = pd.read_csv(resolve("interim") / "enso_monthly.csv").dropna(subset=["nino34_anom"])
enso["date"] = pd.to_datetime(enso["date"])
window = enso[enso.date.dt.year.between(1982, 2026)]

fig, ax = plt.subplots(figsize=(11, 2.8))
ax.fill_between(window.date, 0, window.nino34_anom, where=window.nino34_anom >= 0,
                color="#c2683a", alpha=.7, label="El Nino")
ax.fill_between(window.date, 0, window.nino34_anom, where=window.nino34_anom < 0,
                color="#1d6b5a", alpha=.7, label="La Nina")
for level in (0.5, -0.5):
    ax.axhline(level, color="#999", lw=.7, ls="--")
ax.axhline(0, color="#555", lw=.8)
ax.set_ylabel("°C"); ax.legend(frameon=False, ncol=2, fontsize=8)
ax.set_title("NINO3.4 anomaly over the modelling period")
plt.tight_layout(); plt.show()

seasonal = pd.read_csv(resolve("interim") / "enso_seasonal.csv")
print(seasonal.enso_state.value_counts().to_string())'''),
        ("code", '''gate = pd.read_csv(resolve("tables") / "enso_gate.csv")
print("Does the index at the cut-off predict the rain that falls AFTER it?\\n")
print(gate[gate.role.str.startswith("PRIMARY")].round(3).to_string(index=False))
print()
print(gate[gate.enso_window == "x_enso_cut3"][
      ["season", "predicts", "n", "r", "ci_low", "ci_high", "meets_threshold"]]
      .round(3).to_string(index=False))'''),
        ("md", """For **Maha**, yes, and strongly: the NINO3.4 anomaly over the three months
before the 31 December cut-off correlates at **r = −0.516** with the rainfall
that falls *after* it, 95% CI [−0.665, −0.341]. El Niño suppresses the late
North-East monsoon.

For **Yala** it does not — r = −0.141, interval spanning zero. Yala is driven
by the South-West monsoon, which ENSO influences far less.

That asymmetry is itself a result. But the next table is the one that decided
what happened next."""),
        ("code", '''zubair = pd.read_csv(resolve("tables") / "enso_zubair_replication.csv")
print("And does the index predict YIELD?\\n")
print(zubair.round(3).to_string(index=False))'''),
        ("md", """No. The chain breaks at the second link. ENSO predicts the late rain, and the
late rain is the part of the season that matters — but by the time that signal
reaches *yield*, through irrigation, through variety choice, through storage and
through everything else a farming system does to buffer itself, it is gone.
Both intervals include zero.

That is why the ENSO work ends as a recorded negative result rather than a
feature. The test was pre-registered in `docs/DECISIONS.md` D-29, with the
threshold set before it was run — which is what makes a null result reportable
instead of quietly dropped.

---
## E. The reference layers"""),
        ("code", '''shares = (observed.groupby("district")[["wet_zone_share", "intermediate_zone_share",
                                        "dry_zone_share"]].first().dropna())
shares = shares.loc[shares.dry_zone_share.sort_values().index]

fig, ax = plt.subplots(figsize=(9, 5))
left = np.zeros(len(shares))
for column, zone in zip(shares.columns, ["Wet", "Intermediate", "Dry"]):
    ax.barh(shares.index, shares[column], left=left, color=ZONE_COLOUR[zone],
            label=zone, alpha=.9)
    left = left + shares[column].values
ax.legend(frameon=False, fontsize=8, ncol=3, loc="lower center",
          bbox_to_anchor=(.5, 1.01))
ax.set_xlabel("share of district area")
ax.set_title("Districts span zones; the label is the largest share", pad=28)
plt.tight_layout(); plt.show()

mixed = shares[(shares.max(axis=1) < 0.8)]
print(f"{len(mixed)} of {len(shares)} districts are genuinely mixed "
      f"(no zone above 80% of area).")
print("The categorical `climate_zone` is therefore a simplification, and the")
print("three shares are kept as features so the model is not forced to use it.")'''),
        ("md", """---
## F. The 2021 structural break"""),
        ("code", '''baseline = observed[observed.year.between(2018, 2020)].groupby("season")[TARGET].mean()
break_rows = []
for year in range(2021, int(observed.year.max()) + 1):
    block = observed[observed.year == year].groupby("season")[TARGET].mean()
    for season in ("Maha", "Yala"):
        if season in block:
            break_rows.append({"season": season, "year": year,
                               "mean_yield": round(block[season], 1),
                               "vs_2018_20_pct": round(100 * (block[season] / baseline[season] - 1), 1)})
shock = pd.DataFrame(break_rows)

fig, ax = plt.subplots(figsize=(9, 3.2))
for season, colour in SEASON_COLOUR.items():
    block = shock[shock.season == season]
    ax.plot(block.year, block.vs_2018_20_pct, marker="o", color=colour, lw=2, label=season)
ax.axhline(0, color="#555", lw=.8)
ax.set_ylabel("% vs 2018-20"); ax.set_xticks(sorted(shock.year.unique()))
ax.legend(frameon=False, fontsize=8)
ax.set_title("The agrochemical import ban, and the recovery since")
plt.tight_layout(); plt.show()

print(shock.to_string(index=False))'''),
        ("md", """The April 2021 ban on fertiliser and agrochemical imports cut Maha 2021/22 by
**36%**. Yala 2021 was barely touched — it had already been sown — and the
damage shows up fully in the following Maha and Yala.

Recovery is real but incomplete: Maha 2025 is still 8% below the pre-ban
baseline, four years on.

No model fitted on four decades of agronomy can anticipate a policy
discontinuity. These years are therefore held out of every headline figure and
reported separately as a stress test (D-09). Folding them into the average
would hide both the shock and the limitation."""),
        ("md", """---
### Interpretation

Five findings shaped everything downstream.

**The trend is strong and it is mostly intensification.** On a constant set of
districts, yield rose about 38% between 1982-86 and 2016-20 while harvested
extent rose about 21% — both grew, yield roughly twice as fast. So the
modelling target is the *change* from last season, not the level; otherwise
tree models, which cannot extrapolate beyond their training range, would
under-predict every future season.

**Only about half the variance is up for prediction.** The rest lives between
districts and is captured for free by district identity or last season's yield.
A within-district standard deviation near 580 kg/ha is the scale an error of
306 should be judged against.

**Geography confounds the cross-section.** Pooled, rainfall correlates
*negatively* with yield, because the dry zone is irrigated and the wet zone is
not. Centring within district flips the sign. Every weather question in this
project is therefore asked within a district, and a raw correlation across
Sri Lanka is treated as evidence of nothing.

**Weather signal at the cut-off is real, and it survives truncation.** The
cut-off correlations match or beat the full-season ones, which is what makes a
mid-season forecast viable at all. Within district, rain days reach r ≈ 0.39,
humidity 0.26, soil wetness 0.29 — moderate, not negligible. ENSO can even see
the post-cut-off rain for Maha at r = −0.516, but that signal does not reach
yield.

This is the finding that sets up the rest of the project, because it does
**not** survive contact with forecasting. Notebook 06 removes weather entirely
and accuracy barely moves. Correlation at this strength is consistent with
adding almost nothing once a model already knows last season's yield, the
district and its trend — and that is what happens.

**2021 is a structural break, not an outlier.** It is a policy shock, it is
large, and it is held out rather than modelled.

What this notebook cannot settle is how much any of it is *worth* in
forecasting accuracy. Correlation is not skill, and several of these
relationships turn out to buy less than their plots suggest. Notebooks 05 to 07
measure them."""),
    ])


def build_04() -> None:
    write("04_feature_engineering.ipynb", [
        ("md", """# 04 — Feature engineering

Turning the integrated panel into a modelling frame. Four groups of features,
one rule that governs all of them, and the saved artefact every later notebook
starts from.

The rule: a feature may only use information that existed at the **cut-off** —
31 December for Maha, 31 July for Yala. That is the moment the forecast is
imagined to be issued, roughly halfway through the season."""),
        ("code", BOOTSTRAP),
        ("code", '''from src.features.build import (ANCHOR, FUTURE_INFORMATION, LAGGED_AGRICULTURE,
                               STATIC_CONTEXT, WEATHER_CUTOFF, WEATHER_SEASON,
                               add_lag_features, build_modelling_frame,
                               feature_columns, split_by_year, split_summary)

for name, group in (("lagged agriculture", LAGGED_AGRICULTURE),
                    ("static context", STATIC_CONTEXT),
                    ("weather to cut-off", WEATHER_CUTOFF)):
    print(f"{name:22} {', '.join(group)}")'''),
        ("md", """## Why the lags are taken within district *and* season

The predecessor of Maha 2024 is Maha 2023, not Yala 2024. They are different
crops under different water regimes; the same season a year earlier is the
meaningful comparison.

`yield_ma3` shifts before it averages, so it never contains its own target —
the most common way a lag feature leaks."""),
        ("code", '''panel = pd.read_csv(resolve("interim") / "integrated_panel.csv")
lagged = add_lag_features(panel)

example = lagged[(lagged.district == "Kurunegala") & (lagged.season == "Maha")
                 & lagged.year.between(2014, 2019)]
print(example[["year", TARGET, "prev_yield", "yield_ma3", "prev_trend"]]
      .round(1).to_string(index=False))'''),
        ("md", """`prev_trend` is the slope through a district's own last five same-season
yields. It exists because the pooled model carries a single global `year`
coefficient, while districts do not improve at the same rate at all."""),
        ("code", '''observed = panel[panel[TARGET].notna()]
slopes = (observed.groupby("district")
          .apply(lambda d: np.polyfit(d.year, d[TARGET], 1)[0], include_groups=False)
          .sort_values())

fig, ax = plt.subplots(figsize=(9, 4))
ax.barh(slopes.index, slopes.values, color="#1d6b5a", alpha=.85)
ax.set_xlabel("long-run trend, kg/ha per year")
ax.set_title("Districts do not improve at the same rate")
plt.tight_layout(); plt.show()

print(f"Kegalle  {slopes['Kegalle']:+.1f} kg/ha/yr")
print(f"Vavuniya {slopes['Vavuniya']:+.1f} kg/ha/yr   — a sevenfold difference")'''),
        ("md", """One average trend therefore under-predicts the fast districts and
over-predicts the slow ones; the correlation between a district's trend and its
prediction bias measured **0.870**.

Giving each row its own district's recent trajectory lets a single coefficient
serve every district, which is far cheaper than 25 district-by-year
interactions and extends to districts unseen in training. Notably,
`prev_trend` is a *trailing five-season* slope, not the long-run slope plotted
above — it has to be computable from seasons strictly before the one being
predicted."""),
        ("md", """## The leakage rule, enforced rather than intended

`FUTURE_INFORMATION` names everything that cannot be known at the cut-off:
this season's extent, its full-season weather, its production, and the target
itself. A test asserts the intersection with the Scenario A feature set is
empty, so reintroducing one of these columns fails the suite rather than
quietly improving the score."""),
        ("code", '''for scenario in ("A", "B"):
    columns = set(feature_columns(scenario))
    leaked = columns & FUTURE_INFORMATION
    print(f"Scenario {scenario}: {len(columns)} features, "
          f"{len(leaked)} from the future{' — ' + ', '.join(sorted(leaked)) if leaked else ''}")

print("\\nScenario B is the end-of-season comparison, not the product. It is")
print("allowed this season's extent and weather because by then they exist.")
print("It scores better; that is the problem being easier, and the gap is a")
print("reported result rather than a reason to prefer it.")'''),
        ("code", '''frame = build_modelling_frame(panel)
print(f"Modelling frame: {len(frame):,d} rows x {frame.shape[1]} columns")
print(f"Dropped from the panel: {len(panel) - len(frame):,d} rows")
print("  - no recorded yield, or no previous same-season yield to anchor on")
print("  - rows flagged invalid in notebook 02\\n")

splits = split_by_year(frame)
print(split_summary(splits).to_string(index=False))'''),
        ("md", """The split is strictly chronological. A random split would put 2019 rows in
training while testing on 2015, letting the model learn from the future — the
single most common way an agricultural forecasting result is overstated.

The 2021+ block is held out entirely. Those are the agrochemical-ban years; a
model selected on them would be selected on a policy shock."""),
        ("code", '''out = resolve("processed") / "modelling_frame.csv"
frame.to_csv(out, index=False)
print(f"Saved {out.relative_to(Path.cwd().parent)}  ({out.stat().st_size / 1e6:.1f} MB)")
print("\\nThis is the artefact notebooks 05-08 start from, and the same frame")
print("src/models/train.py builds in memory. Writing it out makes the step")
print("inspectable; nothing reads it that would otherwise rebuild it.")'''),
        ("md", """### Interpretation

The feature set is small — around 20 columns — and most of its weight sits in
the lagged agriculture. That is a design choice forced by the data: 1,236
usable district-seasons cannot support a wide feature matrix, and notebook 06
shows the effect of adding further weather columns.

The leakage rule is the most consequential design constraint. It is the difference
between forecasting a season and describing one."""),
    ])


def build_05() -> None:
    write("05_baseline_models.ipynb", [
        ("md", """# 05 — Baselines

Before any model, the number it has to beat. Three baselines, each a claim
about what paddy yield does:

- **persistence** — next season equals last season;
- **3-season moving average** — next season equals the recent local average;
- **district mean** — next season equals this district's long-run average.

A model that cannot beat these is not adding anything, however sophisticated it
looks."""),
        ("code", BOOTSTRAP),
        ("code", '''results = pd.read_csv(resolve("tables") / "model_results.csv")
baselines = results[results.model.str.startswith("baseline")]
print(baselines[["model", "split", "n", "mae", "rmse", "r2"]]
      .round(2).to_string(index=False))'''),
        ("md", """The moving average wins among the three, and by a wide margin over persistence
— 337 against 401 kg/ha. Averaging three seasons cancels the year-to-year
weather noise that persistence carries forward whole.

That makes **the moving average the baseline of record**. Reporting skill
against persistence instead would have inflated every later figure by about 16%
for free."""),
        ("code", '''zone = pd.read_csv(resolve("tables") / "eda_persistence_by_zone.csv")
print(zone.round(3).to_string(index=False))'''),
        ("md", """Persistence is not equally good everywhere, which is the first hint that a
pooled model needs district context rather than a single global relationship."""),
        ("code", '''linear = results[(results.model == "linear_regression") & (results.scenario == "A")]
shown = pd.concat([baselines[baselines.model == "baseline: moving_average"], linear])
print(shown[["model", "scenario", "variant", "split", "mae", "rmse", "r2"]]
      .round(2).to_string(index=False))'''),
        ("md", """Linear regression is the first real model, and it is deliberately the simplest
one that could work. It is also the model that answers RQ3 — which features
matter — because its coefficients are directly readable, which is why
`prev_sown_area` was dropped: at r = 0.989 with `prev_harvested_area` it makes
those coefficients unstable and therefore uninterpretable.

The gap over the baseline is real but modest. Holding that in mind matters for
notebook 06: the substantiated headline of this project is a single-digit improvement
over a three-season average, not a transformation."""),
        ("code", '''tests = pd.read_csv(resolve("tables") / "significance_tests.csv")
print(tests.to_string(index=False))'''),
        ("md", """### Interpretation

The moving average is a strong baseline — 337 kg/ha, about 9% of mean yield.
Linear regression beats it by 51.6 kg/ha and the paired bootstrap says that is
significant: the 95% interval, [-74.1, -28.8], excludes zero.

Note what the same table says about the tree models — neither XGBoost nor
random forest beats the baseline significantly — and that the interval is
reported at all. A single MAE difference with no interval is the easiest way to
mistake noise for a result, and with only 26 origins the intervals here are
wide."""),
    ])


def build_06() -> None:
    write("06_model_development.ipynb", [
        ("md", """# 06 — Model development

Three questions, in order:

1. should the models predict the **level** of yield, or the **change** from
   last season?
2. does **weather** at the cut-off improve on agriculture alone?
3. does an **ensemble** beat its best single member?

Each is settled against the rolling-origin backtest, not a single split."""),
        ("code", BOOTSTRAP),
        ("md", """## 1. Target parameterisation

The series trends, so the level is non-stationary. Tree models cannot
extrapolate — a leaf value is an average of training targets — so on the level
target they systematically under-predict a rising series."""),
        ("code", '''mode = pd.read_csv(resolve("tables") / "target_mode_effect.csv")
print(mode.round(2).to_string(index=False))'''),
        ("md", """XGBoost improves by 41.1 kg/ha (8.9%) and random forest by 24.5 (5.4%) when
they predict the change instead of the level. Linear regression is unmoved —
to fifteen decimal places — which is the expected result and a useful check
that nothing else changed: subtracting `prev_yield` from the target when
`prev_yield` is already a feature is a reparameterisation a linear model
absorbs exactly.

That the arithmetic comes out as predicted is weak evidence the harness is
sound. It is still evidence."""),
        ("md", """### What forecasting early costs

Before weather, one thing has to be priced. Scenario B stands *after* harvest
and is allowed this season's extent and full-season weather; Scenario A stands
at the mid-season cut-off and is not. The gap between them is what issuing the
forecast early costs."""),
        ("code", '''scenario = pd.read_csv(resolve("tables") / "scenario_a_vs_b.csv")
print(scenario.round(1).to_string(index=False))
print(f"\\nMean cost of forecasting early: "
      f"{scenario.cost_of_forecasting_early.mean():.1f} kg/ha "
      f"({scenario.pct_cost.mean():.1f}%)")'''),
        ("md", """**2–6%**, which is strikingly cheap. Knowing the whole season's weather and the
actual harvested extent is worth only a few percent over standing halfway
through with neither.

That is a result in its own right, and it is the first warning that weather is
going to disappoint: if a model that *knows* the full season's weather is
barely better, a model that has to guess at it cannot gain much.

## 2. Does weather help?

This is RQ2, and the answer is the least intuitive finding in the project.
The ablation withholds every weather column and compares."""),
        ("code", '''ablation = pd.read_csv(resolve("tables") / "rq2_weather_ablation.csv")
print(ablation.round(2).to_string(index=False))'''),
        ("code", '''vs_base = pd.read_csv(resolve("tables") / "backtest_vs_baseline.csv")
print(vs_base.to_string(index=False))'''),
        ("md", """Weather helps every model, by 1.5% to 5.7%. However, the second table shows that over
26 rolling origins, **not one** of those differences is significant — every
confidence interval spans zero.

The supported statement is therefore: *local weather up to the cut-off does not measurably
improve mean district-season accuracy*. Not "weather does not matter for paddy".

The distinction matters, and a separate line of work resolves it, beginning
with where the model actually fails: split each season into *extreme* and *normal*
on one weather variable at a time, and compare the error."""),
        ("code", '''tails = pd.read_csv(resolve("tables") / "weather_error_by_extremity.csv")
shown = tails[["feature", "knowable_at_cutoff", "n_extreme", "mae_extreme",
               "mae_normal", "pct_worse", "ci_low", "ci_high", "significant"]]
print(shown.round(1).to_string(index=False))'''),
        ("code", '''fig, ax = plt.subplots(figsize=(8.5, 3.4))
order = tails.sort_values("pct_worse")
colours = ["#b5502f" if not k else "#1d6b5a" for k in order.knowable_at_cutoff]
ax.barh(order.feature, order.pct_worse, color=colours, alpha=.9)
ax.set_xlabel("% worse MAE in extreme seasons than normal ones")
ax.set_title("Green = knowable at the cut-off.  Red = falls after it.")
plt.tight_layout(); plt.show()'''),
        ("md", """This is the central result. Error rises by up to **61%** in the most unusual
seasons — weather matters substantially when it is extreme.

The colour coding is decisive. Every one of the damaging variables is **red**: late
rainfall, total post-cut-off rain, heavy-rain days after the cut-off. They fall
in the half of the season the forecast cannot see. The one green variable,
maximum daily rainfall up to the cut-off, raises error by 22.5% with a
confidence interval spanning zero.

So weather does not fail to matter. It matters, and it arrives too late."""),
        ("md", """### Could a climate index see the part that arrives too late?

Notebook 03 established that it can, for Maha: NINO3.4 at the cut-off
correlates with post-cut-off rainfall at r = −0.516. The question here is
whether that converts into accuracy."""),
        ("code", '''ablation = pd.read_csv(resolve("tables") / "enso_ablation.csv")
print(ablation[ablation.model == "ENSEMBLE"][["arm", "features", "n", "mae", "r2"]]
      .round(2).to_string(index=False))

seasonal = pd.read_csv(resolve("tables") / "enso_ablation_by_season.csv")
print("\\nENSO added on top of weather, by season:\\n")
print(seasonal[seasonal.season != "pooled"][
      ["model", "season", "delta_mae", "ci_low", "ci_high", "significant"]]
      .round(2).to_string(index=False))'''),
        ("md", """All four arms land within about 1.5 kg/ha of each other. At the ensemble
level the effect of adding ENSO is **−0.1 kg/ha in Maha and +1.1 in Yala**,
both intervals spanning zero — this is not an inconclusive test, it is a
clear null.

None of the fifteen season-level comparisons is significant. The largest is
`xgboost_mae` in Yala, made **worse** by 7.1 kg/ha with an interval that only
just includes zero — in the season where notebook 03 showed ENSO has no grip on
the rainfall either. Adding a feature that carries no signal for a season adds
noise to it.

The chain is: ENSO predicts the late rain, the late rain is what damages
yield — and yet ENSO does not predict yield.

The signal is national while the forecast is per-district, and 26 origins is
not enough to fit around it. The test was pre-registered (D-29) with its
threshold set in advance, which is what makes the null result
a valid finding rather than a discarded experiment.

### What about simply using more weather?"""),
        ("code", '''dilution = pd.read_csv(resolve("tables") / "weather_dilution.csv")
print(dilution.round(2).to_string(index=False))'''),
        ("md", """More weather columns, monotonically worse in exactly the seasons weather should
help with. The diagnosis is dimensionality: 38 weather columns over roughly
1,000 rows means the model extrapolates, and it extrapolates worst where the
inputs are most extreme.

One weather member is kept in the ensemble. That is a deliberate, tested
position rather than an omission."""),
        ("md", """## 3. Tuning, then the ensemble

Hyperparameters are tuned on the validation block only — never on test, and
never on the stress-test years."""),
        ("code", '''trace = pd.read_csv(resolve("tables") / "tuning_trace.csv")
fig, axes = plt.subplots(1, trace.model.nunique(), figsize=(4.4 * trace.model.nunique(), 3),
                         sharey=False)
for ax, (name, block) in zip(np.atleast_1d(axes), trace.groupby("model")):
    ranked = block.validation_mae.sort_values().reset_index(drop=True)
    ax.plot(ranked.index, ranked, color="#1d6b5a", lw=1.6)
    ax.axhline(ranked.iloc[0], color="#b5502f", ls="--", lw=1)
    ax.set_title(f"{name}  ({len(block)} configurations)", fontsize=9.5)
    ax.set_xlabel("configuration, ranked"); ax.set_ylabel("validation MAE")
plt.tight_layout(); plt.show()

print(trace.groupby("model").validation_mae.agg(["count", "min", "max"]).round(1).to_string())
print("\\nThe spread between the best and worst configuration is modest — tens")
print("of kg/ha against an MAE above 370. Tuning is worth doing and is not")
print("where the accuracy comes from.")'''),
        ("md", """### The ensemble

Twelve model families were fitted and the combination searched over them."""),
        ("code", '''alt = pd.read_csv(resolve("tables") / "alt_models_summary.csv")
print(alt.head(10).round(2).to_string(index=False))'''),
        ("code", '''ens = pd.read_csv(resolve("tables") / "ensemble_results.csv")
print(f"Combinations evaluated: {len(ens):,d}")
print(ens.head(5).round(2).to_string(index=False))
print("\\nThe top combinations sit within 1 kg/ha of each other. On the final")
print("1,236-row panel the deployed four are not among the 91 (LightGBM-MAE")
print("ranks 8th of the families, just outside the top seven combined), and")
print("they trail the best combination by 1.6 kg/ha, 95% CI [-3.9, +0.5],")
print("winning 54% of origins - not significant. The choice among them is not")
print("resolvable at this sample size (D-23), so the deployed ensemble is kept.")'''),
        ("code", '''import json
metrics = json.loads((resolve("models") / "final_ensemble_metrics.json").read_text())
for key, value in metrics.items():
    print(f"  {key:28} {value}")'''),
        ("md", """### Interpretation

The deployed model is an **equal-weight average of four members** — two linear
(Huber, Bayesian ridge), two gradient-boosted (XGBoost, LightGBM), three
predicting the change and one the ratio, with weather entering through one
member.

It reaches **306.31 kg/ha MAE**, a **7.3% improvement** over the three-season
moving average. Equal weights were chosen over fitted weights because the
search could not distinguish the top combinations: when the differences are
inside the noise, the simpler object is the defensible one.

Nothing here is a large win. The value of the work is that the size of the win
is measured rigorously, with intervals, against a baseline that was not chosen to
flatter it."""),
    ])


def build_07() -> None:
    write("07_evaluation.ipynb", [
        ("md", """# 07 — Evaluation

How the model is scored, and what the scores do and do not support.

The headline is a **rolling-origin backtest**: refit at every origin from 1995
to 2020, forecast forward, score only what was unknown at that origin. A single
train/test split would rest the whole result on one arbitrary cut."""),
        ("code", BOOTSTRAP),
        ("code", '''backtest = pd.read_csv(resolve("tables") / "final_ensemble_backtest.csv")
print(f"{len(backtest):,d} forecasts across {backtest.origin.nunique()} origins "
      f"({backtest.origin.min()}-{backtest.origin.max()})")

error = backtest.predicted - backtest.actual
print(f"\\nMAE   {error.abs().mean():7.2f} kg/ha")
print(f"RMSE  {np.sqrt((error ** 2).mean()):7.2f} kg/ha")
print(f"Bias  {error.mean():+7.2f} kg/ha")'''),
        ("code", '''fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
axes[0].scatter(backtest.actual, backtest.predicted, s=6, alpha=.25, color="#1d6b5a")
lims = [backtest.actual.min(), backtest.actual.max()]
axes[0].plot(lims, lims, color="#b5502f", lw=1)
axes[0].set_xlabel("recorded kg/ha"); axes[0].set_ylabel("forecast kg/ha")
axes[0].set_title("Forecast against outcome")

axes[1].hist(error, bins=50, color="#1d6b5a", alpha=.75)
axes[1].axvline(0, color="#b5502f", lw=1)
axes[1].set_xlabel("forecast - recorded, kg/ha"); axes[1].set_title("Error distribution")
plt.tight_layout(); plt.show()

print(f"Mean error (forecast - recorded) is {error.mean():+.0f} kg/ha, so the")
print("model slightly UNDER-forecasts: on average it predicts about 50 kg/ha")
print("below what was recorded.")
print("\\nIt is small against an MAE of 306, and it is the direction the")
print("change-target design would predict — a rising series anchored on last")
print("season lags it slightly. It is reported rather than centred away,")
print("because a correction fitted on the backtest would not be available at")
print("forecast time.")'''),
        ("md", """## Is 306 kg/ha good?

An MAE means nothing without something to compare it against. The baseline
answers "better than the obvious rule?". This answers the harder question:
**how much of the remaining error is reducible at all?**

The test is a cheating oracle — a forecast given perfect foreknowledge of the
national signal for the season it is predicting, which no real forecast could
ever have."""),
        ("code", '''oracle = pd.read_csv(resolve("tables") / "ceiling_oracle.csv")
print(oracle.round(1).to_string(index=False))'''),
        ("md", """The model **matches the oracle** — 305.1 against 307.1 kg/ha on identical rows.
Knowing the national signal in advance, perfectly, buys nothing.

That is not the signature of an under-fitted model. It says the error that
remains is not a national or seasonal effect the model is missing; it is
district-level idiosyncrasy. The next table measures how much of the variation
is of that kind."""),
        ("code", '''noise = pd.read_csv(resolve("tables") / "ceiling_noise.csv")
print(noise.to_string(index=False))
print("\\nAbout two thirds of the year-to-year movement in a district is")
print("idiosyncratic — it does not co-move with other districts in the same")
print("season. Local hydrology, pests, and sampling variation in the")
print("crop-cutting survey itself are not forecastable from any national")
print("signal, and they put a floor under the error.")'''),
        ("md", """This is the most defensible thing to say about the headline number: it is
close to what the data permits, not close to what a better algorithm would
achieve. A reviewer asking "why not try deep learning?" is answered here rather
than by trying it.

## Accuracy depends on the level of aggregation

The same forecasts, scored at four levels. This is the single most important
table for anyone deciding whether the system is usable."""),
        ("code", '''agg = pd.read_csv(resolve("tables") / "metrics_by_aggregation.csv", index_col=0)
print(agg[["n", "mae_kg_ha", "mape_pct", "r2", "within_10pct"]].round(2).to_string())'''),
        ("md", """A district-season forecast is wrong by 8.5% on average. The national figure
for the same forecasts is wrong by **3.1%**, and lands within 10% of the
recorded value in **100%** of seasons.

District errors are partly independent, so they cancel on aggregation. The
practical reading: this system is dependable for national planning and
indicative at district level — which is exactly how the app labels it."""),
        ("md", """## Where it fails

An average hides the cases a user would actually be misled by. This breakdown
uses the single-split test period (2017–2020, linear regression), where every
district has the same four years, so districts are compared on equal terms."""),
        ("code", '''by_district = pd.read_csv(resolve("tables") / "error_by_district.csv")
ranked = by_district.sort_values("mae")

fig, ax = plt.subplots(figsize=(9, 5))
colour = {"Wet": "#2a6f97", "Intermediate": "#c2683a", "Dry": "#9b7a2f"}
ax.barh(ranked.district, ranked.mae, color=[colour[z] for z in ranked.climate_zone], alpha=.9)
overall = np.average(by_district.mae, weights=by_district.n)
ax.axvline(overall, color="#b5502f", ls="--", lw=1.2)
ax.text(overall, -0.8, " overall MAE", color="#b5502f", fontsize=8)
ax.set_xlabel("MAE, kg/ha")
ax.set_title("Forecast error by district, test period 2017-2020")
plt.tight_layout(); plt.show()

print(ranked[["district", "climate_zone", "n", "mae", "baseline_mae", "skill"]]
      .tail(5).round(2).to_string(index=False))'''),
        ("code", '''zone = pd.read_csv(resolve("tables") / "error_by_zone_season.csv")
print(zone.round(2).to_string(index=False))'''),
        ("md", """The worst districts are the **small, conflict-affected northern ones** —
Jaffna, Mullaitivu, Mannar, Vavuniya — plus Nuwara Eliya, which is high-altitude
and agronomically unlike everywhere else. These are exactly the districts with
the shortest and most interrupted records, so there is least history to learn
from.

Skill stays positive in almost all of them: the model is still better than the
naive rule there, but is working on a harder problem. The one
place skill nearly vanishes is **Wet-zone Maha** (1.5%), where rainfed
cultivation makes the season genuinely less predictable.

A user should read a Jaffna forecast with roughly three times the caution of a
Kurunegala one, and the interval in the application carries that difference
rather than quoting one error everywhere.

## How far ahead it still works

Skill against a naive forecast, by how many seasons ahead."""),
        ("code", '''skill = pd.read_csv(resolve("tables") / "horizon_skill.csv")
fig, ax = plt.subplots(figsize=(10, 3.2))
colours = ["#1d6b5a" if s else "#bbb" for s in skill.significant]
ax.bar(skill.seasons_ahead, skill.skill_pct, color=colours)
ax.axhline(0, color="#555", lw=.8)
ax.set_xlabel("seasons ahead"); ax.set_ylabel("skill over naive, %")
ax.set_title("Grey bars are not statistically significant")
plt.tight_layout(); plt.show()

print(skill[["seasons_ahead", "season", "model_mae", "naive_mae",
             "skill_pct", "significant"]].round(2).to_string(index=False))'''),
        ("md", """Skill does not decay. It is still 15.7% eight seasons out — because what the
model mostly exploits is a district's trend and level, and those persist.

That is a reason to keep measuring far out. It is **not** a reason to publish
that far, and the next table is why."""),
        ("code", '''cov = pd.read_csv(resolve("tables") / "interval_coverage.csv")
cov = cov[cov.level == 0.8]
fig, ax = plt.subplots(figsize=(10, 3.2))
ax.plot(cov.seasons_ahead, cov.in_calibration, "o-", color="#bbb",
        label="in-calibration (sanity check)")
ax.plot(cov.seasons_ahead, cov.realtime, "o-", color="#b5502f",
        label="real-time (what was knowable)")
ax.axhline(0.8, color="#1d6b5a", ls="--", lw=1, label="nominal 80%")
ax.axhspan(0.7, 0.9, color="#1d6b5a", alpha=.07)
ax.set_xlabel("seasons ahead"); ax.set_ylabel("coverage")
ax.legend(frameon=False, fontsize=8); plt.tight_layout(); plt.show()'''),
        ("md", """The grey line sits on 80% at every horizon, as it must — it is the interval
scored on the data that built it, and it would look fine even if the method
were broken. The orange line is the valid one: intervals built only from what
was knowable at the time.

It holds to about eight seasons and then falls away. So the system **measures**
to 16 steps and **publishes** to 8 — two constants in `src/forecast.py`, with
the publish horizon derived from this table rather than chosen."""),
        ("code", '''from src.forecast import MEASURED_HORIZON, PUBLISH_HORIZON
print(f"MEASURED_HORIZON  {MEASURED_HORIZON} steps")
print(f"PUBLISH_HORIZON   {PUBLISH_HORIZON} steps  (~{PUBLISH_HORIZON // 2} years)")

stress = pd.read_csv(resolve("tables") / "stress_test_results.csv")
print(f"\\nAgrochemical-ban years, held out of every headline figure:")
print(stress.round(2).to_string(index=False))'''),
        ("md", """### Interpretation

**306 kg/ha at district level, 127 nationally**, 7.3% better than the baseline,
with skill holding to eight seasons and intervals that hold to roughly the same
point.

The stress-test block is the limit. A model fitted on four decades of
agronomy cannot anticipate a policy shock, and the 2021 ban cost Maha over a
third of its yield. Reporting those years separately rather than folding them
into the average is what keeps the headline figure meaningful — and what makes
the failure legible when it happens again."""),
    ])


def build_08() -> None:
    write("08_explainability.ipynb", [
        ("md", """# 08 — Explainability

A yield forecast that cannot be interrogated is not usable by an extension officer
or a planner. Three levels, all of them reaching the app:

1. **global** — which features the ensemble relies on, by permutation;
2. **per-model** — SHAP values for the tree members, coefficients for the
   linear ones;
3. **per-forecast** — a single prediction decomposed into kg/ha."""),
        ("code", BOOTSTRAP),
        ("md", """## Global: permutation importance over the whole ensemble

SHAP explains one model at a time. The deployed object is four models on
different feature sets, so ensemble-level importance is measured by permuting
a feature and watching the ensemble's MAE move — the only measure that applies
to all four at once."""),
        ("code", '''imp = pd.read_csv(resolve("tables") / "explain_ensemble_importance.csv")
top = imp.head(12).iloc[::-1]

fig, ax = plt.subplots(figsize=(8, 4.2))
ax.barh(top.feature, top.mae_increase, xerr=top["std"],
        color="#1d6b5a", alpha=.85, error_kw={"lw": .8, "ecolor": "#777"})
ax.set_xlabel("increase in ensemble MAE when permuted, kg/ha")
ax.set_title("What the ensemble actually relies on")
plt.tight_layout(); plt.show()

print(imp.head(8).round(2).to_string(index=False))'''),
        ("md", """`prev_yield` is absent from this table, and its absence is the point. It is
the **anchor** — the models predict the departure from it, so it is added back
rather than weighted, and permuting it would measure the arithmetic, not the
model. The app says so explicitly for the same reason. (It reappears in the
single-forecast decomposition below, where it is a genuine input to the member
models rather than the quantity being permuted.)

What is left is a recent-average term, a change term, irrigation share and
district identity. The ensemble is reading a district's trajectory and its
water regime."""),
        ("md", """## Per-model: two methods, two model families

RQ3 asks which features contribute most. Permutation importance is run on the
linear and tree models separately, because they are capable of attributing
differently and an agreement between them is worth more than either alone."""),
        ("code", '''rq3 = {}
for name in ("linear_regression", "xgboost"):
    rq3[name] = pd.read_csv(
        resolve("tables") / f"rq3_permutation_importance_{name}.csv")

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, (name, table) in zip(axes, rq3.items()):
    top = table.nlargest(8, "importance").iloc[::-1]
    ax.barh(top.feature, top.importance, xerr=top["std"], color="#1d6b5a",
            alpha=.85, error_kw={"lw": .7, "ecolor": "#888"})
    ax.set_title(name.replace("_", " "), fontsize=10)
    ax.set_xlabel("increase in MAE when permuted, kg/ha")
plt.tight_layout(); plt.show()

for name, table in rq3.items():
    print(f"{name:20} " + ", ".join(table.nlargest(4, "importance").feature))'''),
        ("md", """## SHAP on the tree member"""),
        ("code", '''shap_values = pd.read_csv(resolve("tables") / "rq3_shap_xgboost.csv")
print(shap_values.head(12).round(2).to_string(index=False))

weather_rows = shap_values[shap_values.feature.str.contains("rain|temp|humidity")]
share = weather_rows.mean_abs_shap.sum() / shap_values.mean_abs_shap.sum()
top_weather = weather_rows.mean_abs_shap.max()
ahead = int((shap_values[~shap_values.feature.isin(weather_rows.feature)]
             .mean_abs_shap > top_weather).sum())
print(f"\\nWeather features carry {share:.1%} of total attributed effect,")
print(f"spread over {len(weather_rows)} columns. The largest weather column")
print(f"ranks behind {ahead} non-weather terms.")'''),
        ("md", """So weather is used — about a fifth of attributed effect — but no single
weather column competes with the lagged agriculture, and the ablation in
notebook 06 showed that removing all of them costs nothing measurable.

Two methods agreeing is worth more than either alone. The ablation removes
weather and measures what accuracy is lost; SHAP leaves it in and measures what
the model attributes to it. They are not the same question, and they point the
same way."""),
        ("md", """## Per-forecast: one prediction, in kilograms

This is what the app shows. The forecast is decomposed into a starting point —
last season's yield — and the net effect of each driver, in kg/ha, summing
exactly to the prediction."""),
        ("code", '''import joblib

from src.explain import explain_row
from src.models.search import load_frame

model = joblib.load(resolve("models") / "final_ensemble.joblib")["model"]
frame = load_frame()

pick = frame[(frame.district == "Kurunegala") & (frame.season == "Yala")
             & (frame.year == 2018)]
print(f"Explaining: {pick.district.iloc[0]} {pick.season.iloc[0]} "
      f"{int(pick.year.iloc[0])}")
print(f"Recorded outcome: {pick[TARGET].iloc[0]:,.0f} kg/ha")'''),
        ("code", '''result = explain_row(model, pick)
drivers = result["contributions"]
print(drivers.head(10).round(1).to_string(index=False))'''),
        ("code", '''print(f"Starting point (last Yala, adjusted)  {result['baseline']:9,.0f} kg/ha")
print(f"Net effect of drivers                 {drivers.contribution.sum():+9,.0f} kg/ha")
print("-" * 52)
print(f"Forecast                              "
      f"{result['baseline'] + drivers.contribution.sum():9,.0f} kg/ha")
print(f"Ensemble prediction                   {result['predicted']:9,.0f} kg/ha")
print(f"\\nReconciliation residual: {result['residual']:+.6f} kg/ha "
      f"across {result['members']} members")'''),
        ("code", '''plot = drivers.head(8).iloc[::-1]
colours = ["#1d6b5a" if v > 0 else "#b5502f" for v in plot.contribution]

fig, ax = plt.subplots(figsize=(8, 3.6))
ax.barh(plot.feature, plot.contribution, color=colours, alpha=.85)
ax.axvline(0, color="#555", lw=.8)
ax.set_xlabel("effect on this forecast, kg/ha")
ax.set_title("Why this forecast, and not last season's yield")
plt.tight_layout(); plt.show()'''),
        ("md", """The decomposition is additive and it reconciles on screen, which is a
deliberate constraint: an explanation whose parts do not sum to the number
above them teaches a reader to distrust both.

It is also withheld where it would mislead. A forecast more than one season out
is **chained** — its `prev_yield` is itself a forecast — so attributing effects
to inputs that were never observed would dress a guess as an analysis. The app
says that instead, and a test asserts it."""),
        ("md", """### Interpretation

The explainability claim in the project title is implemented and reaches the
interface, which is where it has to be: a planner can see that a forecast is
high because the district is irrigated and trending up, not because an opaque
model said so.

Two things are worth noting as findings rather than features. The agreement
between SHAP and the ablation makes the weather conclusion harder to dismiss as
an artefact of one method. And the anchor exclusion is a detail that
separates an explanation from a plausible-looking chart — permuting
`prev_yield` would have produced the largest bar on the plot while measuring
nothing about the model at all."""),
    ])


def build_09() -> None:
    write("09_forecasting.ipynb", [
        ("md", """# 09 — The forecast

Everything before this measured the model on seasons that have already
happened. This notebook is the product: the forecasts the system actually
publishes, how far they go, and what is attached to each one so a reader knows
how much to trust it.

It is also where the two horizon constants come from, and why they differ."""),
        ("code", BOOTSTRAP),
        ("code", '''from src.forecast import MEASURED_HORIZON, PUBLISH_HORIZON, horizon_band

horizon = pd.read_csv(resolve("tables") / "forecast_horizon.csv")
print(f"{len(horizon)} published forecasts, "
      f"{horizon.seasons_ahead.min()}-{horizon.seasons_ahead.max()} seasons ahead")
print(f"Seasons covered: "
      f"{sorted(set(zip(horizon.season, horizon.year)))[:3]} ... "
      f"{sorted(set(zip(horizon.season, horizon.year)))[-1]}")
horizon.head(3)[["district", "season", "year", "prev_yield", "forecast_kg_ha",
                 "lower_kg_ha", "upper_kg_ha", "seasons_ahead", "band"]].round(0)'''),
        ("md", """Each row carries a point forecast, an **80% interval**, how many seasons ahead
it is, and a band label. Nothing is published as a bare number."""),
        ("code", '''detail = horizon.assign(width=horizon.upper_kg_ha - horizon.lower_kg_ha)
summary = (detail.groupby(["seasons_ahead", "season", "year", "band"])
           .agg(districts=("district", "size"),
                mean_forecast=("forecast_kg_ha", "mean"),
                mean_interval_width=("width", "mean"),
                expected_mae=("expected_mae_kg_ha", "first"),
                measured_coverage=("interval_coverage", "first"))
           .reset_index())
summary["measured_coverage"] = (100 * summary.measured_coverage).round(1)
print(summary.round({"mean_forecast": 0, "mean_interval_width": 0,
                     "expected_mae": 1}).to_string(index=False))'''),
        ("md", """Three things move together as the horizon lengthens: the expected error rises
(275 → 390 kg/ha), the interval widens to match (851 → 1,176 kg/ha), and the
measured coverage of that interval slips below its nominal 80%.

The band label changes too — the first year is served as a **Forecast**,
anything beyond it as an **Outlook**. All of it is shown rather than smoothed
over, because a forecast four years out that looks exactly like one six months
out is misleading by presentation alone."""),
        ("md", """## Why the horizon stops where it does

Two constants, and they are deliberately different."""),
        ("code", '''print(f"MEASURED_HORIZON  {MEASURED_HORIZON} steps   — how far the backtest scores")
print(f"PUBLISH_HORIZON   {PUBLISH_HORIZON} steps   — how far the system will serve")
print(f"                  (~{PUBLISH_HORIZON // 2} years beyond the last published season)\\n")

skill = pd.read_csv(resolve("tables") / "horizon_skill.csv")
cov = pd.read_csv(resolve("tables") / "interval_coverage.csv").query("level == 0.8")

fig, ax = plt.subplots(figsize=(10, 3.4))
ax.bar(skill.seasons_ahead, skill.skill_pct, color="#1d6b5a", alpha=.7,
       label="skill over naive, %")
twin = ax.twinx()
twin.plot(cov.seasons_ahead, 100 * cov.realtime, "o-", color="#b5502f",
          label="real-time interval coverage, %")
twin.axhline(80, color="#b5502f", ls="--", lw=1)
twin.axhline(70, color="#999", ls=":", lw=1)
ax.axvline(PUBLISH_HORIZON + .5, color="#333", lw=1.4)
ax.text(PUBLISH_HORIZON + .7, ax.get_ylim()[1] * .8, "publish\\nhorizon", fontsize=8)
ax.set_xlabel("seasons ahead"); ax.set_ylabel("skill, %")
twin.set_ylabel("coverage, %")
ax.legend(loc="upper left", frameon=False, fontsize=8)
twin.legend(loc="lower left", frameon=False, fontsize=8)
plt.tight_layout(); plt.show()'''),
        ("md", """Skill — the green bars — does not decay. The model still beats a naive
forecast eight and more seasons out, because it is mostly exploiting a
district's level and trend, and those persist.

Coverage — the orange line — does. An 80% interval that actually contains the
outcome 75% of the time is tolerable; one that contains it 68% of the time is
not an 80% interval, and publishing it would be a false promise.

So the system **measures** as far as the backtest supports and **publishes**
only as far as its intervals hold. The cut is derived from this figure, not
chosen: `PUBLISH_HORIZON` is computed from the coverage table at import time,
against a tolerance of 10 percentage points."""),
        ("md", """## The track record behind the forecast

The same model, run as it would have been run at the time, on seasons whose
outcomes are now known."""),
        ("code", '''past = pd.read_csv(resolve("tables") / "past_predictions.csv")
print(f"{len(past):,d} hindcasts, origins {past.origin.min()}-{past.origin.max()}")
print(f"Stress-test rows (2021+): {int(past.stress_year.sum())}\\n")

district = "Kurunegala"
for season in ("Maha", "Yala"):
    block = past[(past.district == district) & (past.season == season)]
    print(f"{district} {season}: MAE {abs(block.predicted - block.actual).mean():.0f} kg/ha "
          f"over {len(block)} seasons")'''),
        ("code", '''fig, ax = plt.subplots(figsize=(11, 3.6))
block = past[(past.district == district) & (past.season == "Yala")].sort_values("origin")
ax.plot(block.origin, block.actual, color="#1d6b5a", lw=2, marker="o", ms=4,
        label="recorded")
ax.plot(block.origin, block.predicted, color="#b5502f", lw=1.6, ls="--",
        marker="s", ms=3.5, label="the model, run at the time")

future = horizon[(horizon.district == district) & (horizon.season == "Yala")]
if len(future):
    ax.errorbar(future.year, future.forecast_kg_ha,
                yerr=[future.forecast_kg_ha - future.lower_kg_ha,
                      future.upper_kg_ha - future.forecast_kg_ha],
                fmt="D", color="#2a6f97", ms=6, capsize=3, label="forecast, 80% interval")
ax.set_ylabel("kg/ha"); ax.legend(frameon=False, fontsize=8)
ax.set_title(f"{district} Yala — hindcast, record, and what the system now forecasts")
plt.tight_layout(); plt.show()'''),
        ("md", """This is the chart the application serves, and the reason it serves three
series rather than one. A forecast shown alone invites the reader to trust it;
a forecast shown against the model's own track record on the same district lets
them judge it.

## What the application does with all this"""),
        ("code", '''served = horizon[["district", "season", "year", "forecast_kg_ha", "lower_kg_ha",
                  "upper_kg_ha", "expected_accuracy_pct", "interval_coverage",
                  "band", "member_spread"]]
print(served.head(6).round(1).to_string(index=False))
print("\\nEvery column here appears on screen:")
print("  forecast + interval        the number and its range")
print("  expected_accuracy_pct      measured, at this horizon, not overall")
print("  interval_coverage          how often this interval has actually held")
print("  band                       Forecast / Outlook — how far out it is")
print("  member_spread              how much the four members disagree")'''),
        ("md", """`member_spread` requires clarification. It is **not** an uncertainty estimate and the
application does not present it as one — four models trained on the same data
agreeing indicates that they share assumptions, not that they are right. The
calibrated interval is the uncertainty estimate; the spread is a diagnostic."""),
        ("md", """### Interpretation

The system publishes **8 seasons ahead**, about four years, and stops there
because that is where its intervals stop holding — not because of the data
ending or a round number.

Everything a user sees is measured rather than assumed: the accuracy figure is
for that horizon specifically, the interval is calibrated on real-time
residuals, and the track record is the same model run as it would have been run
at the time. The system's own limits are part of its output.

This notebook summarises the argument of the project. The forecast is
modest — a single-digit improvement over a three-season average — and it is
transparent about that limitation, which is what makes it usable for planning."""),
    ])


if __name__ == "__main__":
    print("building notebooks")
    build_01()
    build_02()
    build_03()
    build_04()
    build_05()
    build_06()
    build_07()
    build_08()
    build_09()
