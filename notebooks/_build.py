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
        ("md", """### What this tells us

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

An earlier experiment removed statistical outliers by z-score and accuracy got
*worse*: Hambantota's high yields and the post-war recovery in the north are
real agronomy, and cutting them gave the model a narrower picture of how paddy
behaves. The distinction is recorded in `docs/DECISIONS.md` D-21.

The carried-forward rule matters most. Those rows flatter any persistence
baseline, because persistence predicts a repeated figure exactly."""),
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
        ("md", """### What this tells us

Cleaning removed 1.1% of rows, and the accuracy barely moved — it got
*marginally worse*, which is the honest direction. Carried-forward rows were
trivially easy to predict, so removing them makes the remaining test harder.

That is the point worth carrying into evaluation: a cleaning step that improves
your headline number deserves more suspicion than one that does not."""),
    ])


def build_03() -> None:
    write("03_eda.ipynb", [
        ("md", """# 03 — Exploratory data analysis

What the data looks like before any modelling: how yield has moved, how the two
seasons differ, what the climate zones do, and the one period where the series
breaks."""),
        ("code", BOOTSTRAP),
        ("code", '''panel = pd.read_csv(resolve("interim") / "integrated_panel.csv")
panel = panel[panel[TARGET].notna()]

national = (panel.groupby(["year", "season"])
            .apply(lambda d: np.average(d[TARGET], weights=d.harvested_area_ha.fillna(1)),
                   include_groups=False)
            .rename("yield").reset_index())

fig, ax = plt.subplots(figsize=(11, 3.6))
for season, colour in (("Maha", "#1d6b5a"), ("Yala", "#c2683a")):
    block = national[national.season == season]
    ax.plot(block.year, block["yield"], color=colour, lw=2, label=season, marker="o", ms=3)
ax.axvspan(2021, 2025, color="#b5502f", alpha=.10)
ax.text(2023, ax.get_ylim()[0] + 150, "agrochemical ban", ha="center", fontsize=8, color="#b5502f")
ax.set_title("National paddy yield, extent-weighted"); ax.set_ylabel("kg/ha")
ax.legend(frameon=False); plt.tight_layout(); plt.show()'''),
        ("md", """National yield rose about 40% between 1982 and 2019, from roughly 3,400 to
4,850 kg/ha. That trend is the single most important fact for the modelling
design: a model predicting the *level* of yield would spend most of its
capacity predicting the trend, and a tree model — which cannot extrapolate
beyond the range it was trained on — would systematically under-predict every
future season.

It is why the models predict the **change** from the previous same season
instead. Notebook 06 tests that choice rather than assuming it."""),
        ("code", '''by_season = panel.groupby("season")[TARGET].agg(["mean", "std", "count"]).round(1)
print(by_season.to_string())

wins = (national.pivot(index="year", columns="season", values="yield").dropna())
maha_higher = (wins["Maha"] > wins["Yala"]).mean()
print(f"\\nMaha out-yields Yala in {maha_higher:.0%} of years — often, but not always.")'''),
        ("code", '''zonal = (panel.groupby(["climate_zone", "season"])
         .agg(yield_mean=(TARGET, "mean"),
              rain=("rain_total_season", "mean"),
              irrigation=("major_irrigation_share", "mean"))
         .round(2).reset_index())
print(zonal.to_string(index=False))'''),
        ("md", """The zones explain a great deal on their own. In Yala the Dry zone receives the
*least* rain and produces the *highest* yield — because it is irrigated, while
the Wet zone is largely rainfed.

This is why a raw rainfall-versus-yield correlation is misleading: it mostly
measures geography. Any weather analysis has to work *within* a district."""),
        ("code", '''break_table = []
baseline = panel[panel.year.between(2018, 2020)].groupby("season")[TARGET].mean()
for year in range(2021, 2026):
    block = panel[panel.year == year].groupby("season")[TARGET].mean()
    for season in ("Maha", "Yala"):
        if season in block:
            break_table.append({"season": season, "year": year,
                                "yield": round(block[season], 1),
                                "vs 2018-20": f"{100 * (block[season] / baseline[season] - 1):+.1f}%"})
print(pd.DataFrame(break_table).to_string(index=False))'''),
        ("md", """### What this tells us

Three things shape everything that follows.

**The trend is strong**, so the modelling target is the change from last
season, not the level.

**Geography dominates the cross-section**, so weather must be judged within a
district rather than across the country.

**2021 is a structural break.** The April 2021 agrochemical import ban cut Maha
yield by over a third — a policy shock no model trained on earlier data could
anticipate. Those years are held out of every headline figure and reported
separately as a stress test."""),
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
interactions and extends to districts unseen in training. Note that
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
        ("md", """### What this tells us

The feature set is small — around 20 columns — and most of its weight sits in
the lagged agriculture. That is a design choice forced by the data: 1,236
usable district-seasons cannot support a wide feature matrix, and notebook 06
shows what happens when more weather columns are added anyway.

The leakage rule is the part worth defending in a viva. It is the difference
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
notebook 06: the honest headline of this project is a single-digit improvement
over a three-season average, not a transformation."""),
        ("code", '''tests = pd.read_csv(resolve("tables") / "significance_tests.csv")
print(tests.to_string(index=False))'''),
        ("md", """### What this tells us

The moving average is a strong baseline — 337 kg/ha, about 9% of mean yield.
Linear regression beats it by 52 kg/ha and the paired bootstrap says that is
significant: the 95% interval, [-74.8, -29.3], excludes zero.

Note what the same table says about the tree models, and that the interval is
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
        ("md", """XGBoost improves by 42.5 kg/ha (9.4%) and random forest by 25.6 (5.6%) when
they predict the change instead of the level. Linear regression is unmoved —
to fifteen decimal places — which is the expected result and a useful check
that nothing else changed: subtracting `prev_yield` from the target when
`prev_yield` is already a feature is a reparameterisation a linear model
absorbs exactly.

That the arithmetic comes out as predicted is weak evidence the harness is
sound. It is still evidence."""),
        ("md", """## 2. Does weather help?

This is RQ2, and the answer is the most uncomfortable finding in the project.
The ablation withholds every weather column and compares."""),
        ("code", '''ablation = pd.read_csv(resolve("tables") / "rq2_weather_ablation.csv")
print(ablation.round(2).to_string(index=False))'''),
        ("code", '''vs_base = pd.read_csv(resolve("tables") / "backtest_vs_baseline.csv")
print(vs_base.to_string(index=False))'''),
        ("md", """Weather helps every model, by 1.2% to 5.9%. But look at the second table: over
26 rolling origins, **not one** of those differences is significant — every
confidence interval spans zero.

So the honest statement is: *local weather up to the cut-off does not measurably
improve mean district-season accuracy*. Not "weather does not matter for paddy".

The distinction is the subject of a separate line of work, and it resolves into
three parts:

- in the **tails** weather matters enormously — error rises 53-61% in the most
  unusual seasons;
- but the damaging part of the season falls **after** the cut-off, so the
  forecast cannot see it;
- a climate index *can* partly see it (NINO3.4 against post-cut-off rainfall,
  r = -0.516) but the signal is national and the record is 26 origins, which is
  not enough to improve a district forecast.

Adding more weather carriers was tested directly and made things **worse**."""),
        ("code", '''dilution = pd.read_csv(resolve("tables") / "weather_dilution.csv")
print(dilution.round(2).to_string(index=False))'''),
        ("md", """More weather columns, monotonically worse in exactly the seasons weather should
help with. The diagnosis is dimensionality: 38 weather columns over roughly
1,000 rows means the model extrapolates, and it extrapolates worst where the
inputs are most extreme.

One weather member is kept in the ensemble. That is a deliberate, tested
position rather than an omission."""),
        ("md", """## 3. The ensemble

Twelve model families were fitted and the combination searched over them."""),
        ("code", '''alt = pd.read_csv(resolve("tables") / "alt_models_summary.csv")
print(alt.head(10).round(2).to_string(index=False))'''),
        ("code", '''ens = pd.read_csv(resolve("tables") / "ensemble_results.csv")
print(f"Combinations evaluated: {len(ens):,d}")
print(ens.head(5).round(2).to_string(index=False))
print("\\nThe top combinations sit within 1 kg/ha of each other — the choice")
print("among them is not resolvable at this sample size, so the deployed")
print("ensemble is the simplest of them: equal weights, four members.")'''),
        ("code", '''import json
metrics = json.loads((resolve("models") / "final_ensemble_metrics.json").read_text())
for key, value in metrics.items():
    print(f"  {key:28} {value}")'''),
        ("md", """### What this tells us

The deployed model is an **equal-weight average of four members** — two linear
(Huber, Bayesian ridge), two gradient-boosted (XGBoost, LightGBM), three
predicting the change and one the ratio, with weather entering through one
member.

It reaches **306.31 kg/ha MAE**, a **7.3% improvement** over the three-season
moving average. Equal weights were chosen over fitted weights because the
search could not distinguish the top combinations: when the differences are
inside the noise, the simpler object is the defensible one.

Nothing here is a large win. The value of the work is that the size of the win
is measured honestly, with intervals, against a baseline that was not chosen to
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

print(f"Positive bias of {error.mean():+.0f} kg/ha: the model slightly over-forecasts.")
print("It is small against an MAE of 306 but it is systematic, and it is")
print("reported rather than centred away.")'''),
        ("md", """## Accuracy depends on what you aggregate to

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
        ("md", """## How far ahead it still works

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
were broken. The orange line is the honest one: intervals built only from what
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
        ("md", """### What this tells us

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

A yield forecast nobody can interrogate is not usable by an extension officer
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
        ("md", """## Per-model: SHAP on the tree member"""),
        ("code", '''shap_values = pd.read_csv(resolve("tables") / "rq3_shap_xgboost.csv")
print(shap_values.head(12).round(2).to_string(index=False))

weather_rows = shap_values[shap_values.feature.str.contains("rain|temp|humidity")]
share = weather_rows.mean_abs_shap.sum() / shap_values.mean_abs_shap.sum()
print(f"\\nWeather features carry {share:.1%} of total attributed effect,")
print(f"spread over {len(weather_rows)} columns, and every one of them ranks")
print("below every agricultural term.")'''),
        ("md", """So weather is used — about a sixth of attributed effect — but no single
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
        ("md", """### What this tells us

The explainability claim in the project title is implemented and reaches the
interface, which is where it has to be: a planner can see that a forecast is
high because the district is irrigated and trending up, not because an opaque
model said so.

Two things are worth noting as findings rather than features. The agreement
between SHAP and the ablation makes the weather conclusion harder to dismiss as
an artefact of one method. And the anchor exclusion is the kind of detail that
separates an explanation from a plausible-looking chart — permuting
`prev_yield` would have produced the largest bar on the plot while measuring
nothing about the model at all."""),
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
