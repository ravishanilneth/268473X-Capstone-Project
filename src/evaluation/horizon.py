"""How far ahead can this system forecast, and what does each step cost?

The deployed horizon is not a guess and not a round number. It is the range
over which degradation has actually been measured, and this module is the
measurement. It was previously run ad hoc, which meant the published horizon
rested on numbers that could not be reproduced; running it here writes
``reports/tables/horizon_error.csv``, which ``src/forecast.py`` then loads, so
the forecast and its stated accuracy can never drift apart.

Method
------
For each origin year ``T``, everything from ``T`` onward is hidden: the
ensemble is refitted on seasons strictly before ``T``, and the chain then runs
forward exactly as the deployed system does, in calendar order:

=====  ==========  ===============================================
Step   Season      Anchor
=====  ==========  ===============================================
1      Yala T      recorded Yala T-1, plus weather to the cut-off
2      Maha T      recorded Maha T-1, no weather yet
3      Yala T+1    the step-1 *forecast*
4      Maha T+1    the step-2 *forecast*
...    ...         the forecast two steps back
=====  ==========  ===============================================

Steps 1 and 2 have real anchors, because a season's same-season predecessor
falls in year ``T-1``. From step 3 the anchor is the system's own output, and
error begins to compound. The regimes mirror the deployed path exactly: step 1
uses the full four-member ensemble, and every later step uses only the members
that need no weather, because weather for an unstarted season does not exist.

Each step is then scored against what was actually recorded. Nothing from year
``T`` or later touches the fit, so every figure is out of sample.

Run directly::

    python -m src.evaluation.horizon
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from src.config import CFG, TARGET, resolve
from src.features.build import add_lag_features
from src.models.ensemble import EnsembleYieldModel
from src.models.search import expand_features, feature_sets, load_frame
from src.models.train import metrics
from src.features.weather import add_nonlinear_and_interaction_terms

warnings.filterwarnings("ignore")

# How far to chain. Deliberately set past the point of usefulness rather than
# at it, so where to stop is a finding rather than an assumption.
#
# The cost of reaching further is not the whole scoring window - an earlier note
# in D-24 claimed it was, and that was wrong. Scoring ends at 2020 because
# 2021-2025 is the agrochemical-ban period, and a step k needs an origin whose
# k-th season ahead still falls inside that window. So the last usable origin is
# ``2020 - (k-1)//2``: every two extra steps costs exactly one origin, and the
# estimate widens gradually instead of becoming impossible.
MAX_STEPS = 16

# The last year with published outcomes that the headline may rest on. 2021+ is
# the agrochemical-ban stress period (D-09) and is excluded from every
# horizon figure, exactly as it is excluded from the headline metric.
LAST_SCORED_YEAR = CFG["split"]["stress_test"]["start"] - 1

# The earliest origin with enough history behind it to train on, matching
# the main backtest in src/models/ensemble.py.
FIRST_ORIGIN = 1995

STATIC_COLUMNS = [
    "climate_zone", "major_irrigation_share", "official_annual_rainfall_mm",
    "wet_zone_share", "intermediate_zone_share", "dry_zone_share",
    "conflict_affected_district",
]


def step_season(origin: int, step: int) -> tuple[str, int]:
    """The season reached ``step`` places after origin ``T``, in calendar order.

    Yala T, Maha T, Yala T+1, Maha T+1, ... Maha is labelled by its starting
    year, so Maha T begins in October of T and ends the following March; it
    therefore follows Yala T rather than preceding it.

    >>> [step_season(2015, k) for k in (1, 2, 3, 4)]
    [('Yala', 2015), ('Maha', 2015), ('Yala', 2016), ('Maha', 2016)]
    """
    return ("Yala" if step % 2 else "Maha"), origin + (step - 1) // 2


def chain_from_origin(panel: pd.DataFrame, weather: pd.DataFrame, frame: pd.DataFrame,
                      sets: dict, origin: int, max_steps: int) -> pd.DataFrame:
    """Refit at ``origin`` and forecast forward, feeding each step into the next."""
    history = frame[frame["year"] < origin]
    if len(history) < 200:
        return pd.DataFrame()

    model = EnsembleYieldModel(sets).fit(history)
    # Members that reference no weather column, for every step after the first.
    weather_free = [m for m in model.fitted_
                    if not any(c.startswith(("x_", "xs_")) for c in m[1])]

    working = panel[panel["year"] < origin].copy()
    rows = []

    for step in range(1, max_steps + 1):
        season, year = step_season(origin, step)
        if year > LAST_SCORED_YEAR:
            break

        stubs = []
        for district in sorted(panel["district"].unique()):
            seen = working[(working["district"] == district)
                           & (working["season"] == season)]
            seen = seen[seen[TARGET].notna()]
            if seen.empty:
                continue
            latest = seen.sort_values("year").iloc[-1]
            stub = {"district": district, "season": season, "year": year, TARGET: np.nan,
                    "sown_area_ha": np.nan, "harvested_area_ha": np.nan}
            for column in STATIC_COLUMNS:
                if column in latest.index:
                    stub[column] = latest[column]
            stubs.append(stub)
        if not stubs:
            break

        combined = pd.concat([working, pd.DataFrame(stubs)], ignore_index=True)
        combined = combined.drop(
            columns=[c for c in combined.columns if c.startswith(("x_", "xs_"))],
            errors="ignore")
        combined = combined.merge(weather, on=["district", "year", "season"], how="left")
        combined = add_nonlinear_and_interaction_terms(combined)
        combined = expand_features(add_lag_features(combined))

        target = combined[(combined["season"] == season) & (combined["year"] == year)]
        target = target[target["prev_yield"].notna()].copy()
        if target.empty:
            break

        if step == 1:
            target["forecast"] = model.predict(target)
        else:
            # No weather can exist for a season that has not started, so the
            # weather-free members carry these steps - as in the deployed path.
            anchor = target["prev_yield"].to_numpy(dtype=float)
            stacked = []
            for _, columns, mode, pipeline in weather_free:
                raw = pipeline.predict(target[columns])
                stacked.append(anchor + raw if mode == "change" else anchor * raw)
            target["forecast"] = np.mean(np.column_stack(stacked), axis=1)

        truth = frame[(frame["season"] == season) & (frame["year"] == year)][
            ["district", TARGET]].rename(columns={TARGET: "actual"})
        scored = target[["district", "season", "year", "forecast"]].merge(
            truth, on="district", how="inner")
        scored["origin"] = origin
        scored["seasons_ahead"] = step
        rows.append(scored)

        # Promote this step's forecast so the next step can anchor on it.
        promoted = target[["district", "season", "year", "forecast"]].rename(
            columns={"forecast": TARGET})
        for column in STATIC_COLUMNS:
            if column in target.columns:
                promoted[column] = target[column].to_numpy()
        promoted["sown_area_ha"] = np.nan
        promoted["harvested_area_ha"] = np.nan
        working = pd.concat([working, promoted], ignore_index=True)

    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def run(max_steps: int = MAX_STEPS, first_origin: int = FIRST_ORIGIN) -> pd.DataFrame:
    """Chain from every usable origin and return one row per district-step."""
    panel = pd.read_csv(resolve("interim") / "integrated_panel.csv")
    weather = pd.read_csv(resolve("interim") / "weather_features.csv")
    frame = load_frame()
    sets = feature_sets(frame)

    # Only origins that can reach the *full* horizon are used, so every step is
    # measured on the same set of origins. Letting early steps draw on more
    # origins than late ones would make the degradation curve partly an
    # artefact of which years each step happened to see - the same comparability
    # trap found in D-23.
    last_origin = LAST_SCORED_YEAR - (max_steps - 1) // 2

    chains = []
    for origin in range(first_origin, last_origin + 1):
        chain = chain_from_origin(panel, weather, frame, sets, origin, max_steps)
        if not chain.empty:
            chains.append(chain)
        print(f"  origin {origin}: {0 if chain.empty else int(chain['seasons_ahead'].max())} steps scored")
    return pd.concat(chains, ignore_index=True) if chains else pd.DataFrame()


def skill_by_step(chains: pd.DataFrame, frame: pd.DataFrame,
                  seed: int = 7) -> pd.DataFrame:
    """Does each step still beat the alternative a planner actually has?

    That alternative is not another model: it is repeating the last recorded
    same-season yield, which is what anyone would do without this system. The
    baseline is fixed at the origin, so it cannot improve as the horizon grows,
    while the chained forecast keeps tracking each district's trend. This is
    the test that decides where the horizon stops - not a round number of
    years, and not the point where error simply looks large.
    """
    anchor = (frame[["district", "season", "year", TARGET]]
              .rename(columns={TARGET: "anchor", "year": "anchor_year"}))
    merged = chains.assign(anchor_year=chains["origin"] - 1).merge(
        anchor, on=["district", "season", "anchor_year"], how="left")
    merged = merged[merged["anchor"].notna()].copy()
    merged["ae_model"] = (merged["forecast"] - merged["actual"]).abs()
    merged["ae_naive"] = (merged["anchor"] - merged["actual"]).abs()

    rng = np.random.default_rng(seed)
    rows = []
    for step, block in merged.groupby("seasons_ahead"):
        # Paired by origin, as everywhere else in this project: the two
        # predictors are scored on identical district-seasons.
        per_origin = block.groupby("origin")[["ae_model", "ae_naive"]].mean()
        difference = (per_origin["ae_model"] - per_origin["ae_naive"]).to_numpy()
        index = rng.integers(0, len(difference), (20_000, len(difference)))
        means = difference[index].mean(axis=1)
        low, high = np.percentile(means, [2.5, 97.5])
        rows.append({
            "seasons_ahead": int(step), "season": block["season"].iloc[0],
            "n": len(block),
            "model_mae": round(block["ae_model"].mean(), 2),
            "naive_mae": round(block["ae_naive"].mean(), 2),
            "skill_pct": round((1 - block["ae_model"].mean() / block["ae_naive"].mean()) * 100, 2),
            "ci_low": round(float(low), 2), "ci_high": round(float(high), 2),
            "significant": bool((low < 0) == (high < 0)),
        })
    return pd.DataFrame(rows)


def skill_by_block(chains: pd.DataFrame, frame: pd.DataFrame,
                   blocks: tuple[tuple[int, int], ...], seed: int = 11) -> pd.DataFrame:
    """The same skill test, pooled over ranges of steps rather than per step.

    With roughly twenty origins a single step's bootstrap interval is wide, so
    individual steps flicker in and out of significance for reasons that are
    noise rather than structure - in one run steps 4 and 5 failed while 6 to 12
    passed, which no mechanism explains. Pooling adjacent steps is the sounder
    reading, and it is what the horizon cap is set from.
    """
    anchor = (frame[["district", "season", "year", TARGET]]
              .rename(columns={TARGET: "anchor", "year": "anchor_year"}))
    merged = chains.assign(anchor_year=chains["origin"] - 1).merge(
        anchor, on=["district", "season", "anchor_year"], how="left")
    merged = merged[merged["anchor"].notna()].copy()
    merged["ae_model"] = (merged["forecast"] - merged["actual"]).abs()
    merged["ae_naive"] = (merged["anchor"] - merged["actual"]).abs()

    rng = np.random.default_rng(seed)
    rows = []
    for low, high in blocks:
        block = merged[(merged["seasons_ahead"] >= low)
                       & (merged["seasons_ahead"] <= high)]
        if block.empty:
            continue
        per_origin = block.groupby("origin")[["ae_model", "ae_naive"]].mean()
        difference = (per_origin["ae_model"] - per_origin["ae_naive"]).to_numpy()
        index = rng.integers(0, len(difference), (20_000, len(difference)))
        means = difference[index].mean(axis=1)
        ci_low, ci_high = np.percentile(means, [2.5, 97.5])
        rows.append({
            "steps": f"{low}-{high}", "years": f"{low / 2:.1f}-{high / 2:.1f}",
            "n": len(block),
            "model_mae": round(block["ae_model"].mean(), 2),
            "naive_mae": round(block["ae_naive"].mean(), 2),
            "skill_pct": round((1 - block["ae_model"].mean() / block["ae_naive"].mean()) * 100, 2),
            "ci_low": round(float(ci_low), 2), "ci_high": round(float(ci_high), 2),
            "significant": bool((ci_low < 0) == (ci_high < 0)),
        })
    return pd.DataFrame(rows)


def summarise(chains: pd.DataFrame) -> pd.DataFrame:
    """Per-step accuracy, plus how many origins contributed to each step."""
    rows = []
    for step, block in chains.groupby("seasons_ahead"):
        scored = metrics(block["actual"].to_numpy(), block["forecast"].to_numpy())
        rows.append({
            "seasons_ahead": int(step),
            "years_ahead": int(step) / 2,
            "origins": block["origin"].nunique(),
            "n": scored["n"],
            "mae": round(scored["mae"], 2),
            "rmse": round(scored["rmse"], 2),
            "r2": round(scored["r2"], 3),
            "accuracy_pct": round(100 - scored["mape"], 2),
        })
    table = pd.DataFrame(rows).sort_values("seasons_ahead").reset_index(drop=True)
    first = table.loc[table["seasons_ahead"] == 1, "mae"]
    if len(first):
        table["vs_1_step_pct"] = ((table["mae"] / float(first.iloc[0]) - 1) * 100).round(1)
    # Every step must rest on the same origins, or the curve reports which years
    # each step saw rather than what the extra step cost.
    assert table["origins"].nunique() == 1, (
        f"steps drew on different origin counts: {table['origins'].tolist()}")
    return table


def _main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS,
                        help="how many seasons ahead to chain (2 steps = 1 year)")
    parser.add_argument("--first-origin", type=int, default=FIRST_ORIGIN)
    args = parser.parse_args(argv)

    max_steps, first_origin = args.max_steps, args.first_origin
    last_origin = LAST_SCORED_YEAR - (max_steps - 1) // 2
    print(f"Chaining up to {max_steps} seasons ahead "
          f"({max_steps / 2:.1f} years) from origins "
          f"{first_origin}-{last_origin} ({last_origin - first_origin + 1} origins).")
    print("Each step after the first is anchored on the step before it, so this "
          "measures\ncompounding rather than assuming it.\n")

    chains = run(max_steps=max_steps, first_origin=first_origin)
    if chains.empty:
        print("No chain could be built.")
        return 1

    table = summarise(chains)
    print(f"\n{'=' * 78}")
    print("Measured degradation by horizon")
    print("=" * 78)
    print(table.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))

    output = resolve("tables") / "horizon_error.csv"
    table.to_csv(output, index=False)
    detail = resolve("tables") / "horizon_chains.csv"
    chains.to_csv(detail, index=False)

    # Each step alternates season, so step 1 is Yala and step 2 is Maha. The
    # raw curve therefore zigzags, because Maha is intrinsically harder - not
    # because the horizon improves every other step. Split it out.
    print(f"\n{'=' * 78}")
    print("Degradation within each season, which is the appropriate reading")
    print("=" * 78)
    chains = chains.assign(absolute_error=(chains["forecast"] - chains["actual"]).abs())
    for season in ("Yala", "Maha"):
        block = chains[chains["season"] == season]
        if block.empty:
            continue
        curve = block.groupby("seasons_ahead")["absolute_error"].mean().round(1)
        print(f"  {season}: " + "  ".join(f"{s}:{v:,.0f}" for s, v in curve.items()))

    # Where the chain stops being worth offering. Not a round number of years,
    # and not where the error merely looks large: the test is whether a step
    # still beats repeating the last recorded season.
    print(f"\n{'=' * 78}")
    print("Against the alternative a planner has: repeat the last recorded season")
    print("=" * 78)
    skill = skill_by_step(chains, load_frame())
    print(skill.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
    skill_output = resolve("tables") / "horizon_skill.csv"
    skill.to_csv(skill_output, index=False)

    beaten = skill[skill["significant"] & (skill["skill_pct"] > 0)]
    print(f"\nSteps that significantly beat the naive alternative: "
          f"{len(beaten)} of {len(skill)}.")

    # Pooled over blocks of four steps, which is the reading the cap rests on.
    print(f"\n{'=' * 78}")
    print("Pooled over blocks of steps, which is less noise-prone per step")
    print("=" * 78)
    blocks = tuple((low, min(low + 3, max_steps))
                   for low in range(1, max_steps + 1, 4))
    pooled = skill_by_block(chains, load_frame(), blocks)
    print(pooled.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
    pooled_output = resolve("tables") / "horizon_skill_blocks.csv"
    pooled.to_csv(pooled_output, index=False)

    useful = pooled[pooled["significant"]]
    if len(useful):
        limit = int(useful["steps"].iloc[-1].split("-")[1])
        print(f"\nThe last block that still beats simply repeating the previous season "
              f"ends at\nstep {limit} - {limit / 2:.0f} years. Beyond that the forecast "
              "retains positive skill but\ncan no longer be shown to beat assuming "
              "nothing changes, so it is not offered.")

    print(f"\nwritten -> {output}\nwritten -> {detail}\nwritten -> {skill_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
