# Decision log

Every non-obvious choice, why it was made, and what was rejected. Maintained
continuously — this is the primary evidence of authorship if a viva is called,
and the source material for the "limitations and trade-offs" reflection
required in the final report.

Format: `## D-nn — <decision>` · Date · Decision · Why · Rejected alternatives.

---

## D-01 — Modelling period is 1982–2025, not 1979–2025
**Date:** 2026-09-13

**Decision.** The panel runs 1982–2025, although DCS publishes district yield
from 1979.

**Why.** NASA POWER daily data begins 1981-01-01, so no weather features exist
for 1979–1980. Lag features (previous same-season yield) consume one further
season, making 1982 the first year with a complete feature row.

**Rejected.** Claiming 1979–2025 and quietly dropping the first years, which
would misstate the dataset in Milestone 1.

---

## D-02 — Climate zone comes from the published classification, NOT derived from POWER rainfall
**Date:** 2026-09-13 · **Supersedes an earlier plan to derive it; that plan was tested and falsified.**

**What was originally planned.** Compute `climate_zone` ∈ {Dry, Intermediate,
Wet} from mean annual POWER rainfall per district over the 1991–2020 normal
period, applying the published thresholds (Wet > 2500 mm, Intermediate
1750–2500 mm, Dry < 1750 mm). The reasoning was that the zones are *defined* by
rainfall, so deriving beats transcribing.

**What the data showed.** The derivation is wrong. Applying the thresholds to
POWER rainfall classifies **zero** districts as Wet and 21 of 25 as Dry.
Ratnapura, firmly in the Wet Zone, comes out at 1535 mm against a real value of
roughly 3500–4000 mm. MERRA-2's ~55 km grid cannot resolve the orographic
uplift that produces southwest and hill-country rainfall, so it underestimates
it severely.

**Decision — RESOLVED 2026-09-14.** `climate_zone` is taken from *Agro-ecological
Regions in Sri Lanka*, published by the **Natural Resources Management Centre,
Department of Agriculture, Sri Lanka** — the official body for this
classification. The layer holds 48 polygons carrying the Department's climatic
zone, agro-ecological region code, and its own mean annual rainfall per region.

Districts straddle zones, because the Department's classification is
sub-district. Rather than hide that, each district gets both a dominant
`climate_zone` *and* explicit `wet/intermediate/dry_zone_share` values,
computed by the same lattice method used for grid cells (`src/data/spatial.py`).
Result: Wet 8, Intermediate 4, Dry 13, all 25 districts matched.

**The quantified POWER bias (a headline validation finding for the report).**
The Department's rainfall figures give an independent, citable reference series
to test POWER against. POWER does not merely run low — it **compresses the
spatial gradient**, and the direction of its error flips by zone:

| Zone | POWER ÷ official | Reading |
|---|---|---|
| Dry | **1.41** (1.24–2.02) | POWER *over*estimates by ~41% |
| Intermediate | 0.94 (0.79–1.13) | roughly unbiased |
| Wet | **0.69** (0.60–0.94) | POWER *under*estimates by ~31% |

Regressing POWER on official rainfall gives a slope of **0.246** — POWER
retains only about a quarter of the true cross-district range — while rank
correlation stays high (Spearman 0.83, Pearson 0.80).

**What follows from this.**
1. `climate_zone` could never have been derived from POWER: the error is not a
   constant offset that thresholds could absorb, it reverses sign by zone.
2. POWER rainfall must **not** be used to compare absolute rainfall *between*
   districts, and must never be quoted as a measurement.
3. It remains defensible for **within-district temporal variation** — whether a
   given season was wetter or drier than that district's own norm — which is
   the signal that actually drives year-to-year yield variation.
4. This is a positive argument for keeping district identity and climate zone
   in the model, so it can learn district-specific rainfall responses rather
   than one global one.

---

## D-03 — Districts are represented by area-weighted grid cells, not a single centroid
**Date:** 2026-09-13 · **Supersedes the original single-centroid plan.**

**What was originally planned.** One POWER request per district, at its
centroid, assuming a coarse grid makes multi-point sampling pointless.

**What the data showed.** With one centroid each, the 25 districts collapse to
only **18 distinct weather series**. NASA POWER serves MERRA-2 on a 0.5° ×
0.625° grid (~55 × 69 km — note: *not* 0.5° × 0.5°, as the project brief
assumed), and six groups of centroids land in the same cell, receiving
byte-identical weather:

    Ampara + Badulla + Monaragala · Batticaloa + Polonnaruwa · Colombo + Gampaha
    Kandy + Matale · Kegalle + Nuwara Eliya · Mullaitivu + Vavuniya

Ampara is coastal dry zone and Badulla is highland. Identical weather for those
two is not a limitation to footnote — it is a defect that would suppress
exactly the signal RQ2 exists to measure.

**Decision.** Each district is represented by *every* MERRA-2 cell overlapping
it, weighted by the share of the district that cell covers. Overlap is measured
by laying a 0.05° lattice over the district polygon and counting in-polygon
points per cell (`src/data/spatial.py`). Boundaries are geoBoundaries gbOpen LKA
ADM2 (2017, ODbL 1.0). Point-in-polygon is plain ray casting, so no GIS
dependency is added.

**Result.** All 25 districts now have distinct series, and requests went *down*,
not up: the districts overlap only **28 distinct cells** in total, and cells
shared between neighbours are downloaded once rather than repeatedly.

**Rejected.** Nudging colliding centroids into separate cells — that
manufactures difference rather than measuring it, and would not withstand scrutiny.

**Limitation still to report.** ~55 km cells cannot represent within-district
climatic variation in Nuwara Eliya, Badulla or Ratnapura faithfully. Area
weighting reduces this but does not remove it; Colombo and Nuwara Eliya are
each covered by a single cell.

---

## D-04 — Unrecognised district names raise, never pass through
**Date:** 2026-09-13

**Decision.** `standardize_district_name()` raises `UnknownDistrictError`
rather than returning the input or `None`.

**Why.** A mis-mapped district silently corrupts the panel with no visible
symptom — rows attach to the wrong weather series and the wrong lag history.
Failing loudly during parsing is far cheaper than discovering it after results
are written up.

---

## D-05 — Scenario A / B construction is gated on explicit approval
**Date:** 2026-09-13

**Decision.** The two prediction framings — Scenario A (mid-season forecast,
lagged agriculture + weather to a cut-off date) and Scenario B (end-of-season
estimation, adding current-season extent) — are not implemented until
explicitly chosen. Feature *functions* are built scenario-agnostically; only
the assembly into a named feature set and the training run are gated.

**Why.** Project owner's instruction. The scenario framing is the core
methodological claim of the project and must be the author's own decision.

---

## D-06 — Production is dropped as a model feature
**Date:** 2026-09-13

**Decision.** `prev_production` is removed from the planned feature set.
Production is still collected where available (Yala only) and retained for the
data-quality analysis below, but it is not used to train anything.

**Why — three independent reasons, any one sufficient.**

1. **Unavailable at source.** The DCS `Production-Maha_Season-1979-2025` URL
   returns an empty 200 response on every attempt — a broken link on the
   portal, not a transient failure. Maha production simply cannot be obtained
   this way, and Maha is the larger of the two seasons.
2. **Informationally redundant.** Production is definitionally
   `harvested extent × average yield`. Both are already features, so
   production adds no information a tree model cannot already construct.
3. **It does not reconcile.** Reconstructing it would import a systematic
   error — see below.

**The reconciliation finding (report this).** Where both are published (Yala,
1,094 district-years), DCS production does *not* equal harvested extent ×
average yield. The ratio is stable at a median of **1.132** and is remarkably
constant across five decades:

| Decade | 1970s | 1980s | 1990s | 2000s | 2010s | 2020s |
|---|---|---|---|---|---|---|
| Median ratio | 1.1335 | 1.1313 | 1.1383 | 1.1319 | 1.1318 | 1.1317 |

So the two published series are internally inconsistent by a consistent ~13%,
implying an undocumented conversion factor of ≈0.88 applied somewhere between
the crop-cutting yield estimate and the published production figure. This is a
genuine finding about official data, and falls within the
"document failures and trade-offs" material the Student Guide asks for.

**Rejected.** Reconstructing Maha production as `extent × yield × 0.88`. That
would bake an unexplained calibration constant into a feature that carries no
information, and would make Maha and Yala production non-comparable.

---

## D-07 — Zero yields are missing data, and are converted to NaN
**Date:** 2026-09-13

**Decision.** All 21 district-seasons recording `yield_kg_ha == 0` are
converted to NaN and flagged with `yield_was_zero_coded`, not dropped.

**Why.** Every one falls in a conflict-affected Northern or Eastern district
between 1985 and 1994. Sixteen of the 21 report a **non-zero harvested extent
alongside the zero yield** — Batticaloa 1990 Yala records 13,956 ha harvested
at 0 kg/ha, Trincomalee 1985 Maha records 16,010 ha at 0 kg/ha. A field that
was harvested cannot average zero. These are missing observations written as
zero.

Left untreated they would pull the affected districts' means down by roughly a
third and teach the model that certain districts and years produce nothing.

**Why NaN rather than dropped.** The rows stay visible in coverage reporting,
so the missingness is auditable and can be quantified in the report instead of
disappearing.

---

## D-08 — Both weather aggregation windows are computed upstream of any scenario
**Date:** 2026-09-13

**Decision.** `src/data/preprocessing.py` emits every weather feature twice —
`*_season` over the full cultivation window and `*_cutoff` over the window
truncated at the mid-season cut-off — and commits to neither.

**Why.** Which window is used *is* the definition of a prediction scenario
(D-05), and that choice is gated on explicit approval. Computing both upstream
keeps the data pipeline scenario-agnostic, so choosing or changing a scenario
later costs a column selection rather than a re-run of the whole pipeline.

---

## D-09 — The 2021 agrochemical ban breaks the provisional train/test split
**Date:** 2026-09-14 · **Status: OPEN — needs a decision before any model is trained.**

**What EDA found.** Sri Lanka banned agrochemical imports in April 2021 (lifted
November 2021). Yield collapsed and has not fully recovered:

| vs 2018–20 mean | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|
| Maha | **−36%** | −20% | −17% | −18% | −8% |
| Yala | −2% | **−27%** | −13% | −11% | −4% |

The −36% figure for 2021/22 Maha independently reproduces the **36% decline DCS
itself published**, which is a useful end-to-end validation of this pipeline
against an official statistic.

**Why it is a problem.** The provisional split puts the test set at 2021–2025 —
*every year of it affected by the shock*. A model trained on 1982–2016 cannot
anticipate a policy discontinuity, so evaluating there measures the fertiliser
ban, not the model. Every model would look bad, the persistence baseline would
look bad in the same way, and the comparison between them would be dominated by
a single exogenous event.

**Options.**
1. **Move the test window earlier** (e.g. train ≤2012, validate 2013–2016, test
   2017–2020) and treat 2021–2025 as a separate **stress-test case study**. Gives
   a clean primary evaluation *and* a strong discussion chapter on model
   behaviour under structural break.
2. Keep 2021–2025 as the test set and report explicitly that it is shock-dominated.
3. Add a post-2021 policy indicator feature. Legitimate for 2022 onward (the ban
   was public knowledge by then) but cannot help 2021 itself, and risks looking
   like fitting the answer.

**Recommendation:** option 1, with the shock years reported separately rather
than discarded. Awaiting the project owner's decision.

---

## D-10 — Weather signal survives truncation at the mid-season cut-off
**Date:** 2026-09-14

**Finding.** Correlating weather with yield *within* district and season (on
deviations from each district-season's own mean, so the comparison is not
confounded by irrigation or by the POWER rainfall bias of D-02):

| Feature | Full season | To cut-off | Retained |
|---|---|---|---|
| rain_total | +0.221 | **+0.251** | 113% |
| rain_days | +0.269 | +0.255 | 95% |
| humidity_avg | +0.250 | +0.256 | 102% |
| temp_max | −0.148 | −0.100 | 68% |
| temp_min | +0.067 | +0.061 | 90% |
| temp_avg | +0.032 | +0.074 | 229% |

**Why it matters.** Truncating the weather window at the mid-season cut-off
costs essentially nothing — rainfall correlates *slightly better* at the cut-off
than over the full season, plausibly because late-season rain falls during
ripening and harvest, where it is neutral or harmful rather than beneficial.

This substantially strengthens the case for an early/mid-season forecast
framing: it gives up almost no weather information relative to an end-of-season
estimate, while being far more useful operationally. It does not decide the
scenario question (D-05) — that remains the project owner's call — but it
removes the main technical objection to the early-season option.

---

## D-11 — Rolling-origin backtesting reverses the RQ2 answer
**Date:** 2026-09-14 · **This supersedes the single-split RQ2 result.**

**Why it was added.** The single 2017-2020 test window gives one number per
model over 196 observations, and the paired bootstrap showed XGBoost's apparent
advantage over the baseline was not distinguishable from noise. A single window
also cannot say whether a ranking is stable or an accident of which four years
were held out. Rolling-origin backtesting retrains at every origin year from
1995, giving **26 independent out-of-sample tests** instead of one.

**What changed — RQ2.** On the single window, weather appeared to help slightly
(5 of 6 model-scenario combinations, median +1.4%; re-run on 2026-11-28 on the
current panel, 6 of 6, median +3.1%). Across 26 origins it does not:

| Model | Mean MAE change from adding weather | 95% CI | Win rate |
|---|---:|---|---:|
| XGBoost | −1.6 | [−22.4, +18.7] | 42% |
| Random Forest | +1.5 | [−8.0, +11.8] | 46% |
| **Linear Regression** | **+7.3** | **[+1.9, +13.0]** | **27%** |

Adding weather **significantly worsens** the best model, and does nothing
measurable for the others. The single-window result was noise.

**The RQ2 answer is therefore negative**, and it is well explained rather than
merely observed:
1. Most Sri Lankan paddy is irrigated - overwhelmingly so in the dry zone,
   where most production sits - so seasonal rainfall is buffered. EDA already
   showed the rainfall-yield correlation falling to r = +0.07 in the dry zone.
2. NASA POWER compresses the rainfall gradient and reverses its bias by zone
   (D-02), so the weather features carry real error.
3. Season-level aggregates are too coarse for what matters agronomically, which
   is the timing of water relative to growth stage.

A well-evidenced negative result answering the research question is a
legitimate contribution, and far stronger than a positive claim resting on one
arbitrary window.

**What changed — RQ1.** Only one configuration significantly beats the
strongest baseline across origins:

| Model | Mean MAE difference vs moving average | 95% CI | Win rate | Significant |
|---|---:|---|---:|:--:|
| **Linear Regression (agriculture only)** | **−11.1** | **[−21.4, −0.3]** | **73%** | **yes** |
| Linear Regression (+ weather) | −3.8 | [−16.4, +8.8] | 62% | no |
| Random Forest / XGBoost (either variant) | +13 to +15 | all straddle 0 | 42-50% | no |

So the headline model is **Linear Regression on lagged agriculture and district
context, without weather**. Neither tree model beats a 3-season moving average.

**Interpretation.** Once previous yield is conditioned on, the residual signal
is close to linear and small; roughly 1,600 training rows do not justify the
flexibility of a tree ensemble. This is a finding, not a failure - and it is
a result that a single split would have hidden.

**Disclosed limitation.** Hyperparameters were selected once on 2013-2016 and
reused at every origin rather than re-tuned per origin, so for pre-2017 origins
three hyperparameters were chosen with knowledge of later years. Re-tuning at
every origin would multiply runtime by the grid size; the effect is small
(three numbers, not training data) but it is stated rather than hidden.

---

## D-12 — Why weather shows no predictive benefit, investigated properly
**Date:** 2026-09-14

**The objection, and it is a good one.** Weather demonstrably affects paddy
growth. A result saying otherwise suggests a fault in the work, not a fact
about agriculture. So the null result was investigated rather than accepted.

**Step 1 — is signal being left behind?** Yes. Residuals from the
agriculture-only model still correlate significantly with weather:

| Feature | r with residual | p |
|---|---:|---:|
| rain_total_season | −0.155 | <0.0001 |
| temp_max_season | +0.154 | <0.0001 |
| humidity_avg_season | −0.145 | <0.0001 |
| rain_days_season | −0.130 | <0.0001 |

The signs matter: *more* rain predicts *lower* yield than expected, and *hotter*
predicts higher. Within this dataset the binding constraint is usually excess
water, not drought — consistent with lowland paddy under irrigation, where
supplementary rain adds flood and lodging risk rather than relieving stress.
A single linear coefficient averages the two halves of that inverted-U toward
zero, which is one reason the first feature set found nothing.

**Step 2 — build features that can express it.** `src/features/weather.py`
adds growth-stage monthly bins, maximum dry-spell length, heavy-rain-day and
heat-stress-day counts, growing degree days, diurnal range, rainfall
concentration, squared (centred) rainfall for the inverted-U, and explicit
rainfall × irrigation-share interactions. 30 features against the original 14.

**Step 3 — backtest them.** They still do not help (26 origins, mean MAE):

| Feature set | Linear Regression | XGBoost | Random Forest |
|---|---:|---:|---:|
| agriculture only | **318.1** | 344.4 | 342.4 |
| + basic weather | 325.4 | 342.8 | 343.9 |
| + enriched weather | 329.1 | 347.1 | 345.7 |

*Re-run on 2026-11-28* with the current pipeline (CHIRPS rainfall, D-16; the
D-21 exclusions), paired by origin against agriculture only:

| Feature set | Linear Regression | XGBoost | Random Forest |
|---|---:|---:|---:|
| agriculture only | **320.1** | 353.8 | 337.2 |
| + basic weather | 322.6 (+2.5, ns) | 350.3 (−3.6, ns) | 336.2 (−1.1, ns) |
| + enriched weather | 320.5 (+0.3, ns) | 343.3 (−10.5, ns) | 337.6 (+0.3, ns) |

The conclusion is unchanged: no weather variant improves any model
significantly. The largest movement, enriched weather for XGBoost, has a 95%
interval of [−29.1, +7.9].

**Step 4 — the reconciliation.** Regressing the residuals on all weather
features gives an in-sample R² of **0.065** but a 5-fold cross-validated R² of
**−0.081**. The relationship is real in-sample and does not generalise.

**The correct conclusion, precisely stated.** The finding is *not* "weather
does not affect paddy yield". It is:

> Seasonal weather aggregates derived from NASA POWER add no out-of-sample
> predictive information beyond what the previous season's yield already
> encodes for this district.

Three reasons, all documented elsewhere in this log: POWER's ~55 km grid
compresses the rainfall gradient and reverses its bias by zone (D-02), so the
features carry substantial measurement error; most production is irrigated and
therefore buffered from rainfall (EDA: r = +0.07 in the dry zone); and a
district's lagged yield already encodes its typical climate, so weather must
explain *deviations* — a much smaller target — to add anything.

**The fix, if it is wanted: better weather data, not more weather features.**
See D-13.

---

## D-13 — Alternative weather sources, and why they might change the answer
**Date:** 2026-09-14

**Sri Lanka Department of Meteorology / NRMC station data.** Not freely
available. The Department of Agriculture publishes a *Meteorological Data
Request* form (`doa.gov.lk/meteorological-data-request/`) rather than an open
dataset, and the national meteorological record is widely described in the
literature as largely paper-based, difficult to access, and charged for.
Station data would be the gold standard — real gauges instead of a reanalysis
grid — but it cannot be assumed obtainable inside a 12-week capstone. Worth
submitting the request early; not worth planning around.

**CHIRPS is the realistic upgrade.** Climate Hazards Group InfraRed
Precipitation with Stations blends satellite estimates *with gauge data* at
**0.05° (~5.5 km)** — roughly 100× the areal resolution of MERRA-2's 0.5° ×
0.625°, and built specifically for agricultural and drought monitoring. It is
free, covers 1981-present daily, and was verified reachable through the
ClimateSERV API during this investigation.

This directly targets the diagnosed fault. The measured problem is that POWER
misrepresents rainfall (over-estimating the dry zone by 41%, under-estimating
the wet zone by 31%, retaining only ~25% of the true spatial range). CHIRPS is
gauge-corrected and fine-grained enough to resolve districts individually
rather than merging six groups of them into shared cells.

**Expected effect.** It should improve the *rainfall* features materially.
It will not change the other two constraints — irrigation buffering, and lagged
yield already encoding climate — so the realistic outcome is weather moving
from "no measurable benefit" to "a small measurable benefit", not to a dominant
predictor. ERA5-Land (0.1°) would similarly improve temperature and humidity.

---

## D-14 — Restricting to recent or post-war data makes results significantly worse
**Date:** 2026-09-14

**The proposal.** Drop the 1980s and 1990s, and the civil-war period, and train
only on recent data — more relevant to today's varieties, irrigation and
practice, and free of conflict-era distortion.

**Tested, over 26 rolling origins.** Paired by origin against training on all
available history:

| Training policy | Linear Regression | XGBoost | Win rate (LR) |
|---|---:|---:|---:|
| all history | — | — | — |
| last 20 years | +15.9 | +18.3 | 14% |
| last 15 years | **+27.9** significant | **+21.9** significant | 14% |
| last 10 years | **+61.1** significant | **+32.2** significant | 14% |
| post-war only (2009+) | **+149.7** significant | **+51.1** significant | **0%** |

Every restriction makes prediction worse, and the more history removed the
worse it gets. Post-2009-only degrades Linear Regression by **149.7 kg/ha —
a 47% increase in error** — and wins in **zero** of the origins tested.

*Re-run on 2026-11-28* with the current pipeline. Because post-war training
can only be tested from 2013, every comparison below is paired on the 7 origins
all five policies share:

| Training policy | Linear Regression | XGBoost | Win rate (LR) |
|---|---:|---:|---:|
| last 20 years | +8.3 | +1.3 | 57% |
| last 15 years | **+34.4** significant | +13.5 | 29% |
| last 10 years | **+104.1** significant | **+40.7** significant | 0% |
| post-war only (2009+) | **+340.8** significant | **+53.5** significant | **0%** |

The conclusion is unchanged: removing history makes prediction worse, and the
more is removed the worse it gets. Only the 20-year restriction is
indistinguishable from training on everything.

**Why.** The binding constraint is sample size, not data relevance. Post-2009
leaves ~388 training rows against ~1,184 with full history, and only 7 origins
can be tested at all. District-level yield relationships are stable enough that
1980s observations still inform 2020 predictions; the model is data-starved
long before it is misled by age.

**Decision.** Train on all available history. The conflict period is handled by
the flags and missingness treatment already in place (D-07), not by deletion —
consistent with the finding in `src/features/outliers.py` that removing difficult data
degrades performance rather than improving it.

---

## D-15 — The prediction bias is mostly irreducible, not a fixable defect
**Date:** 2026-09-14 · **Corrects an earlier claim that it was straightforwardly fixable.**

**The observation.** The model under-predicts by **+79.5 kg/ha** on average
(t = 6.66, p < 0.001), and the bias is spatially structured: irrigated dry-zone
districts are under-predicted by 176-245 kg/ha while wet and hill districts are
over-predicted.

**First diagnosis — district trends differ.** The correlation between a
district's long-run yield trend and its prediction bias is **0.870**. District
trends vary roughly sevenfold, from Kegalle at ~6 kg/ha/yr to Vavuniya at ~42,
while the pooled model carries a single global `year` coefficient. So a
district-specific trend feature (`prev_trend`, the slope through the previous
five same-season yields) was added.

**It did not fix the bias.** Bias moved from +79.5 to +78.0; the trend-bias
correlation from 0.870 to 0.865. The feature *is* used, but the model assigns
it a **negative** coefficient - it learns mean reversion (a strong recent trend
predicts a smaller subsequent gain), which is a real pattern but not the one
the feature was added to capture. It was kept because it improves Random Forest
materially (343.7 -> 337.1 kg/ha) at negligible cost to the linear model
(318.6 -> 319.3).

**Second diagnosis — the real cause.** The year-on-year change in yield is
itself non-stationary:

| Period | Mean year-on-year change |
|---|---:|
| 1982-1994 | +22.0 kg/ha |
| 1995-2004 | +49.8 |
| 2005-2011 | +25.9 |
| 2012-2016 | +10.5 |
| **2017-2020** | **+115.4** |

Trained on history averaging ~+29 kg/ha, the model predicted **-30.3** for
2017-2020 while the actual was **+115.4**. The test period was an exceptional
growth phase, and the model had no way to know.

**Can the growth phase be anticipated?** No. The autocorrelation of national
year-on-year change with its own previous value is **-0.312** - *negative*.
Knowing last season's national growth actively misleads about this season's.
Adding it as a feature changed nothing (MAE 319.3 -> 320.5, bias +78.0 ->
+79.3).

**How much is removable?** Re-expressing level features as deviations from each
district's own trajectory, rather than absolute levels, cuts the bias but costs
accuracy:

| Parameterisation | MAE | R² | Bias |
|---|---:|---:|---:|
| absolute levels (current) | **319.3** | **0.711** | +78.0 |
| relative levels only | 324.2 | 0.690 | +52.8 |
| relative + year | 328.3 | 0.686 | **+45.2** |

So roughly 40% of the bias comes from mean reversion being fitted on absolute
levels and then extrapolated into a higher-yield regime; removing it costs
~9 kg/ha of MAE. The remaining ~45 kg/ha (about 1.2% of mean yield) is
irreducible from yield history alone.

**Decision.** Keep the more accurate absolute-level parameterisation and report
the bias as a quantified limitation, with the decomposition above. The accurate
statement is that the model is **conservative during growth phases**, and the
size of that conservatism is measured rather than hidden.

**Why this matters for the weather question.** The irreducible component is
year-level: whole seasons that turn out better or worse nationally than history
implies. That is precisely what exogenous drivers - weather, policy, input
availability - determine, and precisely what a yield-history model cannot see.
It is the strongest argument for improving the weather inputs (D-13) rather
than for further tuning of the yield features.

---

## D-16 — CHIRPS adopted; it removes the harm weather was doing, but weather still adds no significant value
**Date:** 2026-09-14 · **Partially revises D-11 and D-12.**

**Validation across all 25 districts**, against the Department of Agriculture's
own rainfall figures:

| | Official | NASA POWER | CHIRPS |
|---|---:|---:|---:|
| Regression slope on official | 1.000 | **0.246** | **0.916** |
| Correlation | 1.000 | 0.799 | **0.978** |
| Wet:dry range ratio | 3.81 | 1.83 | **3.34** |
| Bias, wet zone | — | 0.69× | 1.19× |
| Bias, intermediate | — | 0.94× | 1.37× |
| Bias, dry zone | — | 1.41× | 1.59× |

The decisive difference is not the size of the bias but its *shape*. POWER's
bias **reverses sign between zones**, so no district effect can absorb it and
cross-district rainfall comparisons are corrupted. CHIRPS's is a roughly
constant multiplier, which a district effect absorbs cleanly. CHIRPS is
therefore adopted as the rainfall source; temperature and humidity stay with
POWER, where a coarse grid matters far less because those fields are smooth.

**Effect on the models** (26 rolling origins, paired by origin):

| Comparison | ΔMAE | 95% CI | Significant |
|---|---:|---|:--:|
| LR: CHIRPS weather vs POWER weather | −11.2 | [−26.2, +2.1] | no |
| XGBoost: CHIRPS weather vs POWER weather | −10.9 | [−22.3, +1.8] | no (73% win rate) |
| LR: + CHIRPS weather vs agriculture only | +1.3 | [−8.2, +11.2] | no |
| XGBoost: + CHIRPS weather vs agriculture only | −7.5 | [−27.3, +10.8] | no |

**What changes from D-11.** That entry reported weather *significantly
worsening* the linear model (+7.3 kg/ha, CI [+1.9, +13.0]). With CHIRPS the
effect falls to +1.3 and is no longer significant. **The measured harm was an
artefact of POWER's data quality, not a property of weather**, and that claim is
withdrawn.

**What does not change.** Weather still adds no *statistically significant*
predictive value beyond lagged yield, in either direction, for either model.
Linear Regression on agriculture alone remains the best configuration overall
and beats XGBoost-with-CHIRPS-weather significantly (+20.6 kg/ha, CI [+2.1,
+38.5]).

**The final RQ2 answer, and it is now a strong one.** Adding seasonal weather
does not significantly improve district-level paddy yield prediction in Sri
Lanka once the previous season's yield is accounted for. This survives the best
freely available gauge-blended rainfall product at ~5.5 km resolution, 22
agronomically-informed features including growth-stage timing, dry spells,
heavy-rain and heat-stress counts, non-linear response and irrigation
interactions, and 26 independent out-of-sample tests. The remaining
explanations are structural rather than fixable with better data: most
production is irrigated and therefore buffered, and a district's lagged yield
already encodes its climate, leaving weather only the residual year-to-year
deviation to explain - which is real (national rain and yield anomalies
correlate at r = +0.31) but too weak and too unstable to improve forecasts.

---

## D-17 — Weather does affect yield; the part that matters most is unknowable at forecast time
**Date:** 2026-09-14 · **Resolves the standing objection that weather must matter.**

**The objection.** Weather demonstrably affects paddy growth, so a null result
suggested the weather data was integrated wrongly rather than that weather is
irrelevant. Prior audits checked the *join* and found it correct, but never
questioned the *choice of window*.

**A window sweep was the right test.** Rainfall was totalled over seven windows
defined relative to each season's start, from 15 months before to 6 months
after, and correlated with detrended yield within district and season:

| Window (months from season start) | All | Maha | Yala | Dry | Intermediate | Wet |
|---|---:|---:|---:|---:|---:|---:|
| [-15,-12] | -0.013 | -0.040 | 0.007 | -0.047 | -0.007 | 0.032 |
| [-12,-9] | -0.038 | -0.031 | -0.052 | -0.033 | -0.048 | -0.047 |
| [-9,-6] | 0.046 | 0.035 | 0.066 | 0.052 | 0.087 | 0.023 |
| [-6,-3] | 0.014 | -0.042 | 0.052 | 0.062 | 0.016 | -0.066 |
| [-3,0] | -0.010 | -0.039 | 0.012 | -0.014 | -0.043 | 0.012 |
| [0,+3] | -0.023 | -0.041 | 0.011 | -0.005 | -0.080 | -0.033 |
| **[+3,+6]** | **-0.090** | **-0.161** | 0.033 | **-0.124** | -0.108 | -0.044 |

**Two findings.**

*The reservoir hypothesis is not supported.* Irrigated dry-zone Yala might have
depended on the preceding north-east monsoon filling the tanks, which would
have meant the whole window choice was wrong. It does not: Yala [-9,-6] reaches
only +0.066.

*The real signal is late-season rain, and it is harmful.* The strongest
weather-yield relationship anywhere in this project is **[+3,+6] for Maha at
r = -0.161** - January to March, the ripening and harvest quarter. Rain then
causes lodging and grain damage rather than helping the crop.

**A genuine gap this exposed, now fixed.** Monthly bins previously covered only
the first three months of each window, so the quarter carrying the signal had
no feature of its own - it was folded into the season total, where an
early-positive and a late-negative effect partly cancel. `weather_features.py`
now bins all six months and adds explicit `rain_early`, `rain_late`,
`rain_late_share` and `heavy_rain_late` features.

**Effect of the fix.** Directionally right, still not significant. Scenario B
XGBoost improves from 330.3 to 327.9 kg/ha with the late-season block
(-2.4, CI [-6.5, +1.2]), and weather's best showing against agriculture-only is
now -8.4 kg/ha (CI [-20.9, +3.3]) - the largest weather effect measured in this
project, and still straddling zero.

**The resolution.** Weather is not irrelevant to paddy yield, and this project
should not claim it is. What the evidence supports is narrower and more
specific:

> The weather that most affects Sri Lankan paddy yield is rain during the
> ripening and harvest quarter. For a mid-season forecast issued on 31 December,
> that quarter is still in the future. The weather that matters is precisely the
> weather that is not yet knowable when the forecast is needed.

That is why weather cannot improve Scenario A, and it is a far better answer
than "weather does not matter". It also explains D-10: rainfall correlated
slightly *better* at the cut-off than over the full season, because the
full-season total dilutes helpful early rain with harmful late rain.

---

## D-18 — A leaking feature was found and fixed; the headline metric was optimistic
**Date:** 2026-09-14 · **Self-reported defect.**

**The bug.** `other_season_prev` was meant to supply the immediately preceding
season's yield - the most recent observation available, which the same-season
lag (a full year old) cannot provide. It was built by indexing on the shared
*year* label, which gets the calendar wrong in both directions:

    actual order:  Yala Y (Apr-Sep Y)  ->  Maha Y (Oct Y - Mar Y+1)  ->  Yala Y+1

* **Yala Y received Maha Y**, a season that *begins in October*, after the Yala
  it was supposed to precede. That is future information - genuine leakage.
* **Maha Y received Yala Y-1** instead of Yala Y, one year staler than intended.

**Why it mattered.** The feature is in the `base + expanded lags` set, which
three of the four ensemble members use. Every headline figure reported before
this fix was therefore optimistic.

**The fix.** Seasons are encoded as a single strictly increasing sequence key
(`year * 2 + 1` for Maha, `year * 2` for Yala) and shifted by one, so the
predecessor relationship is explicit rather than inferred from a shared label.
An adjacency check rejects the value when the preceding season is missing from
the record, so a gap cannot silently supply a much older yield.

**What it cost.** Less than expected, which is itself informative:

| | Before fix (leaky) | After fix | Change |
|---|---:|---:|---:|
| MAE | 305.60 | 306.08 | +0.48 |
| RMSE | 421.17 | 421.22 | +0.05 |
| R² | 0.721 | 0.721 | — |
| Skill vs baseline | 7.4% | 7.3% | −0.1pp |

The ensemble still beats the baseline significantly (−23.8 kg/ha, CI [−36.0,
−11.9], 81% of origins). The leak was real but weak, because `prev_yield` and
`yield_ma3` already carry most of the recent-history signal, leaving the
adjacent season little independent information to leak.

**Guarded.** `tests/test_no_leakage.py` now pins the predecessor relationship
against a hand-built calendar and asserts that a gap yields NaN. This is
precisely the class of defect the leakage suite exists for, and it should have been caught when
the feature was written rather than on a later review.

---

## D-19 — Three remaining loopholes tested; all three are null, and one is useful
**Date:** 2026-09-14

After the leaking feature was fixed (D-18), three untested assumptions remained
as the strongest candidates for further gain. All were tested by rolling-origin
backtest, paired by origin. None improves the model, but the *reasons* are
worth reporting.

**1. Current-season sown extent is excluded from Scenario A — keep excluding it.**

The exclusion had been treated as necessary to avoid leakage, but the calendar
says otherwise: Maha sowing runs September to November against a 31 December
cut-off, Yala sowing April to May against 31 July. DCS records extent by
*complete enumeration* at sowing, not by survey, so the figure plausibly exists
before the forecast is issued. The exclusion may have been costing a legitimate
predictor.

| Model | Effect of adding sown extent | 95% CI |
|---|---:|---|
| ElasticNet | +0.0 kg/ha | [−0.2, +0.2] |
| XGBoost-MAE | −0.8 kg/ha | [−2.7, +1.1] |

It buys nothing, because `prev_harvested_area` already carries the area signal
and extents are strongly autocorrelated year to year. **Keep the conservative
exclusion** — it costs no accuracy and avoids resting the leakage argument on an
assumption about when DCS internal data becomes available.

**2. The forecast cut-off can be moved and nothing changes.**

The 3-month cut-off was an assumption from the agricultural calendar, never
validated. Sweeping it from 2 months to the full 6-month season:

| Cut-off | ElasticNet MAE | XGBoost MAE |
|---|---:|---:|
| 2 months (earlier) | 308.57 | 312.69 |
| **3 months (current)** | **310.01** | **312.98** |
| 4 months | 310.91 | 314.08 |
| 5 months | 311.24 | 312.60 |
| 6 months (full season) | 310.78 | 310.85 |

Every difference is within ±2 kg/ha and non-significant. **Waiting longer to
forecast buys nothing** - which is a useful operational result, not
merely a null. A forecast issued two months into the season is as accurate as one
issued after harvest, so the system can be deployed at the earliest point the
lagged agricultural data allows. It also corroborates D-17: the late-season rain
that carries the real weather signal is too weak, once yield history is
conditioned on, to pay for the lead time it costs.

**3. District-aware imputation of `major_irrigation_share` changes nothing.**

13.2% of rows lack the value and it was imputed with a global median, which
discards district identity for a feature whose value largely *is* district
identity. Replacing it with a within-district forward fill (leak-free - only
past values) plus a missingness indicator reduces the gap to 5.2%.

| Model | Effect | 95% CI |
|---|---:|---|
| ElasticNet | −0.0 kg/ha | [−3.9, +3.8] |
| XGBoost-MAE | −1.1 kg/ha | [−3.4, +1.2] |

The explanation is clean: **92.2% of the variance in irrigation share is
between districts**, and `district` is already a one-hot feature. The model
already holds that information, so a better imputation of a largely
district-constant variable is redundant.

**What this adds up to.** These were the three strongest remaining candidates.
All are null, and each null has a mechanism rather than a shrug. Combined with
the oracle bound in `src/evaluation/ceiling.py`, the case that district-level error is at
an information limit rather than a modelling limit is now about as strong as
this dataset can make it.

---

## D-20 — The system now forecasts a season whose outcome is unpublished
**Date:** 2026-09-14 · **Closes a gap between what the project claimed and what it did.**

**The gap.** Every number in this project came from backtesting - predicting
seasons whose outcome is already known. That is the correct way to *measure* a
forecasting system, and all the accuracy figures depend on it. But the
application only offered past seasons, which made it a validation harness rather
than a forecasting tool. A system that can only re-predict the past does not
deliver the thing the project is for.

**When a forecast is genuinely possible.** Three conditions must hold together:

1. the season's mid-season cut-off has passed, so the weather exists;
2. the previous same-season statistics are published, so the lags exist;
3. the season's own outcome is **not** published, so it is a prediction.

DCS publishes district yield some months after a season ends, so between a
season's cut-off and its publication there is a window - typically several
months - in which this system produces an estimate that does not otherwise
exist. That window is the system's entire purpose, and it recurs twice a year.

**What was needed.** Three changes, all small:

* `config.yaml` period extended to 2026.
* `src/data/chirps.py` made incremental - it now fetches only the missing tail and
  appends, rather than re-downloading four decades to gain one year. CHIRPS now
  runs to 2026-08-31, covering the Yala 2026 cut-off of 31 July.
* `src/forecast.py` appends a stub row per pending district-season with an empty
  target, then runs the ordinary lag machinery over the combined frame. Because
  every lag is a backward shift, the stub picks up exactly the predictors a
  forecaster would have.

**First live forecast — Yala 2026**, issued at the 31 July 2026 cut-off, for a
season DCS has not yet published:

| | |
|---|---|
| National forecast | **4,654 kg/ha** across 24 districts |
| Implied production | ~2,517 thousand tonnes at the last known extent |
| Range | Colombo 2,757 to Hambantota 5,708 kg/ha |
| Largest expected rise | Kalutara +15.1% |
| Largest expected fall | Ratnapura −8.2%, Batticaloa −8.0% |

Jaffna is absent: it has no published Yala 2025 yield to anchor on, which is the
same sparse-record problem documented throughout for conflict-affected
districts.

**What this changes in how the project is described.** The accurate framing is now
two-part, and both parts matter:

> Backtesting over 26 origins measures how accurate the system is. The live
> forecast is what the system is *for*. The figures in the live view cannot be
> checked yet - and that is precisely what distinguishes a forecast from
> hindsight.

The application now leads with the live forecast and labels the historical view
**Historical check**, so a reader is never left to infer that re-predicting a
known season is the product.

---

## D-21 — Outlier removal: genuine extremes stay, unmeasured records go

The question addressed here is whether outliers without real meaning should be
removed, given that the goal is the best achievable accuracy rather than a
defence of method. Answering it properly meant separating two things that both look like
"outliers" in a boxplot but are opposites.

**Genuine extremes are real agronomy and must stay.** Hambantota's yields sit
far above the national distribution because it is a well-irrigated dry-zone
district with high-yielding conditions, not because of a recording error. The
post-war recovery years in the Northern districts are similarly extreme and
similarly real. An earlier experiment removed statistical outliers by z-score
and the result was *worse* accuracy: the model had been given a narrower,
less representative picture of how paddy actually behaves.

**Records the source did not measure are a different matter.** Three classes
qualify, implemented in `src/data/preprocessing.flag_invalid_rows`:

| Class | Rows | Why it is not an observation |
|---|---|---|
| `invalid_extent` | 2 | Harvested extent exceeds sown extent, which is impossible. Puttalam Maha 1983 records 19,763 ha harvested against 10,559 sown. |
| `carried_forward` | 15 | Yield identical to the previous season to the kilogram. 87% fall in conflict-affected districts between 1981 and 2009, where crop-cutting surveys could not be run and the previous estimate appears to have been repeated. |
| `negligible_extent` | 9 | Fewer than 100 harvested hectares. A district average computed from 11 ha is not the same quantity as one computed from 60,000 ha. |

Twenty-six rows in total, about 1% of the panel. They are flagged in
the panel rather than deleted, so they remain visible in coverage reporting,
and excluded in `build_modelling_frame`.

**The 2021 fertiliser ban is a candidate example, and it was already handled.**
The April 2021 agrochemical import ban cut yields sharply and is genuinely
anomalous. But it is not in the headline result: the rolling-origin backtest
runs origins 1995-2020, and a check confirmed `rows from 2021+ in the headline
backtest: 0`. The ban years are reported separately as a stress test (D-09).
Nothing needed removing because nothing was there.

**Effect on accuracy, measured as a training-only removal first:**

```
treatment                             dropped      MAE     RMSE      R2    acc%
none                                        0   306.08   421.22   0.721   91.51
drop impossible (harvested>sown)            2   305.73   421.48   0.721   91.51
drop carried-forward duplicates            15   305.06   419.47   0.724   91.52
drop negligible extent (<100 ha)            6   305.88   421.12   0.722   91.51
drop all three                             23   305.04   419.16   0.724   91.52
```

Every difference is inside the noise band. The exclusion was nevertheless
adopted, and applied to *evaluation* as well as training, on a stronger argument than accuracy:
scoring a forecast against a carried-forward figure is scoring it against a
number that was never measured. The full-exclusion headline is MAE **306.31** — very
slightly worse than the 306.08 before cleaning, and that direction is the
point. Carried-forward rows are trivially easy, because persistence predicts
them exactly; removing them makes the remaining test harder and more representative.
The baseline moves with the model, so skill is unchanged at **7.3%**.

**Conclusion:** there was no accuracy hiding in the outliers. The
data is clean because DCS is a competent statistical office, and the error that
remains is the genuine year-to-year unpredictability of paddy (D-15), not
contamination.

---

## D-22 — The horizon extends to three years, with measured rather than assumed degradation

The system previously forecast one to two seasons ahead and stopped. A
practical forecast is expected to look further than the next six months.

**What limits the horizon.** Each forecast needs an anchor — the previous
same-season yield. Beyond the last published season there is none, so the chain
must anchor on its own previous forecast. That is standard recursive
forecasting, and it compounds error. The question is how fast.

**Measured by chaining across origins 1998-2018:**

| Seasons ahead | Years | n | MAE | RMSE | R² | Accuracy | vs 1-step |
|---|---|---|---|---|---|---|---|
| 1 | 0.5 | 1,009 | 305.6 | 422.5 | 0.690 | 91.59% | — |
| 2 | 1.0 | 1,014 | 314.3 | 435.5 | 0.679 | 91.45% | +3% |
| 3 | 1.5 | 1,014 | 341.9 | 461.6 | 0.645 | 90.77% | +12% |
| 4 | 2.0 | 1,019 | 351.0 | 471.5 | 0.639 | 90.62% | +15% |
| 5 | 2.5 | 1,020 | 367.9 | 486.7 | 0.621 | 90.23% | +20% |
| 6 | 3.0 | 1,021 | 373.0 | 492.1 | 0.620 | 90.13% | +22% |

Degradation is gradual, not catastrophic: three years out costs 1.5 percentage
points of accuracy. The reason is that yield is dominated by a district's own
slow-moving level and trend, both of which survive chaining; what is lost is the
year-specific shock, which was never predictable in the first place.

**Cut at six seasons (three years).** Beyond that the chain is untested, and
quoting an unmeasured number would be the exact failure this project criticises
in the benchmark literature. `MAX_HORIZON = 6` in `src/forecast.py`, with the
table above stored as `HORIZON_ERROR` so every forecast the app shows carries
its own measured accuracy rather than inheriting the headline figure.

**The extended forecast, 147 district-season predictions:**

```
  Yala 2026  4,654 kg/ha  24 districts   expected MAE ~306   acc ~91.6%
  Maha 2026  4,362 kg/ha  25 districts   expected MAE ~314   acc ~91.5%
  Yala 2027  4,638 kg/ha  24 districts   expected MAE ~342   acc ~90.8%
  Maha 2027  4,486 kg/ha  25 districts   expected MAE ~351   acc ~90.6%
  Yala 2028  4,767 kg/ha  24 districts   expected MAE ~368   acc ~90.2%
  Maha 2028  4,601 kg/ha  25 districts   expected MAE ~373   acc ~90.1%
```

**Literature comparison.** Three findings, one of which changed nothing but is
recorded for completeness:

*A Bangladesh national-production study* (1970-2022, 52 years) reports R² =
0.964 using only three weather predictors and no lagged yield. The number is
not comparable: it predicts a national production total, which is dominated by
cultivated area and a strong upward trend, on a randomly split, MinMax-scaled
target. Predicting one smooth national series is a fundamentally easier problem
than 25 district series, and the same protocol issues identified in D-12 apply.

*Sri Lankan work in this area* favours ANN with Levenberg-Marquardt training.
Tested directly: the best multilayer perceptron found was `MLP (16,8)` with adam
at MAE **324.83**, against the ensemble's **306**. Neural networks need more
data than 1,236 district-seasons provide, and gradient-boosted trees remain the
better fit at this scale. Tried and rejected on evidence, not assumed.

*The one genuinely comparable external benchmark* — district-level rice yield
prediction — reports RMSE **578 kg/ha**. This system achieves **421**.

The methodological point stands: there is no rule requiring the ensemble, and
alternatives were tried on equal terms. The ensemble won.

---

## D-23 — Twelve further model families tried; none beats the ensemble, and one comparison was wrong

The aim was to fit further suitable models and re-check the measurements.
`src/models/search.py` already covered sixteen estimators, so this looked beyond that
set rather than re-tuning inside it. Everything below runs on the identical
rolling-origin protocol, origins 1995-2020, paired by origin, in
`src/experiments/alt_models.py`.

### What was added, and why each one

| Family | Why it was worth trying |
|---|---|
| Median (quantile) regression | Pinball loss at tau = 0.5 **is** MAE. The only linear model that optimises the reported metric directly instead of optimising squared error and being judged on MAE. |
| `GradientBoostingRegressor(loss="absolute_error")` | A third boosting implementation alongside XGBoost and LightGBM, differing in split-finding and regularisation. |
| Theil-Sen, RANSAC | High-breakdown robust estimators. Huber *downweights* outliers; these *exclude* them, a stronger response to the fat-tailed change target. |
| PLS regression | Standard in agronomy and remote sensing where predictors are many and collinear - exactly this design. |
| ARD regression | Sparse Bayesian linear model; prunes predictors through the prior rather than a penalty path. |
| Kernel ridge (RBF), Gaussian process | Small-data nonparametric methods. The GP carries an explicit white-noise term, which matters when 85% of error variance is idiosyncratic. |
| AdaBoost, MLP | Completeness, and because the literature search found Sri Lankan work favouring neural networks. |
| **Mixed-effects model** | Random intercept per district: the textbook panel-data specification, and what an agricultural economist fits first. ML yield papers almost never try it, so without it the comparison is against an *unspecified* alternative rather than a properly specified one. |
| **ARIMA and Holt, per district-season series** | A genuinely different paradigm - no pooling, no predictors, each of the 50 series sees only its own past. Much of the crop-forecasting literature works this way. |
| **Fitted ensemble weights (NNLS)** | The deployed model averages equally. Are fitted weights better? |

### Head-to-head result

All 60 estimator-by-feature-set-by-target configurations ran; none failed.

| Model | MAE | RMSE | R² | vs deployed | Significant |
|---|---|---|---|---|---|
| **Deployed equal-weight ensemble (4 members)** | **306.31** | 421.91 | 0.720 | — | — |
| gbm_absolute / expanded lags / ratio | 312.12 | 430.66 | 0.713 | +5.74 | no |
| ard / expanded lags / change | 313.90 | 424.99 | 0.716 | +7.94 | yes |
| quantile_median / base / change | 313.90 | 431.36 | 0.707 | +7.66 | yes |
| kernel_ridge_rbf / expanded lags / change | 314.47 | 430.86 | 0.708 | +8.27 | yes |
| gaussian_process / expanded lags / change | 314.74 | 428.02 | 0.711 | — | — |
| pls / expanded lags / change | 315.91 | 423.24 | 0.717 | — | — |
| ransac / base / change | 315.08 | 430.34 | 0.709 | — | — |
| theil_sen / expanded lags / change | 319.64 | 429.26 | 0.711 | — | — |
| mlp (16,8) / expanded + weather / change | 321.61 | 436.68 | 0.701 | — | — |
| adaboost_linear / expanded + weather / change | 329.43 | 447.02 | 0.690 | — | — |
| **arima, per district-season series** | 336.53 | 474.46 | 0.653 | +31.24 | yes |
| **holt, per district-season series** | 343.38 | 460.97 | 0.668 | +38.19 | yes |
| **mixed_effects_lm (level target)** | 360.62 | 469.89 | 0.650 | +55.51 | yes |
| **mixed_effects_lm (change target)** | 361.02 | 469.83 | 0.650 | +55.78 | yes |

Nothing beats the ensemble. Three results are worth more than that headline:

**Pooling earns its keep.** ARIMA and Holt lose by 31 and 38 kg/ha. Each series
has roughly 40 observations, which is not enough to estimate its own dynamics,
and the pooled model borrows strength across 25 districts. This is the fair
test of the project's central structural choice, and the choice survives it.

**The properly specified panel model is the worst thing tried.** The random
intercept has nothing to absorb: on the change target the between-district
variance is estimated at *zero* and the covariance is singular at 23 of 26
origins, so the model collapses to pooled OLS with fewer features. Differencing
against each district's own previous season has already removed the district
level that a random intercept exists to capture. The two are substitutes, and
the change target is the better of them.

**Optimising MAE directly does not help.** Median regression, the one model that
fits the reported metric, lands at 313.90 - mid-table. The metric was never the
binding constraint; the noise is (D-15).

### Fitted ensemble weights: no

| Weighting | MAE | RMSE |
|---|---|---|
| Equal (deployed) | 315.75 | 439.07 |
| Fitted, nested NNLS | 316.11 | 436.78 |

Difference +0.34 kg/ha, CI [-3.12, +4.05], not significant. Weights for origin
T were fitted only on the six origins before T, so nothing from T or later
touched them - the nesting matters, because fitting weights on the origins used
to score them is exactly the benchmark paper's error (D-12). The fitted weights
put 66-80% on `bayesian_ridge` and swing `huber` between 0.000 and 0.117 across
consecutive origins. That instability is the argument for equal weights: with
26 origins, fitted weights are mostly fitting noise.

### Does anything *add* to the ensemble, even without beating it alone?

This is the question the head-to-head cannot answer, because averaging pays for
**diversity**, not individual strength. Twenty-two combinations were tested.

**A comparison error was found and corrected here, and it reversed the answer.**
ARIMA needs eight prior seasons, so it covers 1,227 district-seasons against the
pooled members' 1,236. Scoring each combination on its own coverage made
`deployed + gbm_absolute + arima_series` look 0.43 kg/ha *better* than the
deployed ensemble. On identical rows it is 0.62 kg/ha *worse*. The nine dropped
rows moved MAE more than any model did; the comparison had been measuring which
rows were excluded, not which models were used. Every combination is now scored
on one common row set, asserted in code and covered by a test.

Corrected, the deployed four-member ensemble ranks 6th of 22, and the best
combination is 0.34 kg/ha ahead - 0.11%.

Whether even that 0.11% is real was tested by choosing on origins 1995-2012 and
scoring on 2013-2020, a window no selection had touched:

| Chosen on 1995-2012 | Its MAE 2013-2020 | vs deployed |
|---|---|---|
| deployed + quantile_median + arima_series | 349.37 | **+5.18** |
| deployed + gbm_absolute + arima_series | 347.45 | **+3.26** |
| deployed + arima_series | 349.11 | **+4.92** |
| deployed + gbm_absolute + quantile_median | 344.46 | **+0.27** |
| deployed + quantile_median | 345.60 | **+1.40** |

Every combination selected as best on the early window is worse on the late
one. Across all 22, exactly **11 beat the deployed ensemble on 2013-2020** -
a coin flip, binomial p = 1.00.

### Conclusion

Twelve further model families, four ensemble-construction strategies and 22
combinations produce no improvement that survives unbiased selection. Taken with
the oracle bound in `src/evaluation/ceiling.py` - a predictor handed the true yields of all
24 *other* districts in the same season achieves MAE 307.1, against this
system's 305-306 using no future information - the conclusion is not that the
right model has yet to be found. It is that the remaining error is the genuine
unpredictability of district paddy yield, and no estimator recovers what is not
in the data.

The deployed four-member ensemble stands unchanged.

---

## D-24 — The horizon extends to six years, and the reason it stops there changed

The horizon was capped at six seasons because that was as far as degradation
had been measured. Examining why it should not extend further exposed a weaker
justification than it appeared: the cap was a property of the *experiment*, not of the forecast. So
the experiment was rebuilt, extended, and committed as `src/evaluation/horizon.py` —
it had previously been run ad hoc, which meant the published horizon rested on
numbers that could not be reproduced.

### Two flaws in the original measurement

**The origin sets were unbalanced.** Letting every step draw on all available
origins means step 1 is measured on 23 origins and step 12 on 18, so part of
the degradation curve is merely a change in which years each step happened to
see. Only origins that can reach the *full* horizon are now used — 1998-2015,
18 origins, identical for every step — and an assertion enforces it. This is
the same comparability trap found in D-23.

**Season was confounded with horizon.** Steps alternate: step 1 is Yala, step 2
is Maha, step 3 Yala again. Maha is intrinsically harder, so the raw curve
zigzags — step 3 (307) appears *better* than step 2 (321), which reads as the
forecast improving as it goes further out. It does not. Read within season the
curves are clean and monotone:

| Seasons ahead | Years | Yala MAE | Yala acc. | | Seasons ahead | Years | Maha MAE | Maha acc. |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.5 | 277.0 | 92.37% | | 2 | 1.0 | 321.4 | 90.93% |
| 3 | 1.5 | 307.3 | 91.59% | | 4 | 2.0 | 343.4 | 90.34% |
| 5 | 2.5 | 327.2 | 91.05% | | 6 | 3.0 | 367.5 | 89.74% |
| 7 | 3.5 | 349.3 | 90.54% | | 8 | 4.0 | 396.0 | 89.25% |
| 9 | 4.5 | 373.3 | 90.13% | | 10 | 5.0 | 405.9 | 89.23% |
| 11 | 5.5 | 398.8 | 89.77% | | 12 | 6.0 | 431.9 | 88.86% |

Six years of chaining costs Yala 44% more error and Maha 34% more. Accuracy
falls from 92.4% to 88.9% — a decline of 3.5 percentage points over twelve
recursive steps, which is gentler than the word "compounding" suggests. The
reason is that a district's yield is dominated by its own slow-moving level and
trend, and both survive chaining; what is lost is the year-specific shock, which
was never predictable at any horizon (D-15).

### Where the horizon should stop, decided properly

"Error looks large" is not a stopping rule, and neither is a round number of
years. The test that matters is whether a step still beats the alternative a
planner actually has without this system: **repeat the last recorded
same-season yield**. That baseline is fixed at the origin and cannot improve,
while the chained forecast keeps tracking each district's trend.

| Step | Season | Model MAE | Naive MAE | Skill | 95% CI | Significant |
|---|---|---|---|---|---|---|
| 1 | Yala | 274.7 | 310.4 | 11.5% | [-65.0, -8.7] | yes |
| 2 | Maha | 318.5 | 372.3 | 14.5% | [-98.7, -16.4] | yes |
| 3 | Yala | 301.0 | 350.8 | 14.2% | [-68.8, -25.1] | yes |
| 4 | Maha | 338.5 | 391.8 | 13.6% | [-86.1, -20.2] | yes |
| 5 | Yala | 325.9 | 362.8 | 10.2% | [-64.8, -6.3] | yes |
| 6 | Maha | 362.8 | 430.4 | 15.7% | [-105.7, -29.3] | yes |
| 7 | Yala | 339.3 | 397.4 | 14.6% | [-89.8, -23.6] | yes |
| 8 | Maha | 387.4 | 469.7 | 17.5% | [-120.0, -44.7] | yes |
| 9 | Yala | 371.2 | 440.5 | 15.8% | [-96.3, -39.3] | yes |
| 10 | Maha | 399.1 | 492.8 | 19.0% | [-138.3, -52.0] | yes |
| 11 | Yala | 389.7 | 448.5 | 13.1% | [-95.0, -20.7] | yes |
| 12 | Maha | 431.8 | 518.6 | 16.7% | [-130.3, -44.5] | yes |

**Every one of the twelve steps beats the naive alternative, significantly.**
And skill *increases* with distance — 11.5% at one season, 16.7% at twelve —
because persistence decays faster than the model does. The further out the
question, the more a model earns over guessing that nothing changes.

So the horizon is not limited by the forecast ceasing to be useful. It is
limited only by how far the measurement reaches, which is now six years:
**Yala 2026 through Maha 2031**, twelve seasons, 294 district forecasts.

### The cap is now derived, not chosen

`HORIZON_ERROR` was a dict hand-copied from a console run, and `MAX_HORIZON` was
the literal `6`. Both are now read from `reports/tables/horizon_error.csv`,
which the study writes, and `MAX_HORIZON = max(HORIZON_ERROR)`. The forecast and
the accuracy it claims are the same artefact, so extending one cannot leave the
other behind — the failure mode that made the previous cap hard to justify.

Whether to offer *more* than six years is now a data question, not a modelling
one: the scoring window ends at 2020, because 2021-2025 is the agrochemical-ban
stress period and is excluded from every headline figure. Measuring a seventh
year would require either spending those years or waiting for 2026 to be
published.

**Correction.** The paragraph above was wrong, and D-25 replaces it. Reaching
a seventh year does not require new data: scoring must end at 2020, but a step
`k` only needs an origin whose `k`-th season ahead falls inside that window, so
the last usable origin is `2020 - (k-1)//2`. Two extra steps cost **one
origin**, not the window. The horizon was extended to eight years on that
basis, and the true limit — which does exist — is established below.

---

## D-25 — The horizon is eight years, and the limit is skill rather than data

There was no strong justification for stopping at 2031. The cap was where the measurement had
been pointed, and D-24's justification for not going further was arithmetically
wrong. So the study was extended to twenty seasons — ten years — and the real
boundary looked for.

### The cost of reaching further

| Steps | Years | Usable origins |
|---|---|---|
| 12 | 6 | 1995-2015 (21) |
| 16 | 8 | 1995-2013 (19) |
| 20 | 10 | 1995-2011 (17) |
| 30 | 15 | 1995-2006 (12) |

Every two steps costs one origin, because only origins that can reach the full
horizon are used (D-24). The estimate widens gradually; it never becomes
impossible. `FIRST_ORIGIN` was also 1998 for no reason, and moving it to 1995 —
matching the main backtest — returns three origins.

### Where it actually stops

Positive skill against repeating the previous season persists all the way to
ten years, but it thins out, and individual steps are noisy with ~19 origins:
in the twenty-step run steps 4 and 5 failed significance while 6 through 12
passed, which no mechanism explains. Pooling adjacent steps is the sounder
reading.

| Steps | Years | Model MAE | Naive MAE | Skill | 95% CI | Significant |
|---|---|---|---|---|---|---|
| 1-4 | 0.5-2.0 | 309.7 | 346.5 | 10.6% | [-56.8, -17.6] | yes |
| 5-8 | 2.5-4.0 | 356.4 | 407.4 | 12.5% | [-72.1, -30.0] | yes |
| 9-12 | 4.5-6.0 | 402.3 | 459.9 | 12.5% | [-87.6, -25.9] | yes |
| 13-16 | 6.5-8.0 | 453.6 | 510.4 | 11.1% | [-90.8, -17.7] | yes |
| 17-20 | 8.5-10.0 | 513.8 | 543.2 | 5.4% | [-74.2, **+20.5**] | **no** |

The boundary is between step 16 and step 17. Through eight years the forecast
beats assuming nothing changes, by a skill that barely decays — 10.6% at two
years, 11.1% at eight. Past that, skill halves to around 5% and the interval
covers zero: the forecast is probably still better than nothing, but it can no
longer be *shown* to be, and a figure that cannot be defended is not worth
publishing.

**So the horizon is 16 seasons — eight years, Yala 2026 through Maha 2033, 392
district forecasts.** The limit is not the data and not the code: it is the
point at which the system stops demonstrably knowing more than a planner who
assumes this year will look like last year.

### Measured accuracy at the cap

Nineteen origins, 1995-2013, every step on the same set.

| Ahead | Years | Season | MAE | Accuracy | | Ahead | Years | Season | MAE | Accuracy |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.5 | Yala | 275.2 | 92.19% | | 2 | 1.0 | Maha | 322.4 | 90.54% |
| 3 | 1.5 | Yala | 308.8 | 91.32% | | 4 | 2.0 | Maha | 346.0 | 90.09% |
| 5 | 2.5 | Yala | 332.1 | 90.79% | | 6 | 3.0 | Maha | 366.5 | 89.67% |
| 7 | 3.5 | Yala | 359.9 | 90.12% | | 8 | 4.0 | Maha | 390.3 | 89.08% |
| 9 | 4.5 | Yala | 380.9 | 89.63% | | 10 | 5.0 | Maha | 404.3 | 88.85% |
| 11 | 5.5 | Yala | 394.1 | 89.49% | | 12 | 6.0 | Maha | 446.9 | 88.10% |
| 13 | 6.5 | Yala | 424.6 | 88.97% | | 14 | 7.0 | Maha | 473.3 | 87.73% |
| 15 | 7.5 | Yala | 458.0 | 88.32% | | 16 | 8.0 | Maha | 479.9 | 87.82% |

Eight years of recursive chaining costs 4.4 percentage points of accuracy and
roughly 75% more error. R² falls from 0.74 to 0.39, which is the more informative
warning: at eight years the forecast is mostly this district's level and trend
carried forward, and very little about the specific season.

Two smaller corrections found while doing this. `years_ahead` was computed as
`(step-1)//2 + 0.5`, which is right for Yala steps and half a year short for
every Maha one; each step is half a year, so it is `step / 2`. And the test
asserting accuracy declines monotonically within a season was too strict:
accuracy is 100 minus MAPE, which weights each error by the yield it was made
on, so it need not track MAE exactly — the last Maha step is 6.6 kg/ha worse on
MAE yet 0.09 points better on accuracy. MAE is still asserted strictly; accuracy
now requires a clear overall decline and permits reversals under 0.25 points.

---

## D-26 — Weather's value is in the tails, and more weather makes the tails worse

Weather is agronomically crucial to paddy yield, so a finding that it adds
nothing warranted re-examination. The re-examination found an error, though
not where it had been expected.

### The statistic was right; the test was wrong

The measurement survives scrutiny, checked three ways:

```
Yala  r(rain, yield):  raw -0.461  ->  within-district +0.221  ->  within-district & detrended -0.006
Maha  r(rain, yield):  raw +0.003  ->  within-district +0.157  ->  within-district & detrended -0.038
```

The raw −0.46 is **geography, not weather**. In Yala the Dry zone receives
267 mm and yields 3,997 kg/ha at 77% major irrigation; the Wet zone receives
1,035 mm and yields 2,937 at 14%. `district`, `climate_zone` and
`major_irrigation_share` therefore already carry the climate signal, statically,
which is why adding this season's rainfall on top contributes little. Season
windows are correct (Maha cut-off 92 days = Oct–Dec, Yala 122 = Apr–Jul) and
weather is not collapsed across districts (within-season spread across districts
264 mm exceeds between-season spread 235 mm). **There is no integration bug.**

**But weather was judged on mean error across 1,236 district-seasons, and its
effect is a threshold.** Averaging over a mostly-ordinary sample dilutes a
threshold to nothing. Grouped by how far each district-season sits from its own
normal (`src/experiments/weather_value.py`, intervals resampling origins rather than rows):

| Feature | Knowable at cut-off | MAE extreme | MAE normal | Change | 95% CI | Significant |
|---|---|---|---|---|---|---|
| `xs_rain_late` | no | 454.3 | 281.8 | **+61.2%** | [+16.6, +356.5] | **yes** |
| `xs_heavy_rain_days` | no | 400.6 | 275.9 | +45.2% | [+0.3, +188.2] | **yes** |
| `xs_rain_total` | no | 423.4 | 276.8 | +53.0% | [−19.6, +123.7] | no |
| `x_rain_total` | **yes** | 335.8 | 286.2 | +17.3% | [−29.7, +107.3] | no |

A near-zero detrended correlation beside a +61% tail effect is the signature of
a threshold, which is how lodging and heat stress actually work.

**A correction to an earlier claim made in conversation.** The +17.3% for
pre-cut-off rain was quoted before its interval was computed and does **not**
survive one; no individual knowable feature does. Only a composite does: mean
|z| across the seven knowable features, most-unusual 15% against most-ordinary
50%, gives **+23.9%, CI [+24.9, +188.0]** on 21 origins, and it holds out of
selection (+17.0% on 1995–2012, +38.7% on the held-out 2013–2020). Three
composite definitions were tried and all three are reported in
`weather_composite_extremity.csv`; `mean` was preferred *a priori* because
averaging noisy proxies is the standard way to raise signal-to-noise, and `max`
is degenerate by construction — with seven axes almost every row is extreme on
one.

### Giving more ensemble members weather makes it worse, not better

Only one of four equally weighted members carries weather, so any weather
effect is divided by four before reaching the output. The obvious fix is to give
more members weather. It was tested, promoting members best-first by how much
each gained from weather in isolation (xgboost −1.05, bayesian_ridge +2.10,
huber +4.23 — so xgboost first):

| Carriers | MAE all rows | MAE unusual seasons |
|---|---|---|
| 0 of 4 | 306.87 | **333.64** |
| **1 of 4 (deployed)** | **306.31** | 335.61 |
| 2 of 4 | 306.40 | 338.91 |
| 3 of 4 | 306.08 | 344.70 |
| 4 of 4 | 306.86 | **349.47** |

On all rows nothing moves — every interval covers zero, the spread across
variants is under 0.8 kg/ha. **On unusual seasons the degradation is monotone
in the number of carriers**, +15.8 kg/ha from none to all. No single step is
significant, but a monotone ordering across five variants is not what noise
usually looks like, and the direction is the exact opposite of the mechanism's
prediction.

**The likely reason is representation, not information.** The weather block is
**38 columns** against roughly 1,000 training rows at a mid backtest origin.
Every member promoted adds another 38 parameters fitted on that much data. In
an unusual season the weather values sit far from the training distribution, so
the model extrapolates — and extrapolation error is worst precisely where the
inputs are most extreme. That is why adding weather hurts most in the seasons
where weather matters most.

The supported statement is therefore not "weather carries no information". It is
**"38 raw weather columns on 1,000 rows is the wrong way to use the information
weather carries"** — which is a different claim, and a testable one. The next
step it implies is fewer, better-shaped features: deviations from each
district-season's own normal, and explicit excess/deficit terms, rather than 38
absolute levels.

### Decisions

- **The deployed ensemble does not change.** One weather-carrying member costs
  nothing measurable on the headline and is the best of the five variants on
  unusual seasons apart from carrying none at all.
- **Weather is not removed either.** The 0-carrier variant is better on unusual
  seasons by 1.0 kg/ha, CI [−8.9, +5.7] — not significant, and removing a
  source on a non-significant difference would be the same error in reverse.
- **What changes is the project's account of weather**, which is now specific at
  three levels rather than left unexplained: local weather observable at the cut-off adds
  nothing significant to mean accuracy (D-16, D-17); weather matters substantially
  in the tails, where error rises by half, but the damaging part falls *after*
  the cut-off; and the obvious structural fix makes the tails worse, for a
  reason that points at feature representation rather than at weather itself.

Rejected: promoting more members to carry weather (measured above, monotonically
worse where it should help); dropping weather entirely (not significant, and the
composite risk signal depends on the block being present).

---

## D-27 — Forecasts carry a calibrated interval, and its real-time coverage is published even where it fails

The app showed a single number beside an accuracy percentage, with a delta
reading "±480 kg/ha". A reader takes that for a range. It is not one.

**Measured against the chained backtest, that band contains the recorded yield
59.5% of the time** — 55.9% to 62.3% across the sixteen steps, never close to
the ~80% a reader would assume. That single measurement is the whole
justification for changing the interface.

### Method

Split conformal prediction on the signed residual `forecast − actual`, from
`reports/tables/horizon_chains.csv` — 7,198 out-of-sample predictions over 19
origins and 16 steps, produced by the same chaining regimes the deployed system
uses. Implemented in `src/evaluation/uncertainty.py`.

**Signed rather than absolute**, because the residuals are strongly and
increasingly biased: mean `forecast − actual` runs −51.8 at one season ahead to
−275.4 at sixteen. Chaining damps the secular upward trend, so the system
under-forecasts, more so the further out. A symmetric ± band cannot represent
that; signed quantiles represent it for free, and the resulting asymmetry is the
most useful thing the interval conveys.

**Stratified by `seasons_ahead` only.** Error grows with the step, so one pooled
interval would be too wide near and too narrow far. Season is *not* a second
stratum: steps alternate season by construction, so per-step already is
per-season, and adding it would halve n for no information.

**Finite-sample order statistic** `ceil((n+1)(1−α/2))` rather than an
interpolated quantile. With ~450 rows per step the difference is small, but it
is what makes this conformal prediction rather than "the quantiles of some
residuals" — and at national level it is what forces a refusal instead of a
fabricated bound.

### Not leakage, in four checkable steps

1. Every chain refits on `year < origin`, so no outcome at or after an origin
   touches any fit.
2. A step-k residual at origin T compares a forecast built only from
   information before T against a truth at T+(k−1)//2; the truth enters through
   scoring alone.
3. Calibration origins are 1995–2013 with every outcome published by 2020,
   while the deployed forecast origin is 2026 — the calibration set lies
   strictly in the past of what it calibrates.
4. The chains never touch 2021–2025, so the ban period is excluded from
   calibration exactly as from the headline metric.

One gap is stated rather than fixed: the deployed model trains through 2020
while every calibration model trains through at most 2012, so the deployed model
has *more* data than any model whose errors calibrate it. That makes the
intervals mildly conservative. Refitting calibration models on later data to
"fix" it would be the actual leak.

### Three coverage tiers, at nominal 80%

| Step | Years | in_calibration | loo | **realtime** |
|---|---|---|---|---|
| 1 | 0.5 | 0.806 | 0.792 | **0.781** |
| 4 | 2.0 | 0.804 | 0.800 | **0.765** |
| 8 | 4.0 | 0.806 | 0.803 | **0.751** |
| 12 | 6.0 | 0.807 | 0.794 | **0.693** |
| 14 | 7.0 | 0.807 | 0.801 | **0.612** |

`in_calibration` lands at nominal, which is the sanity check that catches a
`lower = forecast − q_high` sign flip. `loo` holds at ~0.80 throughout, so the
**method** is sound. `realtime` — calibrated only on origins whose step-k
outcome was already observable — degrades steadily and collapses past four
years. That gap is the finding, and the `realtime` column is published for every
step including the failing ones.

### National intervals, calibrated separately

Never averaged from district bounds: district errors are correlated within a
season, so averaging 25 district intervals would give a band several times too
wide for a quantity whose errors largely cancel.

With 19 origins, a two-sided 90% interval needs the 19th of 19 order
statistics — the sample maximum, which estimates nothing. **That level is
reported as not estimable rather than filled in.** 80% is offered.

This also replaced a live defect: the app printed "±155 kg/ha" as the national
error beside *every* horizon. That is the one-season figure; the measured value
runs 157 at one step to 376 at sixteen, so the claim was wrong by 2.4× exactly
where a reader most needed it. Now read per step from
`national_horizon_error.csv`.

---

## D-28 — The published horizon is four years; the measured one stays eight

If accurate prediction is not possible beyond a couple of years, publishing
further is difficult to justify. The objection is valid, and D-27 provides the
number that settles it.

**Two limits, and they answer different questions.**

| | Limit | Set by |
|---|---|---|
| `MEASURED_HORIZON` | 16 steps (8 years) | Where skill against repeating the previous season stops being significant (D-25, unchanged) |
| `PUBLISH_HORIZON` | **8 steps (4 years)** | Where a real-time calibrated interval stops covering what it claims |

Skill persists for all sixteen steps — every four-step block is significant at
10.6–12.5%. But skill was the wrong binding constraint. The tighter one is
whether the system can state *how uncertain a particular forecast is*, and past
step 8 it cannot: the interval claims 80% and delivers 61–69%.

Publishing a number whose stated range is wrong that often is not made
acceptable by a caption. So the product stops at four years and the longer
measurement is reported as a finding.

**Both limits are derived, never typed.** `PUBLISH_HORIZON` is computed by
`uncertainty.publish_horizon()` as the last step whose real-time coverage is
within `COVERAGE_TOLERANCE = 0.10` of nominal, and
`test_the_published_horizon_is_derived_from_interval_coverage` recomputes it
from the artefact and asserts the constant matches.

### What the app now shows

`forecast_horizon.csv` falls from 392 rows to 196, ending at **Maha 2029**.
Each row carries a `band`, an 80% interval, and that interval's measured
real-time coverage.

| Band | Steps | Anchored on |
|---|---|---|
| **Forecast** | 1–2 | A published yield for the previous same season |
| **Outlook** | 3–8 | The system's own earlier forecast — error compounds, but the interval still holds up in real time |

There is deliberately no third band. A "trend projection" label on a number
whose interval covers the truth half the time would be presentation standing in
for accuracy; those seasons are simply not offered.

The accuracy metric no longer carries a `±` figure, since that is what a reader
was mistaking for a range. It states the typical error; the range is the
interval beside it, with its own measured coverage.

Rejected alternatives: publishing all sixteen steps with labels — a
51%-coverage band presented as 80% is not fixed by a caption; capping at two
years — coverage demonstrably holds to four, and discarding a defended result
is what D-12 criticises.

---

## D-29 — ENSO tested as a proxy for the weather D-17 declared unknowable (PRE-REGISTERED)

**This section was written before the data was fetched and before any result was
seen.** The hypothesis, the primary test, the decision threshold and the
interpretation of each possible outcome are all fixed below. A null recorded this
way is worth as much as a positive result; a null rationalised afterwards is
worth nothing, and this project has criticised exactly that pattern in the
benchmark literature (D-12).

### Why ask at all

D-26 established that weather's effect on this forecast lives in the tails, not
the mean, and that the tail effects which clear significance are all in the
**ripening quarter** — `xs_rain_late`, +61.2%, CI [+16.6, +356.5] — which falls
*after* the forecast cut-off. No individually knowable weather feature separates
from zero. D-17 had already reached the same conclusion from a different
direction: the strongest weather-yield relationship in the project is Maha rain
in months [+3,+6] at r = −0.161, and 31 December is before it.

That leaves exactly one way to improve the *forecast* rather than merely its
*warning*: find something observable at the cut-off that predicts the quarter
which is not. ENSO is the only serious candidate, because it is the one climate
signal over Sri Lanka with genuine multi-month persistence and predictability.

The literature is specific rather than vague. Zubair (2002), *International
Journal of Climatology*, using 1952–1997 data: during El Niño, Maha production
rose in 10 of 15 seasons and Yala production fell in 10 of 14; the correlation of
the Maha production anomaly with October–December NINO3.4 is significant at 5%,
and with October–December rainfall at 1%. Mechanistically, El Niño brings wetter
October–December and **drier January–March** to Sri Lanka — and drier
January–March is precisely the benign direction for the ripening quarter that
D-17 found to be harmful when wet.

The project's own 26 origins are consistent with this and were inspected before writing
this entry, so they are stated as motivation rather than as a result: grouping by
standard ONI phase, Maha bias swings 142 kg/ha between El Niño (under-forecasts
by 111) and La Niña (over-forecasts by 31). Absolute error is *not* elevated in
ENSO years — 1997 scored 261.5 and 2015 scored 225.2 against a 306 mean — and the
worst origin, 2010 at 516.9, was a strong La Niña whose damage came from the
January 2011 floods. The signal therefore looks like a **correctable directional
bias**, not a variance problem.

### The chain being tested

For ENSO to improve the forecast, three links must all hold:

1. ENSO state at the cut-off predicts ripening-quarter rainfall.
2. Ripening-quarter rainfall affects yield. *Already established*: D-17,
   r = −0.161 for Maha; D-26, +61% tail error.
3. A model given ENSO at the cut-off produces a better forecast than one without.

Link 2 is known. **Link 1 is the gate**, because it is cheap, requires no model
fitting, and if it fails then link 3 cannot hold for any reason this hypothesis
proposes. Testing link 3 first would risk finding a significant result through
some unrelated path and mistaking it for the mechanism.

### The gate — primary test, fixed in advance

**Quantity:** Pearson correlation between `x_enso_cut3` (mean NINO3.4 anomaly
over the three months ending at the cut-off — October–December for Maha, which is
exactly Zubair's window) and `xs_rain_late` (rainfall in the second half of the
season, which for Maha is the January–March ripening quarter).

**Computed:** within district and season, detrended, on the modelling frame.
Within-district because an absolute comparison re-discovers geography, as the
Yala rainfall correlation demonstrated by moving −0.461 → +0.221 → −0.006 under
those two controls. Bootstrap CI resampling **origins**, not rows, because
district-seasons within a year share a year effect.

**Primary season: Maha.** Zubair's significant finding is Maha, the
ripening-quarter mechanism is Maha, and the cut-off window aligns with the
published result. Yala is reported but is secondary.

**Threshold:** |r| ≥ 0.15 for Maha.

Chosen because D-17 measured the rain-to-yield link itself at r = −0.161. A
proxy weaker than the relationship it stands in for cannot recover the signal:
the two correlations multiply along the chain, so |r| < 0.15 implies an effective
path of under 0.025, which 26 origins cannot detect and which would not matter
if they could.

### Decision rules, fixed in advance

- **|r| ≥ 0.15 with a CI excluding zero** → the chain is intact. Proceed to the
  full ablation (link 3) as the confirmatory test, with `x_enso_maha` /
  `x_enso_yala` interactions included, because Zubair's sign reversal between
  seasons means a single pooled coefficient would average +β and −β toward zero.
- **|r| ≥ 0.15 with a CI including zero** → suggestive but underpowered. Run the
  ablation, and report it as exploratory. Do not change the deployed ensemble on
  it.
- **|r| < 0.15** → the chain is broken at the first link. Run the ablation only
  as a recorded confirmation, and do **not** change the deployed model whatever
  it shows, since any improvement would be unexplained by the stated mechanism
  and therefore more likely a multiple-comparison artefact than a finding.

Secondary windows (`x_enso_cut1`, `x_enso_cut6`, `x_enso_prev_djf`,
`x_enso_lag1`) are reported alongside but are **not** eligible to substitute for
`x_enso_cut3` as the primary test. Choosing whichever window passed would be
selection on the outcome. `x_enso_lag1` exists for a separate purpose: December's
monthly value is not published on 31 December, so if a result holds on `cut3` but
dies on `lag1` it is not deployable in real time, and the report must say so.

### What a null would mean, stated now

Not a weakening of D-17 but a sharpening of it. D-17 currently says the decisive
weather is *not yet observed* at forecast time. A null here would establish the
stronger claim: it is not merely unobserved but **unpredictable from the best
seasonal climate predictor available**, which is a more useful thing for a
future researcher to know than a vague statement that weather is hard.

It would also close the accuracy question with a measured bound rather than an
opinion, and leave the project's remaining work — calibrated intervals, the
four-year publication cap, the unusual-season warning — resting on a transparent account of
uncertainty rather than on a hoped-for gain.

### Gate result — PASS, and by a wide margin

Run with `python -m src.experiments.enso_study`; tables in `reports/tables/enso_gate.csv`
and `enso_zubair_replication.csv`.

**Primary comparison, as registered:** ENSO in the three months ending at the
Maha cut-off against ripening-quarter rainfall, within district-season,
detrended, CI from a year-cluster bootstrap.

| Season | Window | r | 95% CI | n | Threshold |
|---|---|---|---|---|---|
| **Maha** | **`x_enso_cut3`** | **−0.516** | **[−0.665, −0.341]** | 1,067 | ≥ 0.15 — **met** |
| Yala | `x_enso_cut3` | −0.141 | [−0.390, +0.104] | 997 | not met |

**r = −0.516 is 3.4 times the registered threshold**, and the interval is far
from zero. The sign is the one the literature predicts: a higher NINO3.4 at the
end of December means a **drier** January–March. Every secondary Maha window
agrees in sign and magnitude (`cut1` −0.508, `cut6` −0.493, `lag1` −0.505,
`pre3` −0.440, `trend` −0.526), so the result is not an artefact of the one
window that was registered.

`x_enso_lag1` matters disproportionately: at −0.505 it is essentially as strong
as `cut3`, which means the finding does **not** depend on December's monthly
value being published on 31 December. The signal is available with a month of
slack, so it is deployable in real time rather than only in hindsight.

Yala fails, and the failure is coherent rather than puzzling: Yala's cut-off
window is May–July and its remaining season is only August–September, a shorter
and less ENSO-coupled tail than Maha's north-east monsoon quarter.

### The chain, now measured end to end

| Link | Quantity | Source |
|---|---|---|
| 1. ENSO at cut-off → ripening-quarter rain | **r = −0.516** | this gate |
| 2. Ripening-quarter rain → yield | r = −0.161; +61% tail error, CI [+17, +357] | D-17, D-26 |
| 3. ⇒ ENSO at cut-off → Maha yield | **r = +0.157**, CI [−0.014, +0.306] | this run |

Link 3 carries the sign the mechanism requires and the sign Zubair reports —
El Niño dries the ripening quarter, less late rain means less lodging and grain
damage, so Maha yield rises — but its interval clips zero. That is what a chain
of two moderate correlations should look like: −0.516 × −0.161 ≈ +0.083 as a
crude expectation against +0.157 observed, in a sample of 26 years.

**Zubair's Yala result does not replicate here**: r = +0.013, CI [−0.172,
+0.201], where the published direction is negative. Reported rather than
quietly dropped. Possible reasons include irrigation buffering the Yala dry
season far more than in 1952–1997, and a production-versus-yield difference —
Zubair modelled production, which moves with sown extent, while this project
models yield per hectare.

### Analogue years — what the model has actually done

Classified by ENSO state at the cut-off, scored on the rolling-origin backtest.
Bias is positive when the model **under**-forecast, matching the repo
convention in `metrics_by_aggregation.csv`.

| Season | Phase | Origins | MAE | Bias | vs neutral (MAE) |
|---|---|---|---|---|---|
| Maha | El Niño | 9 | 313.7 | **+116.1** | [−84.2, +101.4] |
| Maha | La Niña | 8 | 345.9 | **−39.5** | [−70.5, +170.9] |
| Maha | Neutral | 9 | 306.2 | +62.9 | — |
| Yala | El Niño | 4 | 309.6 | +29.0 | [−77.9, +143.3] |
| Yala | Neutral | 20 | 289.9 | +42.2 | — |

Two things, and the second is the useful one.

**Absolute error is not elevated in ENSO years.** Every interval against
neutral covers zero. This answers the original worry directly: an El Niño does
not make the forecast wildly wrong. The worst origin in the whole backtest,
2010 at MAE 516.9, was a strong La Niña whose damage came from the January 2011
floods — an after-cut-off extreme, exactly D-17's mechanism.

**The error has a direction, and the direction flips with the phase.** Maha
bias runs +116 under El Niño against −40 under La Niña, a **156 kg/ha swing**.
The model does not know about ENSO, so in El Niño years it under-predicts a
season that ENSO was quietly improving. A bias that flips sign with a variable
the model cannot see is the most correctable kind of error there is.

### What follows

Per the registered rules, a pass means the ablation proceeds as the
**confirmatory** test of link 3, with `x_enso_maha` / `x_enso_yala`
interactions, since a pooled coefficient would average the two seasons'
behaviour toward zero. Two commitments hold regardless of how it comes out:

- the deployed ensemble does not change unless the pre-registered primary
  comparison is significant;
- `x_enso*` stays out of `"base + expanded + weather"` in
  `src/models/search.py::feature_sets()` until then, so the control arm of the
  experiment cannot be contaminated by the thing being tested.

This is the first result in the project to open a *possible* route from weather
to the forecast rather than only to its warning. Whether it is a real route is
link 3's question, tested in the next section — and the answer there is no.
D-16 and D-17 stand unchanged either way: local weather observable at the
cut-off still adds nothing significant. What the gate establishes is narrower
and is stated precisely here: a **climate index** observable at the cut-off does
see the part of the season that local weather cannot.

---


### Link 3 — the confirmatory ablation: NULL

Four arms on identical rolling origins, 1995–2020. A1 is the control: exactly
the feature set the deployed ensemble's weather member uses today. Tables in
`reports/tables/enso_ablation.csv` and `enso_ablation_by_season.csv`.

**Mean absolute error by arm (kg/ha):**

| Model | A0 agriculture only | A1 + weather (control) | A2 + enso, no weather | A3 + weather + enso |
|---|---|---|---|---|
| ENSEMBLE | 306.87 | **306.31** | **305.67** | 306.78 |
| huber | 314.97 | 319.20 | 316.33 | 318.57 |
| bayesian_ridge | 312.50 | 314.60 | 314.12 | 314.12 |
| xgboost_mae | 315.91 | 314.86 | 313.86 | 315.25 |
| lightgbm_mae | 315.83 | 317.20 | **312.44** | 317.84 |

**The two pre-registered comparisons, A3 against A1, paired by origin:**

| Model | ΔMAE | 95% CI | Significant |
|---|---|---|---|
| lightgbm_mae (the weather-carrying member) | +0.74 | [−5.05, +6.56] | no |
| ENSEMBLE (what the system would deploy) | +0.51 | [−1.00, +1.99] | no |

**Neither is significant, so per the rules fixed above the deployed ensemble
does not change.** The gate result stands as a finding about the climate
system; it did not convert into forecast skill at this sample size.

### Three observations from the exploratory rows

**The direction largely follows the mechanism.** Three of four Maha
comparisons are negative — huber −7.01, xgboost −6.02, bayesian_ridge −3.86 —
and lightgbm is effectively zero at +0.65. That is the direction the gate
predicts, since ENSO sees Maha's ripening quarter at r = −0.516. All four Yala
comparisons are positive, i.e. worse, which is also what the gate predicts,
since ENSO sees Yala's tail at only −0.141. Adding a feature that carries no
signal for a season adds noise to it.

**No season-level result is significant.** The largest is a harm in the
expected place: xgboost on Yala, +7.13 kg/ha, CI [−0.48, +15.90]. An earlier
run of this ablation, made before the current panel, recorded it as
significant (+6.83, CI [+1.21, +13.01]); on the current panel the interval just
includes zero. It is exploratory either way, and is not cited as evidence.

**A2 beats the control for all five models, and was not the registered
comparison.** ENSO *replacing* local weather gives ENSEMBLE 305.67 against
306.31, and lightgbm 312.44 against 317.20 — a 4.8 kg/ha gain in the member
that actually carries weather. This is noted and explicitly **not** claimed:
selecting A2 after seeing the table is precisely the behaviour the
pre-registration exists to prevent, and D-23 records a comparison that went
wrong in exactly this way. It is a hypothesis for a future study with more
years, not a result of this one.

### Why a real mechanism did not become forecast skill

Three reasons, all quantified elsewhere in this log, and they compound.

**The chain is multiplicative.** ENSO → ripening rain is −0.516 and ripening
rain → yield is −0.161, so the implied end-to-end path is roughly 0.083. The
directly measured ENSO → Maha yield correlation, +0.157, is consistent with
that. A relationship of that size moves MAE by a few kg/ha against a 306 kg/ha
baseline, which 26 origins cannot resolve.

**ENSO is a pure year effect.** NINO3.4 is one number for the whole Pacific,
so every district in a season receives the same value. Year effects account
for 11.4% of this project's error variance against 85.2% idiosyncratic
district-season noise (D-15), which caps what any national index can
contribute regardless of how real it is.

**The ensemble dilutes it fourfold.** Only one of four equally weighted
members carries weather, so any member-level effect is divided roughly by four
at the output. The member row is the sharper test and the ensemble row is what
the system would actually do. Here the member-level effect is itself null
(+0.74 kg/ha), so the dilution is not visible in this ablation; D-26 measures
it directly.

### What this changes, and what it does not

**Does not change:** the deployed ensemble, the feature sets used by
`final_model`, or any published metric. `x_enso*` stays out of
`"base + expanded + weather"` in `src/models/search.py::feature_sets()`, guarded by
`test_production_feature_set_stays_free_of_enso`.

**Does change the project's account of weather.** Before this, the accurate
summary was "weather adds nothing measurable, for reasons not yet established".
After it, the account is specific and defensible at three levels:

1. Local weather observable at the cut-off adds nothing significant to mean
   accuracy (D-16, D-17) — confirmed again here by A1 failing to beat A0.
2. Weather matters substantially in the tails, but the damaging part falls after
   the cut-off (D-26).
3. A climate index observable at the cut-off genuinely *does* see that part —
   r = −0.516, and it survives a one-month publication lag at −0.505 — but the
   signal is too small, too national and too diluted to improve a
   district-level forecast in 26 years of data.

That is a much stronger position than a bare null. It says what would have to
be true for weather to help, and shows which of those conditions holds.

**Kept for its own sake:** `src/data/enso.py` and `src/experiments/enso_study.py` stay in the
repository. The analogue-year table is the direct answer to the question that
prompted this work — El Niño years are *not* the model's bad years, and the
error in them is a 156 kg/ha directional bias rather than inflated spread —
and that answer is worth having whether or not it improves the forecast.
`x_enso*` remains in `weather_features.csv` at no cost, so a later study with
more seasons can pick this up without refetching or re-deriving anything.

---

<!-- Append new decisions above this line. -->
