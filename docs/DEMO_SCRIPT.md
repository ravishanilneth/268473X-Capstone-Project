# Milestone 2 demo — 6:00 maximum

Rehearse against a timer. The limit is hard, and over-running is an avoidable
loss of marks. Every figure quoted below is produced by `python -m src.evaluation.metrics`,
so check them against the live output before recording rather than reading from here.

Have open before you start: a terminal in the repository root, the Streamlit app
already running at `localhost:8501`, and `reports/figures/` in a file browser.

---

## 0:00 – 0:40 · The problem

> "Paddy is Sri Lanka's staple crop. The Department of Census and Statistics
> publishes district-level yield by season, but only months after harvest. If a
> reliable estimate existed mid-season, it would support planning decisions that
> currently wait for the official figure.
>
> This project forecasts district-season paddy yield in kilograms per hectare,
> for 25 districts and two cultivation seasons, from 1982 to 2025. It is a
> decision-support estimate at district level — not a farm-level prediction."

Show: the title slide or the app's header.

**Do not say** the system predicts or prevents food shortages. It does not.

---

## 0:40 – 1:30 · The data

> "Three sources, all free and public. Official DCS paddy statistics — 29,675
> records covering yield and extent. CHIRPS gauge-blended rainfall at 5.5 km.
> NASA POWER for temperature, humidity and soil wetness.
>
> The DCS files carry real hazards: two different sheet layouts, year-label
> typos at source, non-district rows interleaved with districts, and 21 yields
> recorded as zero alongside a non-zero harvested extent — a harvested field
> cannot average zero, so those are missing values written as zero."

Show: `data/README.md`, then `reports/tables/panel_coverage.csv`.

> "That gives 2,155 modellable district-season observations."

---

## 1:30 – 2:30 · Preprocessing and features

Run live:

```
python -m src.data.audit
```

> "The integration is audited independently — the source workbook is re-read and
> compared against the panel, and seasonal aggregates are recomputed straight
> from the daily weather. Five of five and five of five exact matches.
>
> The strongest check is external: the January 2011 floods appear as the largest
> positive rainfall anomaly on record with a negative yield anomaly, and 1995 and
> 1988 are the driest Maha seasons with negative yield anomalies. If weather were
> joined to the wrong season, those would not line up."

> "Features are lagged strictly within district and season, always from the
> previous season or earlier. Normalisation and encoding sit inside the
> scikit-learn Pipeline, not the cleaning stage — fitting a scaler on the full
> dataset before splitting would leak test-period statistics."

Show: `reports/figures/fig12_architecture.png`.

---

## 2:30 – 3:30 · Baseline and models

> "The baseline is deliberately strong: a three-season moving average, which
> already reaches 330 kilograms per hectare. Beating a naive baseline is the
> actual test, not beating zero.
>
> Evaluation is rolling-origin backtesting — the model retrains at every origin
> year from 1995 and is tested on the year it has never seen. Twenty-six
> independent out-of-sample tests instead of one split."

Run live:

```
python -m src.evaluation.metrics
```

> "Linear regression, random forest, XGBoost, and a four-member ensemble. Note
> that random forest and XGBoost individually are *worse* than the moving
> average. Only the ensemble significantly beats it."

---

## 3:30 – 4:30 · Results and what they mean

Point at the table on screen.

> "The ensemble reaches 306 kilograms per hectare mean absolute error, R-squared
> 0.721, 91.5% accuracy. Against the baseline that is a 7.3% improvement —
> minus 23.8 kilograms per hectare, confidence interval excluding zero, winning
> 81% of the 26 origins.
>
> The same forecasts aggregated to national level reach 96.8% accuracy, because
> district errors are largely idiosyncratic and cancel when combined. That
> aggregation level is also the more policy-relevant output.
>
> On research question two — does weather help? No, not significantly. That is
> not because weather is irrelevant. The strongest weather effect we found is
> rain during the ripening quarter, which reduces yield. But at the moment the
> forecast is issued, that quarter is still in the future. The weather that
> matters most is the weather not yet knowable."

Show: `reports/figures/fig11_backtest_by_origin.png`.

---

## 4:30 – 5:30 · The application

Switch to the running app.

> "Pick a district and season. The forecast appears with the district's own
> historical average for context, and the four ensemble members shown separately
> — where they disagree, the season is unusual relative to what each model
> learned. Inputs outside the training range raise a warning rather than
> returning a confident number.
>
> The national tab aggregates district forecasts by harvested extent, with a
> zonal breakdown."

Do: change district from Kurunegala to Anuradhapura, switch to the National tab,
open the About tab briefly to show the stated limitations.

---

## 5:30 – 6:00 · Limitations and next steps

> "Three honest limitations. Conflict-affected northern districts have sparse
> records and the largest errors. Performance roughly halves under structural
> break — during the 2021 agrochemical ban the simplest baseline became the most
> robust predictor. And two-thirds of year-to-year district variation is
> idiosyncratic: a predictor given the actual yields of all 24 other districts in
> the same season still cannot beat this model, which says the remaining error is
> an information limit, not a modelling one.
>
> Next: the final report, and the reproducibility checklist. The whole pipeline
> already reproduces from raw data in 91 seconds."

---

## Checklist before recording

- [ ] `python run_all.py --skip-collection` completes cleanly
- [ ] `pytest tests/ -q` — 83 passing
- [ ] App running and responsive; district and national tabs both load
- [ ] Figures present in `reports/figures/`
- [ ] Timer rehearsal under 6:00
- [ ] Screen resolution set so terminal text is legible when compressed
