# PaddyPredict

**An Explainable Machine Learning System for Forecasting Paddy Yield in Sri Lanka at District and National Level, from Historical Agricultural and Climate Records**

CS5998 Capstone Project · MSc Data Science & Artificial Intelligence · Semester 3

---

## What this is

A machine-learning system that forecasts paddy yield (kg/ha) for Sri Lankan
districts and cultivation seasons from official agricultural statistics and
historical weather, and serves an interpretable forecast through a web
application.

It is a **decision-support tool for yield estimation and agricultural
planning** — district- and national-level estimates, not farm-level
measurements, and no claim to forecast food security.

Forecasts are issued at a **mid-season cut-off** (31 December for Maha, 31 July
for Yala), using only what was knowable at that moment.

## Project definition

| | |
|---|---|
| **Problem type** | Prediction (regression) |
| **Data type** | Tabular — panel of district × season × year |
| **Target** | `yield_kg_ha` — district-season average paddy yield |
| **Geography / period** | Sri Lanka, 25 districts, 1982–2025 |
| **Baseline** | 3-season moving average |
| **Model** | Equal-weight ensemble of four members (Huber, Bayesian ridge, XGBoost, LightGBM) |
| **Metrics** | MAE, RMSE, R² (MAPE secondary), with paired bootstrap intervals |
| **Interpretation** | Permutation importance + SHAP, surfaced in the application |
| **Deployment** | Streamlit application |
| **External LLM APIs** | **None** |

## Research questions

1. **RQ1** — How accurately can paddy yield be forecast at district and
   national level using historical agricultural data?
2. **RQ2** — Does incorporating seasonal weather improve on a historical-yield
   baseline?
3. **RQ3** — Which agricultural and weather features contribute most?

## Data sources

| Source | Provides | Coverage |
|---|---|---|
| [Department of Census and Statistics, Sri Lanka](https://www.statistics.gov.lk/Agriculture/StaticalInformation/PaddyStatistics) | Sown extent, harvested extent, average yield, production, by district and season | 1979–2025 |
| [CHIRPS via ClimateSERV](https://climateserv.servirglobal.net/) | Daily gauge-blended rainfall, ~5 km | 1981 → present |
| [NASA POWER](https://power.larc.nasa.gov/) | Daily temperature, humidity, soil wetness | 1981 → present |
| [NOAA PSL](https://psl.noaa.gov/data/correlation/nina34.anom.data) | Monthly NINO3.4 anomaly (ENSO state) | 1948 → present |

Boundary and agro-ecological polygons in `data/external/` are reference layers,
not measurements. Nothing comes from Kaggle. Per-file provenance, including the
hazards actually found in each source, is in
[`data/README.md`](data/README.md).

DCS records begin in 1979, weather in 1981, and lag features consume one
further season — hence the **1982–2025** modelling period.

## Results

Rolling-origin backtest: 26 independent out-of-sample origins, 1995–2020,
1,236 district-season forecasts.

| Model | MAE | RMSE | R² | Within 10% | Skill |
|---|--:|--:|--:|--:|--:|
| **Final ensemble (4 members)** | **306.3** | **421.9** | **0.720** | **69.9%** | **+7.3%** |
| Linear Regression | 320.6 | 429.8 | 0.711 | 67.5% | +2.9% |
| *Baseline: 3-season moving average* | *330.3* | *451.2* | *0.680* | *67.2%* | — |
| Random Forest | 338.7 | 466.0 | 0.659 | 68.1% | −2.6% |
| XGBoost | 340.1 | 462.1 | 0.664 | 66.5% | −3.0% |

MAE and RMSE in kg/ha. The ensemble's margin over the baseline is **−23.9
kg/ha, 95% CI [−35.4, −12.7]**, winning 81% of origins — the interval excludes
zero, which several individually-plausible-looking differences in this project
do not.

**Accuracy depends on the level of aggregation**, and this table determines
where the system is usable:

| Level | n | MAE | MAPE | Within 10% |
|---|--:|--:|--:|--:|
| district × season | 1,236 | 306.3 | 8.5% | 69.9% |
| climate zone × season | 156 | 174.8 | 4.6% | 94.2% |
| national × season | 52 | 154.8 | 3.8% | 98.1% |
| national, both seasons | 26 | 127.0 | 3.1% | 100% |

District errors are largely independent and cancel on aggregation. The system
is dependable for national planning and indicative at district level, and the
application labels it that way.

**Three principal findings.**

*Weather does not measurably improve mean accuracy.* It helps every model by
1.5–5.7%, but over 26 origins not one of those differences is significant.
Weather matters substantially in the tails — error is 61% higher in seasons with
extreme late rainfall and 45% higher with extreme heavy-rain days, both
significant — but every damaging variable falls *after* the cut-off, so the
forecast cannot see it. A climate index can see that half for Maha
(NINO3.4 against post-cut-off rain, r = −0.516) and still does not improve the
forecast. Adding more weather carriers was tested
and made things monotonically worse. One weather member is kept, as a tested
position rather than an omission.

*Skill persists further than intervals do.* The model still beats a naive
forecast by 15.7% eight seasons out, because it is mostly exploiting a
district's level and trend. But real-time interval coverage collapses past that
point, so the system **measures** to 16 steps and **publishes** to 8 — the
publish horizon is derived from the coverage table, not chosen.

*The 2021–2025 agrochemical-ban years are held out of every headline figure.*
The ban cost Maha over a third of its yield. No model fitted on four decades of
agronomy could anticipate a policy shock, and folding those years into the
average would hide both the shock and the limitation.

## Repository layout

```
config.yaml      every path, season boundary and split
data/            raw/ → interim/ → processed/, plus external/ reference layers
notebooks/       the analysis narrative, 01-09
src/             data/ features/ models/ evaluation/ experiments/ visualization/
app/             the Streamlit application
models/          the deployed ensemble
reports/         12 figures, 76 tables
docs/            decision log, project structure
tests/           179 tests, including the leakage guard
run_all.py       reproduces the pipeline end to end
```

[`docs/STRUCTURE.md`](docs/STRUCTURE.md) explains what lives where and why,
including why `config.py` cannot move.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

## Running it

```bash
python run_all.py                        # whole pipeline, from committed data/raw
python run_all.py --skip-collection      # same, reusing existing data/interim tables
python run_all.py --core-only            # data, features, EDA and headline comparison only
python run_all.py --with-search          # also re-run the model search (about 35 minutes)
python run_all.py --with-slow-experiments  # also re-run the D-23 model families (over an hour)
python -m src.data.audit                 # independent check of the data integration
python -m src.evaluation.metrics         # every figure quoted above
python -m src.evaluation.ceiling         # is the remaining error reducible?
python -m src.forecast                   # the published forecast horizon
pytest tests/ -q                         # 179 tests
streamlit run app/streamlit_app.py       # the application
```

The notebooks are committed **with their outputs**, so they can be read without
running anything. To regenerate them:

```bash
python notebooks/_build.py
jupyter nbconvert --execute --inplace notebooks/0*.ipynb
```

## Documentation

| | |
|---|---|
| [`docs/DECISIONS.md`](docs/DECISIONS.md) | 29 recorded decisions, several of them revised by evidence |
| [`docs/STRUCTURE.md`](docs/STRUCTURE.md) | What lives where, and why |
| [`data/README.md`](data/README.md) | Per-file provenance and source hazards |
| [`reports/figures/fig12_architecture.png`](reports/figures/fig12_architecture.png) | System architecture |
| [`reports/figures/fig13_system_architecture.png`](reports/figures/fig13_system_architecture.png) | System architecture, component view |
