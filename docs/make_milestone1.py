"""Generate the Milestone 1 project-definition document.

Written to match the house style of the sample supplied with the assignment:
a short course line, a descriptive title, a bounded-scope table before the
numbered sections, then five `Heading 1` sections that are predominantly
bulleted rather than prose, and a closing statement about LLM use.

Two conventions from that sample are deliberate rather than incidental.

The voice is **forward-looking throughout** - "will build", "download",
"compare" - because this document is a project *definition*. It states what
is intended and how it will be judged, not what any of it turned out to show.
The one exception is the feasibility note, which reports the prototype that
justifies the scope, and which the guide asks for.

Section 3 carries the programme module in each sub-heading, since the guide
requires intended methods to be linked to modules and the sample's headings
are otherwise organised by activity.

Run::

    python docs/make_milestone1.py
"""

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt, RGBColor

INK = RGBColor(0x1A, 0x1A, 0x1A)
MUTED = RGBColor(0x55, 0x55, 0x55)
RULE = RGBColor(0xBF, 0xBF, 0xBF)

APP_NAME = "PaddyPredict"
TITLE = ("PaddyPredict: Machine Learning-Based Forecasting of Paddy Yield in "
         "Sri Lanka at District and National Level, from Agricultural and "
         "Climate Records")

SCOPE = [
    ("Problem type", "Prediction - regression on a continuous target"),
    ("Data type", "Tabular panel: district x season x year"),
    ("Technique category", "Supervised machine learning + explainable AI (no deep learning)"),
    ("System context", "Reproducible data pipeline + interactive forecasting application"),
    ("Target variable", "Average paddy yield, kilograms per hectare"),
    ("Reporting levels", "District and national (national by extent-weighted aggregation)"),
    ("Scope", "Sri Lanka, 25 districts, Maha and Yala seasons, 1982-2026"),
]

OBJECTIVES = [
    "Build an automated, reproducible pipeline combining official paddy statistics "
    "with daily weather and a seasonal climate index.",
    "Engineer features describing each district's recent yield trajectory, its "
    "irrigation and agro-ecological context, and the weather available at a fixed "
    "mid-season cut-off.",
    "Establish historical baselines first, then train and compare regression models "
    "against them, so improvement is measured rather than assumed.",
    "Test whether seasonal weather improves the forecast beyond past yield alone - "
    "the project's main experiment.",
    "Quantify the uncertainty around each forecast, explain the predictions, and "
    f"deliver both the district and the national view through an interactive "
    f"application ({APP_NAME}).",
]

SOURCES = [
    ("Department of Census and Statistics, Sri Lanka (statistics.gov.lk): ",
     "district paddy yield and sown and harvested extent, by irrigation scheme, for "
     "Maha and Yala from 1979. Provides the target and the core predictors."),
    ("CHIRPS, via the ClimateSERV API: ",
     "daily gauge-blended rainfall at roughly 5.5 km resolution from 1981."),
    ("NASA POWER: ",
     "daily temperature, humidity and soil wetness from 1981, area-weighted to "
     "districts. No API key required."),
    ("NOAA Physical Sciences Laboratory: ",
     "the monthly NINO3.4 anomaly, a standard measure of El Nino and La Nina state."),
    ("Department of Agriculture and geoBoundaries: ",
     "agro-ecological zone and district boundary polygons, used to assign a climatic "
     "zone and to aggregate gridded weather."),
]

SOURCE_NOTES = [
    "The sources will be joined on district, season and year, with district names "
    "standardised so an unrecognised spelling raises rather than dropping a row.",
    "Yield records begin in 1979 but daily weather begins in 1981, and lagged "
    "predictors consume one further season, so the modelling period is 1982-2026.",
    "An initial look suggests roughly 2,150 usable district-season observations, with "
    "missingness expected in conflict-affected northern and eastern districts.",
]

METHODS = [
    ("Data acquisition, integration and cleaning (Data Engineering / Data Management)", [
        "Download each source automatically with local caching, so the pipeline can be "
        "re-run without repeated network access.",
        "Parse each official release explicitly rather than with one generic reader, "
        "since layouts differ between years.",
        "Join on district, season and year; check for duplicate keys, impossible "
        "extents, and yields recorded as zero alongside a non-zero harvested area.",
    ]),
    ("Feature engineering and exploratory analysis (Data Mining / Statistical Analysis)", [
        "Build lagged predictors within district and season - previous yield, a moving "
        "average, a trailing trend - so no feature can carry future information.",
        "Aggregate daily weather to the season in two windows: the full season, and the "
        "window truncated at the mid-season cut-off.",
        "Explore yield trends by district and zone, Maha against Yala, and weather "
        "relationships.",
    ]),
    ("Regression modelling and model selection (Machine Learning)", [
        "Model the change from the previous same-season yield rather than its level, "
        "since yield has risen over the period.",
        "Use linear regression as an interpretable baseline, compare it with regularised "
        "models, random forests and gradient boosting, and form an ensemble only if the "
        "comparison justifies it.",
        "Tune hyperparameters on a validation partition, never on the test years.",
    ]),
    ("Evaluation design and statistical inference (Statistics for Data Science)", [
        "Split chronologically, never at random: a random split would train on later "
        "seasons and test on earlier ones.",
        "Judge every model against historical baselines rather than by its absolute "
        "score, using rolling-origin backtesting with bootstrap confidence intervals.",
        "Report MAE, RMSE, R-squared and MAPE in kg/ha, with normalised equivalents.",
        "Quantify the uncertainty around each forecast, and use how well those "
        "estimates hold up out of sample to judge how far ahead the system can "
        "responsibly publish.",
    ]),
    ("Interpretation and responsible reporting (Explainable / Responsible AI)", [
        "Explain predictions with permutation importance and SHAP, globally and for an "
        "individual district-season.",
        "Analyse error by district, season and climatic zone rather than reporting a "
        "single headline figure.",
        "Report predictive associations rather than causal effects, and state the "
        "limitations openly.",
    ]),
    ("Deployment (Software Engineering for Data Science)", [
        "Build a Streamlit application with a national and a district view, each "
        "forecast accompanied by an explanation of its drivers.",
        "Enforce the forecast cut-off with automated tests rather than asserting it in "
        "prose, because a leak produces better metrics, not worse.",
        "Keep the pipeline reproducible: pinned dependencies, fixed seeds, and a public "
        "repository.",
    ]),
]

OUTPUTS = [
    "A reproducible data and modelling pipeline.",
    "A cleaned, documented district-season panel and an exploratory data analysis.",
    "A comparison of historical baselines against machine-learning models, with a "
    "justified final choice.",
    "The weather experiment: agriculture-only against agriculture-plus-weather, "
    "answering the secondary research question.",
    "Yield forecasts for unpublished seasons at district and national level, each "
    "with an indication of how uncertain it is.",
    "Global and district-level explanations of the predictions.",
    f"The {APP_NAME} application, and a final report with a reproducibility checklist.",
]

RISKS = [
    ("Official tables are published as spreadsheets with layouts that differ between "
     "releases.",
     "Parse each release explicitly and fail loudly on an unrecognised district name, "
     "rather than dropping rows silently."),
    ("Records are missing or unreliable for conflict-affected districts.",
     "Quantify missingness per district and evaluate with and without them, rather "
     "than deleting them."),
    ("Data leakage: a feature that would not be available when the forecast is issued.",
     "Fix the issue point at a mid-season cut-off and enforce it with automated tests."),
    ("A single train/test split gives an unrepresentative result.",
     "Use rolling-origin backtesting over many origins, with confidence intervals on "
     "differences."),
    ("A structural break, such as an abrupt agricultural policy change, distorts "
     "evaluation.",
     "Identify the affected period and report it separately rather than mixing it into "
     "the headline."),
    ("Gridded weather may misrepresent local conditions, and a weather effect confined "
     "to extreme seasons may not show in a pooled average.",
     "Validate the rainfall product against an independent reference, and examine "
     "extreme and rainfed seasons as well as pooled error."),
    ("Machine learning may not improve on a simple historical baseline.",
     "Treat that as a reportable finding: the comparison is the research question."),
    ("Assumptions: seasons follow the standard calendar, with a Maha season labelled by "
     "its starting year; district boundaries are stable enough to serve as a consistent "
     "unit; and the previous season's statistics are published before a forecast is due.",
     "Record the season windows in configuration so they can be revised in one place, "
     "state the rest as limitations, and treat any season whose predecessor is "
     "unpublished as not forecastable."),
]


def _style(document: Document) -> None:
    section = document.sections[0]
    section.page_width, section.page_height = Cm(21.0), Cm(29.7)
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(section, side, Cm(1.91))


def _heading(document: Document, text: str) -> None:
    paragraph = document.add_paragraph(style="Heading 1")
    paragraph.paragraph_format.space_before = Pt(10)
    paragraph.paragraph_format.space_after = Pt(4)
    run = paragraph.add_run(text)
    run.font.size = Pt(12)
    run.bold = True
    run.font.color.rgb = INK


def _subheading(document: Document, text: str) -> None:
    paragraph = document.add_paragraph()
    paragraph.paragraph_format.space_before = Pt(6)
    paragraph.paragraph_format.space_after = Pt(2)
    run = paragraph.add_run(text)
    run.bold = True
    run.font.size = Pt(9.5)
    run.font.color.rgb = INK


def _body(document: Document, text: str, *, size: float = 9.5) -> None:
    paragraph = document.add_paragraph()
    paragraph.paragraph_format.space_after = Pt(4)
    paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    run = paragraph.add_run(text)
    run.font.size = Pt(size)


def _bullet(document: Document, text: str, *, lead: str | None = None,
            size: float = 9.5) -> None:
    paragraph = document.add_paragraph(style="List Paragraph")
    paragraph.paragraph_format.space_after = Pt(2)
    paragraph.paragraph_format.left_indent = Cm(0.7)
    paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    marker = paragraph.add_run("•  ")
    marker.font.size = Pt(size)
    if lead:
        bold = paragraph.add_run(lead)
        bold.bold = True
        bold.font.size = Pt(size)
    run = paragraph.add_run(text)
    run.font.size = Pt(size)


def _table(document: Document, headers: list[str], rows: list[tuple],
           widths: list[float]) -> None:
    table = document.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False

    for cell, header, width in zip(table.rows[0].cells, headers, widths):
        cell.width = Cm(width)
        paragraph = cell.paragraphs[0]
        paragraph.paragraph_format.space_after = Pt(1)
        run = paragraph.add_run(header)
        run.bold = True
        run.font.size = Pt(9)
        run.font.color.rgb = INK

    for values in rows:
        cells = table.add_row().cells
        for cell, value, width in zip(cells, values, widths):
            cell.width = Cm(width)
            paragraph = cell.paragraphs[0]
            paragraph.paragraph_format.space_after = Pt(1)
            run = paragraph.add_run(str(value))
            run.font.size = Pt(9)
    document.add_paragraph().paragraph_format.space_after = Pt(2)


def build(output: Path) -> Path:
    document = Document()
    _style(document)

    course = document.add_paragraph()
    course.paragraph_format.space_after = Pt(1)
    run = course.add_run("CS5998 Capstone Project — Milestone 1: Project Definition")
    run.font.size = Pt(10)
    run.font.color.rgb = MUTED

    title = document.add_paragraph()
    title.paragraph_format.space_after = Pt(2)
    run = title.add_run(TITLE)
    run.bold = True
    run.font.size = Pt(15)
    run.font.color.rgb = INK

    meta = document.add_paragraph()
    meta.paragraph_format.space_after = Pt(8)
    run = meta.add_run(
        f"Proposed application name: {APP_NAME}   ·   "
        "Student: ____________________   ·   Date: ______________")
    run.font.size = Pt(9)
    run.font.color.rgb = MUTED

    _table(document, ["Bounded choice", "Selection"], SCOPE, [4.6, 12.5])

    # ---- 1 ---------------------------------------------------------------
    _heading(document, "1. Problem statement")
    _body(document,
          "Paddy is Sri Lanka's staple crop, and district-level yield varies "
          "substantially between cultivation seasons. The Department of Census and "
          "Statistics estimates average yield through crop-cutting surveys and "
          "publishes district figures only some months after each season ends. An "
          "estimate available earlier would give agricultural planners an indication "
          "of expected production before the official figure arrives.")
    _body(document,
          "This project will build a forecasting tool that predicts average paddy "
          "yield in kilograms per hectare for each of Sri Lanka's 25 districts and "
          "both cultivation seasons, from historical agricultural statistics, "
          "seasonal weather and a climate index. One observation is one district in "
          "one season of one year. The forecast is issued at a fixed mid-season "
          "cut-off using only information that exists at that moment, so the system "
          "is a genuine forecast rather than a retrospective estimate.")
    _body(document,
          "Forecasts are produced at district level and also reported nationally, by "
          "combining the district figures weighted by harvested extent. Both levels "
          "are intended outputs rather than one being a by-product: a planner works "
          "with the national total, while the district view is what makes it "
          "actionable, and errors that are specific to one district should partly "
          "cancel when districts are combined - an expectation the evaluation will "
          "test rather than assume. The system is decision support at those two "
          "levels; it is explicitly not a farm-level prediction tool, and it does not "
          "claim to forecast food security.")

    _subheading(document, "Project objectives")
    for objective in OBJECTIVES:
        _bullet(document, objective)

    # ---- 2 ---------------------------------------------------------------
    _heading(document, "2. Data sources (public, freely available)")
    for lead, text in SOURCES:
        _bullet(document, text, lead=lead)
    for note in SOURCE_NOTES:
        _bullet(document, note)

    # ---- 3 ---------------------------------------------------------------
    _heading(document, "3. Intended methods (linked to programme modules)")
    for subheading, bullets in METHODS:
        _subheading(document, subheading)
        for bullet in bullets:
            _bullet(document, bullet)

    # ---- 4 ---------------------------------------------------------------
    _heading(document, "4. Expected outputs")
    for item in OUTPUTS:
        _bullet(document, item)

    # ---- 5 ---------------------------------------------------------------
    _heading(document, "5. Key risks, assumptions and mitigations")
    _table(document, ["Risk / assumption", "Mitigation"], RISKS, [8.3, 8.8])

    _subheading(document, "Feasibility")
    _body(document,
          "A short feasibility check was carried out before settling this scope, to "
          "retire the largest risk the definition stage can address: whether the "
          "sources can in fact be joined. Each has been located and a first trial "
          "panel assembled, giving roughly 2,150 usable district-season observations "
          "across 25 districts. That check also surfaced the source hazards the "
          "parsing work will need to absorb - inconsistent sheet layouts, year-label "
          "errors, non-district rows interleaved with districts, and yields recorded "
          "as zero alongside a non-zero harvested extent - and time for handling them "
          "is budgeted into the preprocessing stage. On that basis the scope above is "
          "judged achievable in the timeframe.")

    closing = document.add_paragraph()
    closing.paragraph_format.space_before = Pt(8)
    run = closing.add_run(
        "Use of LLMs: no external LLM APIs will be used in the pipeline. All "
        "components are classical data science and machine learning.")
    run.bold = True
    run.font.size = Pt(9.5)

    output.parent.mkdir(parents=True, exist_ok=True)
    document.save(output)
    return output


if __name__ == "__main__":
    path = build(Path(__file__).resolve().parent / "Milestone1_Project_Definition.docx")
    print(f"written -> {path}")
