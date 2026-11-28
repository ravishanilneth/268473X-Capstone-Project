"""Behavioural guards on the Streamlit app itself.

Every assertion here corresponds to something that was reported as broken
after it had been changed and believed working, which is the argument for
testing the app rather than only the modules beneath it:

* inputs were pre-filled, so the app answered a question that had not been asked;
* the submit button latched, so changing a dropdown produced a new forecast
  with no further click;
* the forecast marker was a single point on a line chart and drew nothing,
  appearing only on hover.

``AppTest`` runs the real script, so these catch a reintroduced default index
or a removed guard in a way that reading the file cannot. The app is executed
once per test module and the resulting state reused, because each run loads the
persisted ensemble.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("streamlit.testing.v1")

from streamlit.testing.v1 import AppTest

# AppTest resolves relative paths against the file that calls it, so a bare
# "app/streamlit_app.py" would be looked up under tests/.
APP = str((Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py"))
TIMEOUT = 900


@pytest.fixture(scope="module")
def opened():
    """The app as a reader first sees it, before any interaction."""
    return AppTest.from_file(APP, default_timeout=TIMEOUT).run()


def test_app_renders_without_error(opened):
    assert opened.exception == []


def test_every_input_starts_empty(opened):
    """No pre-selected district, season or year in either tab."""
    values = [box.value for box in opened.selectbox]
    assert values, "no selectboxes rendered"
    assert all(value is None for value in values), values


def test_nothing_is_computed_before_a_selection_is_submitted(opened):
    """An empty form must not produce a forecast, or the button is decorative."""
    assert len(opened.metric) == 0
    # Assert the prompts themselves rather than counting info boxes: the About
    # tab also renders one, so a raw count would break whenever explanatory
    # text is added and would be testing the wrong thing.
    prompts = [block.value for block in opened.info
               if "press **Show forecast**" in block.value]
    assert len(prompts) == 2, "expected one prompt per forecast tab"


def test_submit_is_disabled_until_the_form_is_complete():
    """Partial selections must not be submittable."""
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    assert all(button.disabled for button in at.button)

    at.selectbox("dis_district").select("Anuradhapura").run()
    assert at.button[1].disabled, "district alone should not enable submit"

    at.selectbox("dis_season").select("Yala").run()
    assert at.button[1].disabled, "season without a year should not enable submit"

    at.selectbox("dis_year").select(2026).run()
    assert not at.button[1].disabled


def test_year_choices_appear_only_after_a_season_is_chosen():
    """The year list depends on the season, so it cannot be offered first."""
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    year_box = at.selectbox("dis_year")
    assert year_box.disabled
    assert list(year_box.options) == []

    at.selectbox("dis_season").select("Maha").run()
    assert not at.selectbox("dis_year").disabled
    assert len(at.selectbox("dis_year").options) > 0


def test_a_submitted_forecast_renders_and_charts_the_history():
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    at.selectbox("dis_district").select("Kurunegala").run()
    at.selectbox("dis_season").select("Yala").run()
    at.selectbox("dis_year").select(2026).run()
    at.button[1].click().run()

    assert at.exception == []
    assert len(at.metric) >= 4
    # The district history, plus the driver breakdown added with the
    # explainability section.
    assert len(at.get("vega_lite_chart")) == 2


def test_the_chart_shows_history_the_track_record_and_the_forecast_band():
    """All three series must be drawn, each with a visible mark.

    This replaced a test for a single diamond marker, which was right when the
    chart showed one forecast point against history. The chart now carries
    three series — recorded, the model's hindcast, and the forecast with its
    interval — and the property worth guarding is that none of them is
    silently missing. In particular the hindcast line is the app's only
    remaining view of the model's track record, since past seasons were taken
    out of the picker.
    """
    import json

    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    at.selectbox("dis_district").select("Kurunegala").run()
    at.selectbox("dis_season").select("Yala").run()
    at.selectbox("dis_year").select(2026).run()
    at.button[1].click().run()

    chart = at.get("vega_lite_chart")[0]
    spec = chart.spec if isinstance(chart.spec, dict) else json.loads(chart.spec)

    marks = []
    for layer in spec.get("layer", []):
        mark = layer.get("mark")
        marks.append(mark.get("type") if isinstance(mark, dict) else mark)

    # The series names are not asserted: Altair passes the data to Streamlit
    # as Arrow rather than inlining it in the spec, so the column values are
    # not in this JSON. The layer structure is what the spec does carry, and
    # one line-plus-circle pair per series is equivalent evidence.
    assert marks.count("line") == 3, f"expected three series, got {marks}"
    assert marks.count("circle") == 3, "every series needs a visible point mark"
    assert "area" in marks, "the forecast interval band is missing"


def test_changing_an_input_clears_the_result_until_resubmitted():
    """The regression that made the button decorative once pressed."""
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    at.selectbox("nat_season").select("Yala").run()
    at.selectbox("nat_year").select(2026).run()
    at.button[0].click().run()
    assert len(at.metric) >= 4

    at.selectbox("nat_year").select(2027).run()
    assert len(at.metric) == 0, "a changed input must clear the previous result"

    at.button[0].click().run()
    assert len(at.metric) >= 4


def test_only_unpublished_seasons_are_offered():
    """The picker must not re-serve yields anyone can already look up.

    This replaced a test for the agrochemical-ban warning, which fired on
    2021-2025 and is now unreachable by construction: the earliest selectable
    season is the first unpublished one, and that boundary only moves forward.
    """
    import pandas as pd

    from src.config import resolve

    published = pd.read_csv(resolve("interim") / "integrated_panel.csv")
    latest_published = int(published[published["yield_kg_ha"].notna()]["year"].max())

    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    for season, key in (("Maha", "nat_season"), ("Yala", "nat_season")):
        at.selectbox(key).select(season).run()
        offered = [int(year) for year in at.selectbox("nat_year").options]
        assert offered, f"no seasons offered for {season}"
        assert min(offered) > latest_published, (
            f"{season} offers {min(offered)}, which DCS has already published")


def _district_forecast(district: str, season: str, year: int):
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    at.selectbox("dis_district").select(district).run()
    at.selectbox("dis_season").select(season).run()
    at.selectbox("dis_year").select(year).run()
    return at.button[1].click().run()


def test_a_forecast_is_explained_in_kg_per_hectare():
    """The explainability claim in the title has to be visible in the system."""
    at = _district_forecast("Kurunegala", "Yala", 2026)
    assert at.exception == []

    labels = [metric.label for metric in at.metric]
    assert "Starting point" in labels
    assert "Net effect of drivers" in labels
    assert "This model's prediction" in labels

    headers = [block.value for block in at.markdown if block.value.startswith("#####")]
    assert "##### Why this forecast" in headers
    # The history chart plus the driver chart.
    assert len(at.get("vega_lite_chart")) == 2


def test_the_explanation_reconciles_on_screen():
    """The caption states a sum; it must be the sum actually displayed."""
    at = _district_forecast("Kurunegala", "Yala", 2026)
    values = {metric.label: metric.value for metric in at.metric}

    def number(text):
        return float(text.replace(",", "").replace(" kg/ha", "").replace("+", ""))

    start = number(values["Starting point"])
    drivers = number(values["Net effect of drivers"])
    predicted = number(values["This model's prediction"])
    assert start + drivers == pytest.approx(predicted, abs=1.0)


def test_a_chained_season_says_why_it_cannot_be_explained():
    """Its inputs are forecasts, so there is nothing firm to attribute."""
    at = _district_forecast("Kurunegala", "Maha", 2029)
    assert at.exception == []
    assert "Starting point" not in [metric.label for metric in at.metric]
    assert any("chained forecast" in message.value for message in at.info)


def test_global_drivers_are_shown_and_exclude_the_anchor():
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    headers = [block.value for block in at.markdown if block.value.startswith("#####")]
    assert "##### What drives the forecast" in headers
    assert any("anchor" in block.value for block in at.caption)


def test_a_future_forecast_shows_a_calibrated_interval_not_only_an_accuracy():
    """The point of the interval work: a range, and how often it has held."""
    at = _district_forecast("Kurunegala", "Maha", 2029)
    values = {metric.label: metric.value for metric in at.metric}
    assert "80% interval" in values
    assert "That interval's measured coverage" in values

    low, high = (float(part.replace(",", "").replace(" kg/ha", ""))
                 for part in values["80% interval"].split("–"))
    forecast = float(values["Forecast yield"].replace(",", "").replace(" kg/ha", ""))
    assert low < forecast < high, "the interval must bracket the forecast"


def test_the_accuracy_delta_no_longer_reads_as_a_range():
    """It used to say "+/-390 kg/ha", which covers the truth 59% of the time."""
    at = _district_forecast("Kurunegala", "Maha", 2029)
    delta = next(m.delta for m in at.metric if m.label == "Expected accuracy")
    assert "kg/ha" not in (delta or ""), (
        "the accuracy metric must not carry a +/- figure a reader will take "
        "for an interval")


def test_no_forecast_is_offered_beyond_the_published_horizon():
    """The cap must bind in the interface, not only in the artefact."""
    from src.forecast import PUBLISH_HORIZON

    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    at.selectbox("dis_season").select("Maha").run()
    offered = [int(year) for year in at.selectbox("dis_year").options]
    # Two seasons per year, so the published horizon spans PUBLISH_HORIZON/2
    # years beyond the last published season.
    assert max(offered) <= 2025 + PUBLISH_HORIZON // 2


def test_a_future_forecast_is_labelled_forecast_or_outlook():
    at = _district_forecast("Kurunegala", "Yala", 2026)
    banners = [block.value for block in at.success] + [b.value for b in at.info]
    assert any("Forecast" in text or "Outlook" in text for text in banners)


def test_the_national_error_is_not_one_number_at_every_horizon():
    """It used to print +/-155 kg/ha at every step; at four years it is larger."""
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    at.selectbox("nat_season").select("Maha").run()
    at.selectbox("nat_year").select(2029).run()
    at.button[0].click().run()
    assert at.exception == []
    assert not any("±155 kg/ha" in block.value for block in at.caption)
