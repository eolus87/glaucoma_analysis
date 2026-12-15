"""Tests for reporting/html_report.py: the report grid, excluded days and the 'today' boundary."""
# Standard libraries
from datetime import date

# Third party libraries
import pandas as pd
import pytest

# Custom libraries
from config import load_config
from preprocessing.preprocessor import include_week_and_year, resample_dataframe
from reporting.html_report import (
    GRID_STEP,
    __build_grid,
    __grid_payload,
    __period_payload,
    __period_slice,
    __weekly_payload,
)
from tests.helpers import DAYS_WITHOUT_READINGS, LAST_READING_DAY

CORRUPTED_ISO = "2025-09-20"
EYES = [("od", 0), ("os", 1)]


def __grid_days(grid):
    return set(grid["Date / Time"].dt.strftime("%Y-%m-%d"))


def __with_weeks(df):
    return include_week_and_year(df.copy())


# ----------------------------------------------------------------------
# Report grid: no invented values for days without readings
# ----------------------------------------------------------------------
@pytest.mark.parametrize("eye, position", EYES)
def test_grid_has_no_rows_on_days_without_readings(eye, position, cleaned):
    grid = __build_grid(cleaned[position])
    assert __grid_days(grid).isdisjoint(DAYS_WITHOUT_READINGS)


@pytest.mark.parametrize("eye, position", EYES)
def test_grid_has_no_rows_on_the_excluded_day(eye, position, cleaned):
    assert CORRUPTED_ISO not in __grid_days(__build_grid(cleaned[position]))


@pytest.mark.parametrize("eye, position", EYES)
def test_every_grid_day_has_a_real_reading(eye, position, cleaned):
    df = cleaned[position]
    reading_days = set(df["Date / Time"].dt.strftime("%Y-%m-%d"))
    assert __grid_days(__build_grid(df)) == reading_days


@pytest.mark.parametrize("eye, position", EYES)
def test_grid_has_no_missing_values_on_days_it_keeps(eye, position, cleaned):
    assert not __build_grid(cleaned[position])["IOP"].isna().any()


def test_the_raw_resample_does_invent_days_which_is_what_the_grid_guards_against(cleaned):
    """Documents the bug: interpolation alone fills the gap days, so the grid must drop them."""
    interpolated = resample_dataframe(cleaned[0], GRID_STEP, GRID_STEP, True)
    invented = __grid_days(interpolated) & (set(DAYS_WITHOUT_READINGS) | {CORRUPTED_ISO})
    assert invented == set(DAYS_WITHOUT_READINGS) | {CORRUPTED_ISO}


# ----------------------------------------------------------------------
# Excluded days are applied to every output built from the cleaned data
# ----------------------------------------------------------------------
@pytest.mark.parametrize("eye, position", EYES)
def test_excluded_day_is_absent_from_every_report_payload(eye, position, cleaned):
    df = cleaned[position]
    weekly = __weekly_payload(__with_weeks(df), [])
    grid = __grid_payload(__build_grid(df), 20)
    september = __period_payload(df, [("2025-09-01", "2025-10-01", "September")])[0]

    assert all(CORRUPTED_ISO not in week["days"] for week in weekly["weeks"].values())
    assert all(CORRUPTED_ISO not in days for days in grid.values())
    in_september = df[(df["Date / Time"] >= "2025-09-01") & (df["Date / Time"] <= "2025-10-01")]
    assert len(september["iop"]) == len(in_september)


def test_period_payload_counts_the_days_with_readings(cleaned):
    od = cleaned[0]
    payload = __period_payload(od, [("2025-09-01", "2025-10-01", "September")])[0]
    in_september = od[(od["Date / Time"] >= "2025-09-01") & (od["Date / Time"] <= "2025-10-01")]
    # Independent of the code under test: the distinct calendar dates among the readings.
    assert payload["days"] == len({str(t)[:10] for t in in_september["Date / Time"]})
    assert 0 < payload["days"] < len(payload["iop"])   # several readings a day, so days differ from samples


def test_period_payload_without_readings_has_zero_days(cleaned):
    payload = __period_payload(cleaned[0], [("2020-01-01", "2020-02-01", "Empty")])[0]
    assert payload["days"] == 0 and payload["iop"] == []


def test_without_cleaning_the_excluded_day_would_be_in_the_payload(raw_od):
    """Sensitivity check: the assertion above only means something if the raw data has the day."""
    weekly = __weekly_payload(__with_weeks(raw_od), [])
    assert any(CORRUPTED_ISO in week["days"] for week in weekly["weeks"].values())


# ----------------------------------------------------------------------
# The 'today' boundary: today's readings are kept
# ----------------------------------------------------------------------
@pytest.fixture
def last_day_period_end(write_config):
    """The period end that `today` resolves to when today is the last day of the export."""
    period = {"start": LAST_READING_DAY, "end": "today", "label": "last day"}
    cfg = load_config(write_config(medication_periods={"od": [period], "os": []}),
                      today=date.fromisoformat(LAST_READING_DAY))
    return cfg["medication_periods"]["OD"][0][1]


@pytest.mark.parametrize("eye, position", EYES)
def test_todays_readings_are_kept_when_a_period_ends_today(eye, position, cleaned, last_day_period_end):
    df = cleaned[position]
    expected = df[df["Date / Time"].dt.strftime("%Y-%m-%d") == LAST_READING_DAY]
    kept = __period_slice(df, LAST_READING_DAY, last_day_period_end)
    assert len(expected) > 0
    assert len(kept) == len(expected)
    assert kept["Date / Time"].max() == df["Date / Time"].max()  # the late-evening reading survives


def test_ending_a_period_on_todays_date_drops_todays_readings(cleaned):
    """Documents the pitfall the 'today' keyword exists for: dates compare at midnight."""
    assert len(__period_slice(cleaned[0], LAST_READING_DAY, LAST_READING_DAY)) == 0


def test_a_period_covers_its_start_day_but_not_the_day_of_its_midnight_end(cleaned):
    df = cleaned[0]
    kept = __period_slice(df, "2025-03-01", "2025-03-03")  # the end is midnight, i.e. the START of Mar 3
    days = set(kept["Date / Time"].dt.strftime("%Y-%m-%d"))
    assert days == {"2025-03-01", "2025-03-02"}
