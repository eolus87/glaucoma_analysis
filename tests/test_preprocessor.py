"""Tests for preprocessing/preprocessor.py: plausibility limits, excluded days and the cleaning step."""
# Standard libraries
import logging

# Third party libraries
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

# Custom libraries
from config import load_config
from preprocessing.preprocessor import (
    align_range_to_weeks,
    clean_measurements,
    drop_days_without_readings,
    exclude_dates,
    filter_iop,
    iso_year_range,
    period_edge_windows,
)
from tests.helpers import (
    CLEANED_READINGS,
    CORRUPTED_DAY,
    CORRUPTED_DAY_READINGS,
    GLITCHES_OUTSIDE_LIMITS,
    PLAUSIBLE_LIMITS,
)

EYES = ["od", "os"]
CORRUPTED_DATE = pd.Timestamp("2025-09-20").date()
NO_LIMITS = {eye: {"min": None, "max": None} for eye in EYES}


def __readings(*iop_values):
    """A tiny hand-made frame of readings, one per day, for exact boundary checks."""
    days = pd.date_range("2025-01-01 12:00", periods=len(iop_values), freq="D")
    return pd.DataFrame({"Date / Time": days, "IOP": [float(v) for v in iop_values]})


def __raw(eye, raw_od, raw_os):
    return {"od": raw_od, "os": raw_os}[eye]


# ----------------------------------------------------------------------
# Plausibility limits (filter_iop): a missing or 0 limit filters nothing
# ----------------------------------------------------------------------
@pytest.mark.parametrize("eye", EYES)
def test_no_limits_filters_nothing(eye, raw_od, raw_os):
    df = __raw(eye, raw_od, raw_os)
    assert_frame_equal(filter_iop(df, None, None), df)


@pytest.mark.parametrize("eye", EYES)
def test_zero_limits_from_config_filter_nothing(eye, write_config, raw_od, raw_os):
    """End to end: a 0 limit in the YAML reaches filter_iop as 'no limit'."""
    zeros = {"min": 0, "max": 0}
    cfg = load_config(write_config(filtering={"od": zeros, "os": zeros}))
    limits = cfg["iop_limits"][eye]
    df = __raw(eye, raw_od, raw_os)
    assert len(filter_iop(df, limits["min"], limits["max"])) == len(df)


@pytest.mark.parametrize("eye", EYES)
def test_limits_remove_exactly_the_glitches(eye, raw_od, raw_os):
    df = __raw(eye, raw_od, raw_os)
    kept = filter_iop(df, PLAUSIBLE_LIMITS["min"], PLAUSIBLE_LIMITS["max"])
    assert len(df) - len(kept) == GLITCHES_OUTSIDE_LIMITS[eye]
    assert kept["IOP"].between(PLAUSIBLE_LIMITS["min"], PLAUSIBLE_LIMITS["max"]).all()
    # nothing plausible was thrown away
    assert len(kept) == df["IOP"].between(PLAUSIBLE_LIMITS["min"], PLAUSIBLE_LIMITS["max"]).sum()


def test_limits_are_inclusive():
    kept = filter_iop(__readings(4, 5, 21, 40, 41), 5, 40)
    assert kept["IOP"].tolist() == [5.0, 21.0, 40.0]


def test_only_a_minimum_leaves_the_top_open():
    assert filter_iop(__readings(2, 5, 90), 5, None)["IOP"].tolist() == [5.0, 90.0]


def test_only_a_maximum_leaves_the_bottom_open():
    assert filter_iop(__readings(0, 20, 90), None, 40)["IOP"].tolist() == [0.0, 20.0]


def test_filter_iop_does_not_modify_its_input():
    df = __readings(1, 20, 99)
    filter_iop(df, 5, 40)
    assert df["IOP"].tolist() == [1.0, 20.0, 99.0]


# ----------------------------------------------------------------------
# Excluded days (exclude_dates)
# ----------------------------------------------------------------------
@pytest.mark.parametrize("eye", EYES)
def test_excluded_day_is_removed_entirely(eye, raw_od, raw_os):
    df = __raw(eye, raw_od, raw_os)
    kept = exclude_dates(df, [CORRUPTED_DAY])
    assert CORRUPTED_DATE not in set(kept["Date / Time"].dt.date)
    assert len(df) - len(kept) == CORRUPTED_DAY_READINGS[eye]


@pytest.mark.parametrize("eye", EYES)
def test_other_days_are_untouched(eye, raw_od, raw_os):
    df = __raw(eye, raw_od, raw_os)
    kept = exclude_dates(df, [CORRUPTED_DAY])
    expected = df[df["Date / Time"].dt.date != CORRUPTED_DATE]
    assert_frame_equal(kept, expected)


def test_several_days_can_be_excluded():
    df = __readings(10, 11, 12, 13)  # Jan 1 .. Jan 4
    kept = exclude_dates(df, ["250102", "250104"])
    assert kept["IOP"].tolist() == [10.0, 12.0]


def test_no_excluded_days_filters_nothing(raw_od):
    assert_frame_equal(exclude_dates(raw_od, []), raw_od)


def test_exclusion_covers_the_whole_day_including_late_readings():
    df = pd.DataFrame({"Date / Time": pd.to_datetime(["2025-09-20 00:00", "2025-09-20 23:59", "2025-09-21 00:00"]),
                       "IOP": [10.0, 11.0, 12.0]})
    assert exclude_dates(df, ["250920"])["IOP"].tolist() == [12.0]


# ----------------------------------------------------------------------
# clean_measurements: one cleaning step, used by every output
# ----------------------------------------------------------------------
@pytest.mark.parametrize("eye, position", [("od", 0), ("os", 1)])
def test_cleaning_applies_limits_and_excluded_day(eye, position, cleaned):
    df = cleaned[position]
    assert len(df) == CLEANED_READINGS[eye]
    assert df["IOP"].between(PLAUSIBLE_LIMITS["min"], PLAUSIBLE_LIMITS["max"]).all()
    assert CORRUPTED_DATE not in set(df["Date / Time"].dt.date)


def test_cleaning_without_limits_still_excludes_days(raw_od, raw_os):
    df_od, df_os = clean_measurements(raw_od, raw_os, NO_LIMITS, [CORRUPTED_DAY])
    assert len(df_od) == len(raw_od) - CORRUPTED_DAY_READINGS["od"]
    assert len(df_os) == len(raw_os) - CORRUPTED_DAY_READINGS["os"]


def test_cleaning_without_excluded_days_still_applies_limits(raw_od, raw_os):
    limits = {eye: dict(PLAUSIBLE_LIMITS) for eye in EYES}
    df_od, df_os = clean_measurements(raw_od, raw_os, limits, [])
    assert len(raw_od) - len(df_od) == GLITCHES_OUTSIDE_LIMITS["od"]
    assert len(raw_os) - len(df_os) == GLITCHES_OUTSIDE_LIMITS["os"]


def test_each_eye_is_cleaned_with_its_own_limits(raw_od, raw_os):
    only_od_capped = {"od": {"min": None, "max": 12}, "os": {"min": None, "max": None}}
    df_od, df_os = clean_measurements(raw_od, raw_os, only_od_capped, [])
    assert df_od["IOP"].max() <= 12 and len(df_od) < len(raw_od)
    assert len(df_os) == len(raw_os)                          # the left eye's limits are open
    only_os_capped = {"od": {"min": None, "max": None}, "os": {"min": None, "max": 12}}
    df_od, df_os = clean_measurements(raw_od, raw_os, only_os_capped, [])
    assert len(df_od) == len(raw_od)
    assert df_os["IOP"].max() <= 12 and len(df_os) < len(raw_os)


def test_cleaning_does_not_modify_the_raw_data(raw_od, raw_os):
    before = (len(raw_od), len(raw_os))
    limits = {eye: dict(PLAUSIBLE_LIMITS) for eye in EYES}
    clean_measurements(raw_od, raw_os, limits, [CORRUPTED_DAY])
    assert (len(raw_od), len(raw_os)) == before


# ----------------------------------------------------------------------
# drop_days_without_readings: the grid must not invent days
# ----------------------------------------------------------------------
def test_grid_rows_on_days_without_readings_are_dropped():
    readings = pd.DataFrame({"Date / Time": pd.to_datetime(["2025-01-01 08:00", "2025-01-03 09:00"]), "IOP": [10.0, 12.0]})
    grid = pd.DataFrame({"Date / Time": pd.date_range("2025-01-01", "2025-01-03 23:40", freq="20min"), "IOP": 11.0})
    kept = drop_days_without_readings(grid, readings)
    assert set(kept["Date / Time"].dt.strftime("%Y-%m-%d")) == {"2025-01-01", "2025-01-03"}


# ----------------------------------------------------------------------
# align_range_to_weeks: whole ISO weeks, never past the data
# ----------------------------------------------------------------------
END_OF_DAY = pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
DATA_ENDS = "2026-12-09 17:52:06"  # a Wednesday


@pytest.mark.parametrize("start, end, last_reading, expected_start, expected_last_day", [
    pytest.param("2025-03-05", "2025-05-28", "2026-06-30", "2025-03-03", "2025-06-01", id="wednesday_to_wednesday"),
    pytest.param("2025-03-03", "2025-06-01", "2026-06-30", "2025-03-03", "2025-06-01", id="already_monday_to_sunday"),
    pytest.param("2025-03-09", "2025-03-09", "2026-06-30", "2025-03-03", "2025-03-09", id="sunday_belongs_to_its_own_week"),
    pytest.param("2025-03-03", "2025-03-10", "2026-06-30", "2025-03-03", "2025-03-16", id="monday_end_runs_to_that_sunday"),
    pytest.param("2026-01-01", "2026-01-07", "2026-06-30", "2025-12-29", "2026-01-11", id="across_the_new_year"),
    pytest.param("2026-11-02", "2026-12-09", DATA_ENDS, "2026-11-02", "2026-12-09", id="last_week_stops_at_the_data"),
    pytest.param("2026-11-02", "2027-03-01", DATA_ENDS, "2026-11-02", "2026-12-09", id="end_after_the_data_is_capped"),
])
def test_range_is_widened_to_whole_weeks(start, end, last_reading, expected_start, expected_last_day):
    aligned_start, aligned_end = align_range_to_weeks(start, end, pd.Timestamp(last_reading))
    assert aligned_start == pd.Timestamp(expected_start)
    assert aligned_end == pd.Timestamp(expected_last_day) + END_OF_DAY


@pytest.mark.parametrize("last_reading", [None, pd.NaT])
def test_without_data_the_end_is_not_capped(last_reading):
    _, aligned_end = align_range_to_weeks("2026-11-02", "2027-03-01", last_reading)
    assert aligned_end == pd.Timestamp("2027-03-07") + END_OF_DAY


def test_data_ending_before_the_start_week_gives_an_empty_range():
    aligned_start, aligned_end = align_range_to_weeks("2026-12-14", "2026-12-20", pd.Timestamp(DATA_ENDS))
    assert aligned_end < aligned_start


# ----------------------------------------------------------------------
# iso_year_range: whole ISO weeks, so no week is shared between two years
# ----------------------------------------------------------------------
@pytest.mark.parametrize("year, first_day, last_day, weeks", [
    pytest.param(2025, "2024-12-30", "2025-12-28", 52, id="starts_in_the_previous_calendar_year"),
    pytest.param(2026, "2025-12-29", "2027-01-03", 53, id="a_53_week_year_ends_in_the_next_one"),
    pytest.param(2024, "2024-01-01", "2024-12-29", 52, id="starts_on_a_monday"),
])
def test_iso_year_runs_from_monday_of_week_1_to_sunday_of_the_last_week(year, first_day, last_day, weeks):
    first, last = iso_year_range(year)
    assert (first, last) == (pd.Timestamp(first_day), pd.Timestamp(last_day))
    assert first.weekday() == 0 and last.weekday() == 6
    assert ((last - first).days + 1) // 7 == weeks


def test_consecutive_iso_years_do_not_share_or_skip_a_day():
    _, last = iso_year_range(2025)
    first_next, _ = iso_year_range(2026)
    assert first_next - last == pd.Timedelta(days=1)


# ----------------------------------------------------------------------
# period_edge_windows: first and last months of a period, or the whole period when it is short
# ----------------------------------------------------------------------
def test_a_long_period_gives_its_first_and_last_two_months():
    windows = period_edge_windows("2025-04-01", "2025-12-01")
    assert windows == [
        ("first 2 months", pd.Timestamp("2025-04-01"), pd.Timestamp("2025-06-01")),
        ("last 2 months", pd.Timestamp("2025-10-01"), pd.Timestamp("2025-12-01")),
    ]


def test_a_period_of_exactly_twice_the_window_gives_two_adjacent_windows():
    names = [name for name, _, _ in period_edge_windows("2025-04-01", "2025-08-01")]
    assert names == ["first 2 months", "last 2 months"]


def test_a_period_shorter_than_twice_the_window_is_plotted_once_whole():
    assert period_edge_windows("2025-01-01", "2025-04-01") == [
        ("whole period", pd.Timestamp("2025-01-01"), pd.Timestamp("2025-04-01"))]


def test_the_window_length_can_be_changed():
    windows = period_edge_windows("2025-01-01", "2025-12-01", months=1)
    assert [(name, start, end) for name, start, end in windows] == [
        ("first 1 months", pd.Timestamp("2025-01-01"), pd.Timestamp("2025-02-01")),
        ("last 1 months", pd.Timestamp("2025-11-01"), pd.Timestamp("2025-12-01")),
    ]


# ----------------------------------------------------------------------
# Reporting goes through logging, never stdout (a server must be able to route it)
# ----------------------------------------------------------------------
def test_cleaning_reports_what_it_removed_through_logging_only(raw_od, raw_os, caplog, capsys):
    limits = {eye: dict(PLAUSIBLE_LIMITS) for eye in EYES}
    with caplog.at_level(logging.INFO, logger="preprocessing.preprocessor"):
        clean_measurements(raw_od, raw_os, limits, [CORRUPTED_DAY])

    messages = [record.getMessage() for record in caplog.records]
    for eye in ("OD", "OS"):
        glitches = GLITCHES_OUTSIDE_LIMITS[eye.lower()]
        assert f"{eye}: removed {glitches} readings outside [5, 40] mmHg" in messages
        assert any(m.startswith(f"{eye}: removed ") and f"excluded dates ['{CORRUPTED_DAY}']" in m for m in messages)
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""


def test_cleaning_that_removes_nothing_logs_nothing(raw_od, raw_os, caplog):
    with caplog.at_level(logging.DEBUG, logger="preprocessing.preprocessor"):
        clean_measurements(raw_od, raw_os, NO_LIMITS, [])
    assert caplog.records == []
