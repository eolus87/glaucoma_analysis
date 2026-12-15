"""Tests for analysis/summaries.py and the shared `describe` statistics, windows, period tables and reading files."""
# Standard libraries
import csv
import io
import json
import re

# Third party libraries
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")  # headless, so the tests also run without a display

# Custom libraries
from definitions import IOP_SECONDARY_THRESHOLD, IOP_THRESHOLD
from preprocessing.preprocessor import describe
from plotting.plotter import plot_distribution_plus_tod_boxplot_between_dates
from analysis.summaries import (
    DAILY_MAX_DAYS,
    READINGS_COLUMNS,
    period_table,
    plan_window,
    readings_files,
    readings_table,
    summary_csv,
    window_totals,
)

DICTIONARIES = {
    "postures": [{"name": "Sitting", "code": "S"}, {"name": "Reclined", "code": "R"}, {"name": "Lying down", "code": "L"}],
    "qualities": [{"code": 0, "name": "Excellent"}, {"code": 1, "name": "Good"}, {"code": 2, "name": "Satisfactory"}],
}


def readings_between(df, start, end):
    return df[(df["Date / Time"] >= start) & (df["Date / Time"] < pd.Timestamp(end) + pd.Timedelta(days=1))]


# ----------------------------------------------------------------------
# describe
# ----------------------------------------------------------------------
def test_describe_matches_an_independent_calculation(cleaned):
    _, left = cleaned
    window = readings_between(left, "2025-03-01", "2025-05-31")
    values = window["IOP"].to_numpy(dtype=float)
    stats = describe(window)
    assert stats["samples"] == len(values)
    assert stats["days"] == len({stamp.date() for stamp in window["Date / Time"]})
    assert stats["mean"] == pytest.approx(values.mean())
    assert stats["median"] == pytest.approx(np.median(values))
    assert stats["std"] == pytest.approx(values.std(ddof=1))
    assert (stats["min"], stats["max"]) == (values.min(), values.max())
    assert stats["q1"] == pytest.approx(np.percentile(values, 25))
    assert stats["q3"] == pytest.approx(np.percentile(values, 75))
    assert stats["iqr"] == pytest.approx(np.percentile(values, 75) - np.percentile(values, 25))
    assert stats["p95"] == pytest.approx(np.percentile(values, 95))
    assert stats["pct_above_18"] == pytest.approx((values > 18).sum() / len(values) * 100)
    assert stats["pct_above_21"] == pytest.approx((values > 21).sum() / len(values) * 100)
    assert stats["low_quality"] == int((window["Quality"].to_numpy() > 0).sum())


def test_describe_uses_the_thresholds_it_is_given(cleaned):
    _, left = cleaned
    stats = describe(readings_between(left, "2025-03-01", "2025-03-31"), thresholds=(12, 15))
    assert "pct_above_12" in stats and "pct_above_15" in stats and "pct_above_21" not in stats


def test_describe_of_nothing_has_zero_counts_and_no_statistics(cleaned):
    stats = describe(cleaned[1].iloc[:0])
    assert (stats["samples"], stats["days"], stats["low_quality"]) == (0, 0, 0)
    assert all(np.isnan(stats[name]) for name in ("mean", "median", "std", "iqr", "p95", "pct_above_21"))


def test_describe_of_one_reading_has_no_standard_deviation(cleaned):
    stats = describe(cleaned[1].iloc[:1])
    assert stats["samples"] == 1 and np.isnan(stats["std"]) and stats["iqr"] == 0


def test_the_legend_of_the_distribution_figure_prints_exactly_these_numbers(cleaned, tmp_path, monkeypatch):
    _, left = cleaned
    captured = []
    real_close = plt.close
    monkeypatch.setattr(plt, "close", lambda fig=None: (captured.append(fig), real_close(fig)))
    end_of_day = pd.Timestamp("2025-06-01 23:59:59.999999")          # the plotter reads a plain date as midnight
    plot_distribution_plus_tod_boxplot_between_dates(left, "Left Eye (OS)", "2025-03-01", end_of_day, output_path=str(tmp_path))
    stats = describe(readings_between(left, "2025-03-01", "2025-06-01"), (IOP_SECONDARY_THRESHOLD, IOP_THRESHOLD))
    legend = next(text.get_text() for text in captured[0].axes[0].texts if text.get_text().startswith("Samples"))
    assert legend == (f"Samples = {stats['samples']}\nDays    = {stats['days']}\nMean   = {stats['mean']:.1f}\n"
                      f"Median = {stats['median']:.1f}\nStd    = {stats['std']:.1f}\nP95    = {stats['p95']:.1f}\n"
                      f"IQR    = {stats['iqr']:.1f}\n>18    = {stats['pct_above_18']:.1f} %\n>21    = {stats['pct_above_21']:.1f} %")


# ----------------------------------------------------------------------
# the window
# ----------------------------------------------------------------------
def test_up_to_90_days_is_daily_and_more_is_weekly():
    assert DAILY_MAX_DAYS == 90
    assert plan_window("2025-03-01", "2025-05-29")["granularity"] == "day"       # 90 days
    assert plan_window("2025-03-01", "2025-05-30")["granularity"] == "week"      # 91 days
    assert plan_window("2025-03-01", "2025-03-01")["granularity"] == "day"


def test_a_daily_window_covers_whole_days_and_nothing_else():
    window = plan_window("2025-03-05", "2025-03-07")
    assert window["start"] == pd.Timestamp("2025-03-05 00:00:00")
    assert window["end"] == pd.Timestamp("2025-03-07 23:59:59.999999")


def test_a_weekly_window_is_widened_to_monday_through_sunday_but_not_past_the_data():
    window = plan_window("2025-03-05", "2025-08-06")                              # a Wednesday to a Wednesday
    assert window["start"] == pd.Timestamp("2025-03-03") and window["end"].date().isoformat() == "2025-08-10"
    capped = plan_window("2025-03-05", "2025-08-06", last_reading=pd.Timestamp("2025-08-07 10:00"))
    assert capped["end"].date().isoformat() == "2025-08-07"


def test_an_end_before_the_start_is_refused():
    with pytest.raises(ValueError, match="before"):
        plan_window("2025-03-05", "2025-03-04")


# ----------------------------------------------------------------------
# the period table
# ----------------------------------------------------------------------
def test_the_daily_table_has_one_row_per_day_with_readings_and_the_right_statistics(cleaned):
    _, left = cleaned
    window = plan_window("2025-03-01", "2025-04-15")
    table = period_table(left, window)
    assert table["columns"][:3] == ["period", "samples", "days"]
    selected = readings_between(left, "2025-03-01", "2025-04-15")
    days_with_data = sorted({stamp.date().isoformat() for stamp in selected["Date / Time"]})
    assert [row[0] for row in table["rows"]] == days_with_data
    first_day = selected[selected["Date / Time"].dt.date.astype(str) == days_with_data[0]]["IOP"].to_numpy(dtype=float)
    row = dict(zip(table["columns"], table["rows"][0]))
    assert (row["samples"], row["days"]) == (len(first_day), 1)
    assert row["median"] == round(float(np.median(first_day)), 1) and row["max"] == first_day.max()
    assert row["iqr"] == round(float(np.percentile(first_day, 75) - np.percentile(first_day, 25)), 1)


def test_a_day_without_readings_is_left_out_not_shown_as_zero(cleaned):
    _, left = cleaned
    table = period_table(left, plan_window("2025-02-10", "2025-02-18"))        # 2025-02-14 has no readings
    assert "2025-02-14" not in [row[0] for row in table["rows"]] and len(table["rows"]) == 8


def test_the_weekly_table_is_labelled_by_monday_and_its_edge_weeks_are_partial_where_the_data_is(cleaned):
    _, left = cleaned
    window = plan_window("2025-01-01", "2025-06-20", last_reading=left["Date / Time"].max())   # starts on a Wednesday
    table = period_table(left, window)
    periods = [pd.Timestamp(row[0]) for row in table["rows"]]
    assert all(period.weekday() == 0 for period in periods)
    assert periods[0] == pd.Timestamp("2024-12-30")
    inside = window_of_frame(left, window)
    for row in table["rows"]:                                                           # each week, counted independently
        monday = pd.Timestamp(row[0])
        week = inside[(inside["Date / Time"] >= monday) & (inside["Date / Time"] < monday + pd.Timedelta(days=7))]
        assert (row[1], row[2]) == (len(week), week["Date / Time"].dt.date.nunique())
    assert sum(row[1] for row in table["rows"]) == len(inside)
    assert table["rows"][0][2] <= 5 and max(row[2] for row in table["rows"]) == 7       # the first week starts on a Wednesday


def window_of_frame(frame, window):
    return frame[(frame["Date / Time"] >= window["start"]) & (frame["Date / Time"] <= window["end"])]


def test_a_period_row_adds_up_with_the_totals(cleaned):
    _, left = cleaned
    window = plan_window("2025-03-01", "2025-05-15")
    table = period_table(left, window)
    totals = window_totals(left, window)
    assert sum(row[1] for row in table["rows"]) == totals["samples"]
    assert totals["days"] == len(table["rows"])
    assert sum(row[table["columns"].index("low_quality")] for row in table["rows"]) == totals["low_quality"]


def test_statistics_are_rounded_to_one_decimal_like_the_legends(cleaned):
    _, left = cleaned
    window = plan_window("2025-03-01", "2025-03-31")
    table = period_table(left, window)
    unrounded = describe(window_of_frame(left, window))
    assert any(value != round(value, 1) for value in unrounded.values() if isinstance(value, float))   # the data does need rounding
    for value in [cell for row in table["rows"] for cell in row[1:]] + list(window_totals(left, window).values()):
        assert value is None or value == round(value, 1)
    assert window_totals(left, window)["mean"] == round(unrounded["mean"], 1)


def test_statistics_that_do_not_exist_are_null_not_nan(cleaned):
    _, left = cleaned
    one_reading = left.iloc[:1]
    window = plan_window(one_reading["Date / Time"].iloc[0], one_reading["Date / Time"].iloc[0])
    table = period_table(one_reading, window)
    assert dict(zip(table["columns"], table["rows"][0]))["std"] is None
    json.dumps(table)                                                                   # serialisable as is


# ----------------------------------------------------------------------
# the readings and their files
# ----------------------------------------------------------------------
def test_the_readings_table_holds_both_eyes_in_time_order_with_codes(cleaned):
    right, left = cleaned
    window = plan_window("2025-03-01", "2025-03-07")
    table = readings_table(right, left, window)
    assert list(table.columns) == READINGS_COLUMNS
    expected = len(readings_between(right, "2025-03-01", "2025-03-07")) + len(readings_between(left, "2025-03-01", "2025-03-07"))
    assert len(table) == expected
    assert table["date_time"].is_monotonic_increasing
    assert set(table["eye"]) == {"od", "os"} and set(table["posture"]) <= {"S", "R", "L"}
    assert str(table["iop"].dtype) == "Int64" and str(table["quality"].dtype) == "Int64"


def test_a_posture_label_without_a_definition_is_kept_as_received(cleaned):
    right, left = cleaned
    odd = left.copy()
    odd.loc[odd.index[0], "Posture"] = "Hanging"
    window = plan_window(odd["Date / Time"].iloc[0], odd["Date / Time"].iloc[0])
    assert "Hanging" in set(readings_table(right.iloc[:0], odd, window)["posture"])


def test_the_csv_json_and_html_files_carry_the_same_readings(cleaned):
    right, left = cleaned
    window = plan_window("2025-03-01", "2025-03-07")
    table = readings_table(right, left, window)
    files = readings_files(table, window, "2026-12-09", DICTIONARIES)
    assert set(files) == {"readings.csv", "readings.json", "readings.html"}

    rows = list(csv.reader(io.StringIO(files["readings.csv"].decode("utf-8"))))
    assert rows[0] == READINGS_COLUMNS and len(rows) == len(table) + 1
    assert rows[1] == [str(value) for value in table.iloc[0]]

    document = json.loads(files["readings.json"])
    assert document["columns"] == READINGS_COLUMNS and len(document["rows"]) == len(table)
    assert document["rows"][0] == [None if pd.isna(value) else (value.item() if hasattr(value, "item") else value) for value in table.iloc[0]]
    assert document["dictionaries"] == DICTIONARIES and document["data_as_of"] == "2026-12-09"
    assert document["window"] == {"start": "2025-03-01", "end": "2025-03-07"}
    assert set(document["format"]) == set(READINGS_COLUMNS)

    page = files["readings.html"].decode("utf-8")
    assert page.count("<tr") == len(table) + 1 and 'id="readings"' in page
    decoded = {"S": "Sitting", "R": "Reclined", "L": "Lying down"}
    assert ">Excellent<" in page and all(f">{decoded[code]}<" in page for code in set(table["posture"]))   # codes decoded for a person
    assert not re.search(r">[SRL]<", page)


def test_no_identity_column_can_be_in_the_files(cleaned):
    right, left = cleaned
    window = plan_window("2025-03-01", "2025-03-07")
    files = readings_files(readings_table(right, left, window), window, "2026-12-09", DICTIONARIES)
    for content in files.values():
        assert not re.search(rb"Patient|First name|Last name|National|Serial|Comment", content)


def test_the_summary_csv_reads_back_as_the_table(cleaned):
    _, left = cleaned
    table = period_table(left, plan_window("2025-03-01", "2025-03-20"))
    rows = list(csv.reader(io.StringIO(summary_csv(table).decode("utf-8"))))
    assert rows[0] == table["columns"] and len(rows) == len(table["rows"]) + 1
