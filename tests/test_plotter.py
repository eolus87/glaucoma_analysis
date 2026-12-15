"""Tests for plotting/plotter.py: figures are written, empty windows write nothing, one box per day/week."""
# Standard libraries
import glob
import os

# Third party libraries
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import pytest

matplotlib.use("Agg")  # headless, so the tests also run without a display

# Custom libraries
from plotting.plotter import (
    __day_labels,
    __week_labels,
    plot_distribution_plus_tod_boxplot_between_dates,
    plot_daily_box_plots_between_dates,
    plot_daily_stats_lines_between_dates,
    plot_iop_vs_time_both_eyes_raw_between_dates,
    plot_weekly_box_plots_between_dates,
)
from tests.helpers import LAST_READING_DAY

OS = "Left Eye (OS)"
START, END = "2025-03-01", "2025-06-01"          # inside the synthetic data
NO_DATA_START, NO_DATA_END = "2020-01-01", "2020-02-01"
ANNOTATION = ("250401", "Drug A +")               # 2025-04-01, inside START..END

# (figure, how to draw it, file pattern it writes). Each takes (od, os, start, end, output_path).
FIGURES = [
    pytest.param(
        lambda od, os_, start, end, out: plot_iop_vs_time_both_eyes_raw_between_dates(
            od, os_, start, end, highlight_laying_down=True, output_path=out),
        "iop_vs_time_both_eyes_raw_*.png", id="iop_vs_time_both_eyes_raw"),
    pytest.param(
        lambda od, os_, start, end, out: plot_daily_stats_lines_between_dates(
            os_, OS, start, end, output_path=out),
        "daily_stats_lines_*.png", id="daily_stats_lines"),
    pytest.param(
        lambda od, os_, start, end, out: plot_daily_box_plots_between_dates(
            os_, OS, start, end, output_path=out),
        "daily_box_plot_*.png", id="daily_box_plots"),
    pytest.param(
        lambda od, os_, start, end, out: plot_weekly_box_plots_between_dates(
            os_, OS, start, end, output_path=out),
        "weekly_box_plot_*.png", id="weekly_box_plots"),
    pytest.param(
        lambda od, os_, start, end, out: plot_distribution_plus_tod_boxplot_between_dates(
            os_, OS, start, end, output_path=out),
        "combined_dist_box_*.png", id="distribution_plus_tod_boxplot"),
]


@pytest.mark.parametrize("draw, pattern", FIGURES)
def test_figure_is_written(cleaned, tmp_path, draw, pattern):
    od, os_ = cleaned
    draw(od, os_, START, END, str(tmp_path))
    written = glob.glob(str(tmp_path / pattern))
    assert len(written) == 1
    assert os.path.getsize(written[0]) > 0


@pytest.mark.parametrize("draw, pattern", FIGURES)
def test_window_without_readings_writes_nothing(cleaned, tmp_path, draw, pattern):
    od, os_ = cleaned
    draw(od, os_, NO_DATA_START, NO_DATA_END, str(tmp_path))
    assert os.listdir(tmp_path) == []


def test_iop_vs_time_keeps_only_the_requested_window(cleaned, tmp_path, monkeypatch):
    od, os_ = cleaned
    figures = __capture_figures(monkeypatch)
    plot_iop_vs_time_both_eyes_raw_between_dates(od, os_, START, END, output_path=str(tmp_path))
    for line in figures[0].axes[0].lines[:2]:  # the OD and OS curves are drawn first
        times = pd.to_datetime(pd.Series(line.get_xdata(orig=True)))
        assert len(times) > 0
        assert times.min() >= pd.Timestamp(START) and times.max() <= pd.Timestamp(END)


@pytest.mark.parametrize("draw_box_plot, expected_labels, whole_weeks", [
    pytest.param(plot_daily_box_plots_between_dates, lambda ts: ts.dt.strftime("%y%m%d"), False, id="daily"),
    # Independent of the code under test: %G / %V are the ISO year and week.
    pytest.param(plot_weekly_box_plots_between_dates,
                 lambda ts: ts.dt.strftime("%G").str[2:] + "-W" + ts.dt.strftime("%V"), True, id="weekly"),
])
def test_one_box_per_period_with_readings(cleaned, tmp_path, monkeypatch, draw_box_plot, expected_labels, whole_weeks):
    _, os_ = cleaned
    figures = __capture_figures(monkeypatch)
    draw_box_plot(os_, OS, START, END, output_path=str(tmp_path))

    window_start, window_end = pd.Timestamp(START), pd.Timestamp(END)
    if whole_weeks:  # Monday of the start week .. end of the Sunday of the end week (pandas weeks end on Sunday)
        window_start, window_end = window_start.to_period("W").start_time, window_end.to_period("W").end_time
    in_window = os_[(os_["Date / Time"] >= window_start) & (os_["Date / Time"] <= window_end)]
    expected = sorted(expected_labels(in_window["Date / Time"]).unique())
    drawn = [tick.get_text() for tick in figures[0].axes[0].get_xticklabels()]
    assert drawn == expected


def test_weekly_box_plot_runs_from_monday_to_sunday(cleaned, tmp_path):
    _, os_ = cleaned
    plot_weekly_box_plots_between_dates(os_, OS, "2025-03-05", "2025-05-28", output_path=str(tmp_path))  # Wed to Wed
    assert os.listdir(tmp_path) == ["weekly_box_plot_left_eye_(os)_20250303_to_20250601.png"]


def test_weekly_box_plot_stops_at_the_last_day_with_data(cleaned, tmp_path):
    _, os_ = cleaned
    plot_weekly_box_plots_between_dates(os_, OS, "2026-06-01", "2026-12-31", output_path=str(tmp_path))
    last_day = LAST_READING_DAY.replace("-", "")
    assert os.listdir(tmp_path) == [f"weekly_box_plot_left_eye_(os)_20260601_to_{last_day}.png"]


def test_weekly_annotation_is_drawn_at_the_week_containing_its_date(cleaned, tmp_path, monkeypatch):
    _, os_ = cleaned
    figures = __capture_figures(monkeypatch)
    plot_weekly_box_plots_between_dates(os_, OS, START, END, annotations=[ANNOTATION], output_path=str(tmp_path))

    ax = figures[0].axes[0]
    drawn = [tick.get_text() for tick in ax.get_xticklabels()]
    week_of_annotation = pd.Timestamp("2025-04-01").strftime("%G-W%V")[2:]
    assert [(text.get_text(), text.get_position()[0]) for text in ax.texts] == [
        (ANNOTATION[1], drawn.index(week_of_annotation))
    ]


def test_week_labels_use_the_iso_year():
    days = pd.Series(pd.to_datetime(["2025-01-01", "2025-12-29", "2026-01-05"]))
    # 2025-12-29 is a Monday: ISO week 1 of 2026 although the calendar year is still 2025.
    assert __week_labels(days).tolist() == ["25-W01", "26-W01", "26-W02"]


def test_day_labels_are_yymmdd():
    assert __day_labels(pd.Series(pd.to_datetime(["2025-04-01"]))).tolist() == ["250401"]


def __capture_figures(monkeypatch):
    """Collect every figure the plotter closes, so a test can inspect what was drawn."""
    figures = []
    real_close = plt.close

    def __close(fig=None):
        figures.append(fig)
        real_close(fig)

    monkeypatch.setattr(plt, "close", __close)
    return figures
