"""Tests for plotting/plotter.py: figures are written, empty windows write nothing, one box per day/week."""
# Standard libraries
import glob
import logging
import os

# Third party libraries
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import pytest
from matplotlib.colors import to_rgba

matplotlib.use("Agg")  # headless, so the tests also run without a display

# Custom libraries
from definitions import PLOTTED_POSTURES
from plotting.plotter import (
    __day_labels,
    __union_limits,
    __week_labels,
    __y_range,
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
DAY_AFTER_END = pd.Timestamp(END) + pd.Timedelta(days=1)   # the end date covers its whole day
ANNOTATION = ("250401", "Drug A +")               # 2025-04-01, inside START..END

# (figure, how to draw it, file pattern it writes). Each takes (od, os, start, end, output_path).
FIGURES = [
    pytest.param(
        lambda od, os_, start, end, out: plot_iop_vs_time_both_eyes_raw_between_dates(
            od, os_, start, end, highlight_postures=True, output_path=out),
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
    returned = draw(od, os_, START, END, str(tmp_path))
    written = glob.glob(str(tmp_path / pattern))
    assert len(written) == 1
    assert os.path.getsize(written[0]) > 0
    assert returned == written[0]   # callers (the analysis workflow) rely on getting the path back


@pytest.mark.parametrize("draw, pattern", FIGURES)
def test_window_without_readings_writes_nothing(cleaned, tmp_path, draw, pattern):
    od, os_ = cleaned
    returned = draw(od, os_, NO_DATA_START, NO_DATA_END, str(tmp_path))
    assert os.listdir(tmp_path) == []
    assert returned is None


def test_iop_vs_time_keeps_only_the_requested_window(cleaned, tmp_path, monkeypatch):
    od, os_ = cleaned
    figures = __capture_figures(monkeypatch)
    plot_iop_vs_time_both_eyes_raw_between_dates(od, os_, START, END, output_path=str(tmp_path))
    for line in figures[0].axes[0].lines[:2]:  # the OD and OS curves are drawn first
        times = pd.to_datetime(pd.Series(line.get_xdata(orig=True)))
        assert len(times) > 0
        assert times.min() >= pd.Timestamp(START) and times.max() < DAY_AFTER_END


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

    window_start, window_end = pd.Timestamp(START), DAY_AFTER_END - pd.Timedelta(nanoseconds=1)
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


# (how to draw it with display limits, indices of the axes that carry the IOP scale, readings it draws).
# Every figure takes (od, os_, start, end, output_path, limits).
LIMITED_FIGURES = [
    pytest.param(
        lambda od, os_, start, end, out, limits: plot_iop_vs_time_both_eyes_raw_between_dates(
            od, os_, start, end, output_path=out, y_limits_od=limits, y_limits_os=limits),
        [0], lambda od, os_: pd.concat([od["IOP"], os_["IOP"]]), id="iop_vs_time_both_eyes_raw"),
    pytest.param(
        lambda od, os_, start, end, out, limits: plot_daily_stats_lines_between_dates(
            os_, OS, start, end, output_path=out, y_limits=limits),
        [0, 2], None, id="daily_stats_lines"),  # median and max panels (not the IQR): they fit daily statistics
    pytest.param(
        lambda od, os_, start, end, out, limits: plot_daily_box_plots_between_dates(
            os_, OS, start, end, output_path=out, y_limits=limits),
        [0], lambda od, os_: os_["IOP"], id="daily_box_plots"),
    pytest.param(
        lambda od, os_, start, end, out, limits: plot_weekly_box_plots_between_dates(
            os_, OS, start, end, output_path=out, y_limits=limits),
        [0], lambda od, os_: os_["IOP"], id="weekly_box_plots"),
    pytest.param(
        lambda od, os_, start, end, out, limits: plot_distribution_plus_tod_boxplot_between_dates(
            os_, OS, start, end, output_path=out, y_limits=limits),
        [0, 1], lambda od, os_: os_["IOP"], id="distribution_plus_tod_boxplot"),
]


@pytest.mark.parametrize("draw, axes_with_iop, readings", LIMITED_FIGURES)
def test_display_limits_set_the_iop_axis(cleaned, tmp_path, monkeypatch, draw, axes_with_iop, readings):
    od, os_ = cleaned
    figures = __capture_figures(monkeypatch)
    draw(od, os_, START, END, str(tmp_path), {"min": 3.0, "max": 33.0})
    for index in axes_with_iop:
        assert figures[0].axes[index].get_ylim() == (3.0, 33.0)


@pytest.mark.parametrize("draw, axes_with_iop, readings", LIMITED_FIGURES)
def test_missing_display_limits_fit_the_readings_and_the_threshold(
        cleaned, tmp_path, monkeypatch, draw, axes_with_iop, readings):
    od, os_ = cleaned
    figures = __capture_figures(monkeypatch)
    draw(od, os_, START, END, str(tmp_path), None)

    in_window = lambda df: df[(df["Date / Time"] >= START) & (df["Date / Time"] < DAY_AFTER_END)]
    drawn = readings(in_window(od), in_window(os_)) if readings else None
    for index in axes_with_iop:
        bottom, top = figures[0].axes[index].get_ylim()
        assert bottom < 21 < top                       # the threshold line is always visible
        if drawn is not None:
            assert bottom <= drawn.min() and top >= drawn.max()


def test_iop_vs_time_marks_reclined_and_lying_down_readings_but_not_sitting_ones(cleaned, tmp_path, monkeypatch):
    od, os_ = cleaned
    figures = __capture_figures(monkeypatch)
    plot_iop_vs_time_both_eyes_raw_between_dates(od, os_, START, END, highlight_postures=True,
                                                 output_path=str(tmp_path))

    in_window = lambda df: df[(df["Date / Time"] >= START) & (df["Date / Time"] < DAY_AFTER_END)]
    expected = {f"{posture} ({eye})": int((in_window(df)["Posture"] == posture).sum())
                for eye, df in (("OD", od), ("OS", os_)) for posture in ("Reclined", "Lying down")}
    assert all(count > 0 for count in expected.values())    # the window really has every posture
    ax = figures[0].axes[0]
    drawn = {c.get_label(): len(c.get_offsets()) for c in ax.collections}
    assert drawn == expected                                  # no dots for Sitting, one set per posture and eye
    assert not [label for label in drawn if "Sitting" in label]
    for collection in ax.collections:                         # styled as the definitions say
        posture = next(p for p in PLOTTED_POSTURES if collection.get_label().startswith(p.name))
        assert tuple(collection.get_facecolor()[0]) == to_rgba(posture.color)
        assert collection.get_sizes()[0] == posture.marker_size


def test_iop_vs_time_draws_no_dots_unless_asked(cleaned, tmp_path, monkeypatch):
    od, os_ = cleaned
    figures = __capture_figures(monkeypatch)
    plot_iop_vs_time_both_eyes_raw_between_dates(od, os_, START, END, output_path=str(tmp_path))
    assert len(figures[0].axes[0].collections) == 0


def test_iop_vs_time_shares_one_axis_spanning_both_eyes_ranges(cleaned, tmp_path, monkeypatch):
    od, os_ = cleaned
    figures = __capture_figures(monkeypatch)
    plot_iop_vs_time_both_eyes_raw_between_dates(
        od, os_, START, END, output_path=str(tmp_path),
        y_limits_od={"min": 5.0, "max": 28.0}, y_limits_os={"min": 8.0, "max": 30.0})
    assert figures[0].axes[0].get_ylim() == (5.0, 30.0)


def test_a_one_sided_display_limit_fits_the_other_side(cleaned, tmp_path, monkeypatch):
    _, os_ = cleaned
    figures = __capture_figures(monkeypatch)
    plot_daily_box_plots_between_dates(os_, OS, START, END, output_path=str(tmp_path),
                                       y_limits={"min": 3.0, "max": None})
    bottom, top = figures[0].axes[0].get_ylim()
    window = os_[(os_["Date / Time"] >= START) & (os_["Date / Time"] < DAY_AFTER_END)]["IOP"]
    assert bottom == 3.0
    assert top >= window.max()


def test_display_limits_hide_readings_but_the_statistics_still_count_them(cleaned, tmp_path, monkeypatch):
    """A display limit is not a filter: the stats box counts every reading of the window."""
    _, os_ = cleaned
    figures = __capture_figures(monkeypatch)
    plot_distribution_plus_tod_boxplot_between_dates(os_, OS, START, END, output_path=str(tmp_path),
                                                     y_limits={"min": 15.0, "max": 16.0})
    window = os_[(os_["Date / Time"] >= START) & (os_["Date / Time"] < DAY_AFTER_END)]
    assert f"Samples = {len(window)}" in __stats_text(figures[0])


def test_distribution_legend_reports_samples_and_days(cleaned, tmp_path, monkeypatch):
    _, os_ = cleaned
    figures = __capture_figures(monkeypatch)
    plot_distribution_plus_tod_boxplot_between_dates(os_, OS, START, END, output_path=str(tmp_path))

    window = os_[(os_["Date / Time"] >= START) & (os_["Date / Time"] < DAY_AFTER_END)]
    days = window["Date / Time"].dt.strftime("%Y-%m-%d").nunique()   # independent of the code under test
    lines = __stats_text(figures[0]).splitlines()
    assert lines[0] == f"Samples = {len(window)}"
    assert lines[1] == f"Days    = {days}"
    assert not any(line.startswith("n ") for line in lines)


def test_an_end_date_without_a_time_covers_the_whole_end_day_in_every_between_dates_figure(cleaned, tmp_path, monkeypatch):
    od, os_ = cleaned
    assert len(os_[os_["Date / Time"].dt.strftime("%Y-%m-%d") == END]) > 1   # the end day has readings to lose
    figures = __capture_figures(monkeypatch)
    plot_iop_vs_time_both_eyes_raw_between_dates(od, os_, START, END, output_path=str(tmp_path))
    plot_daily_stats_lines_between_dates(os_, OS, START, END, output_path=str(tmp_path))
    plot_daily_box_plots_between_dates(os_, OS, START, END, output_path=str(tmp_path))
    plot_distribution_plus_tod_boxplot_between_dates(os_, OS, START, END, output_path=str(tmp_path))
    timeline, stats_lines, boxes, distribution = figures

    last_timeline = max(pd.to_datetime(pd.Series(line.get_xdata(orig=True))).max() for line in timeline.axes[0].lines[:2])
    assert last_timeline.strftime("%Y-%m-%d") == END and last_timeline > pd.Timestamp(END)   # a reading after midnight
    last_stats_day = pd.to_datetime(pd.Series(stats_lines.axes[1].lines[0].get_xdata(orig=True))).max()
    assert last_stats_day.strftime("%Y-%m-%d") == END
    assert boxes.axes[0].get_xticklabels()[-1].get_text() == pd.Timestamp(END).strftime("%y%m%d")
    end_day = os_[os_["Date / Time"].dt.strftime("%Y-%m-%d") == END]
    through_end = os_[(os_["Date / Time"] >= START) & (os_["Date / Time"] < DAY_AFTER_END)]
    before_end = os_[(os_["Date / Time"] >= START) & (os_["Date / Time"] < END)]
    assert len(through_end) - len(before_end) == len(end_day)
    assert f"Samples = {len(through_end)}" in __stats_text(distribution)


def test_an_end_with_a_time_of_day_is_taken_as_given(cleaned, tmp_path, monkeypatch):
    _, os_ = cleaned
    figures = __capture_figures(monkeypatch)
    noon = pd.Timestamp(END) + pd.Timedelta(hours=12)
    plot_distribution_plus_tod_boxplot_between_dates(os_, OS, START, noon, output_path=str(tmp_path))
    window = os_[(os_["Date / Time"] >= START) & (os_["Date / Time"] <= noon)]
    whole_day = os_[(os_["Date / Time"] >= START) & (os_["Date / Time"] < DAY_AFTER_END)]
    assert len(window) < len(whole_day)
    assert f"Samples = {len(window)}" in __stats_text(figures[0])


def test_y_range_fits_the_values_and_the_threshold_with_a_margin():
    assert __y_range([2.0, 40.5], None) == (1, 42)
    assert __y_range([15.0, 16.0], None) == (14, 22)    # the 21 mmHg line must fit
    assert __y_range([25.0, 26.0], {}) == (20, 27)


def test_y_range_keeps_a_configured_bound_even_when_readings_lie_outside_it():
    assert __y_range([2.0, 40.5], {"min": 5.0, "max": 28.0}) == (5.0, 28.0)
    assert __y_range([2.0, 40.5], {"min": 0.0, "max": None}) == (0.0, 42)   # 0 is a real bound


def test_union_limits_cover_both_eyes_and_stay_open_when_either_is_open():
    assert __union_limits({"min": 5, "max": 28}, {"min": 8, "max": 30}) == {"min": 5, "max": 30}
    assert __union_limits({"min": 5, "max": None}, {"min": 8, "max": 30}) == {"min": 5, "max": None}
    assert __union_limits(None, {"min": 8, "max": 30}) == {"min": None, "max": None}


def __stats_text(figure):
    """The statistics box of the distribution figure."""
    return next(text.get_text() for text in figure.axes[0].texts if text.get_text().startswith("Samples"))


def __capture_figures(monkeypatch):
    """Collect every figure the plotter closes, so a test can inspect what was drawn."""
    figures = []
    real_close = plt.close

    def __close(fig=None):
        figures.append(fig)
        real_close(fig)

    monkeypatch.setattr(plt, "close", __close)
    return figures


# ----------------------------------------------------------------------
# Plotting reports through logging, never stdout (a server must be able to route it)
# ----------------------------------------------------------------------
@pytest.mark.parametrize("draw, pattern", FIGURES)
def test_an_empty_window_is_logged_not_printed(cleaned, tmp_path, caplog, capsys, draw, pattern):
    od, os_ = cleaned
    with caplog.at_level(logging.INFO, logger="plotting.plotter"):
        draw(od, os_, NO_DATA_START, NO_DATA_END, str(tmp_path))
    assert [r.getMessage() for r in caplog.records if r.getMessage().startswith("No data")]
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""


@pytest.mark.parametrize("draw, pattern", FIGURES)
def test_drawing_a_figure_prints_nothing(cleaned, tmp_path, capsys, draw, pattern):
    od, os_ = cleaned
    draw(od, os_, START, END, str(tmp_path))
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""


def test_an_annotation_that_cannot_be_drawn_is_a_logged_warning(cleaned, tmp_path, caplog):
    _, os_ = cleaned
    with caplog.at_level(logging.WARNING, logger="plotting.plotter"):
        plot_daily_box_plots_between_dates(os_, OS, START, END, annotations=[("not-a-date", "Broken")],
                                           output_path=str(tmp_path))
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1 and "not-a-date" in warnings[0].getMessage()
    assert len(os.listdir(tmp_path)) == 1    # the figure is still drawn
