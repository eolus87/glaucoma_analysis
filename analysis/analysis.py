"""
The analysis workflow shared by every entry point (main_local.py, and the MCP server).

It takes readings that are already loaded and cleaned, draws the figures and builds the
HTML report. Where the readings come from (a CSV export, a local store) and where the
files go is the caller's business.

    eyes = prepare_eyes(df_od_clean, df_os_clean, cfg)
    written = run_all(eyes, cfg["analysis"], graphs_folder, report_folder)

The readings are DataFrames with the columns 'Date / Time', 'IOP', 'Quality', 'Posture'
and 'Angle', one per eye, as returned by preprocessing.load_measurements_from_csv and
cleaned by preprocessing.clean_measurements.
"""
# Standard libraries
import os
import threading

# Third party libraries
import pandas as pd

# Custom libraries
from preprocessing.preprocessor import include_week_and_year, iso_year_range, period_edge_windows
from plotting.plotter import (
    IOP_THRESHOLD,
    plot_daily_box_plots_between_dates,
    plot_daily_stats_lines_between_dates,
    plot_distribution_plus_tod_boxplot_between_dates,
    plot_iop_vs_time_both_eyes_raw_between_dates,
    plot_weekly_box_plots_between_dates,
)
from reporting.html_report import build_report

EYE_LABELS = {"od": "Right Eye (OD)", "os": "Left Eye (OS)"}

# matplotlib keeps its state in module globals and is not thread-safe, so a server answering
# two requests at once must not draw two figures at once. Every figure is drawn under this lock.
PLOT_LOCK = threading.Lock()


def prepare_eyes(df_od, df_os, cfg):
    """
    The per-eye inputs of every figure: one dict per eye, right eye first, with
        key          'od' / 'os'
        label        'Right Eye (OD)' / 'Left Eye (OS)'
        df           the cleaned readings plus the Week, Year and Week-Year columns
        annotations  [[YYMMDD, label]] drawn on the figures
        periods      [(start, end, label, washout)] medication periods
        limits       {'min', 'max'} display range of the IOP axis

    df_od / df_os must already be cleaned (preprocessing.clean_measurements); `cfg` is the
    result of config.load_config. The frames passed in are not modified.
    """
    frames = {"od": df_od, "os": df_os}
    return [
        {
            "key": key,
            "label": EYE_LABELS[key],
            "df": include_week_and_year(frames[key].copy()),
            "annotations": cfg["annotations"][key],
            "periods": cfg["medication_periods"][key.upper()],
            "limits": cfg["display_limits"][key],
        }
        for key in ("od", "os")
    ]


def plot_full_history(eyes, output_path):
    """Weekly box plots, one figure per eye and ISO year. Returns the paths written."""
    return __run(__jobs_full_history(eyes, output_path))


def plot_period_comparisons(eyes, edge_months, output_path):
    """
    For every medication period that is not a washout, the first and the last `edge_months`
    months as a histogram + time-of-day box plot (the whole period if it is too short for
    both). Returns the paths written.
    """
    return __run(__jobs_period_comparisons(eyes, edge_months, output_path))


def plot_recent(eyes, recent_months, output_path):
    """
    The `recent_months` months before the latest reading: IOP over time for both eyes, and
    the daily stats lines and daily box plots of each eye. Returns the paths written.
    """
    return __run(__jobs_recent(eyes, recent_months, output_path))


def run_all(eyes, analysis, graphs_folder, report_folder, on_progress=None):
    """
    Every figure plus the interactive HTML report.

    - eyes: from prepare_eyes
    - analysis: the 'analysis' section of the config ({'recent_months', 'period_edge_months'})
    - graphs_folder / report_folder: where the PNGs and the report are written; created if missing
    - on_progress: optional on_progress(done, total, message), called after every figure and
      after the report; the total is known before the first figure is drawn

    Returns {'full_history': [paths], 'period_comparisons': [paths], 'recent': [paths],
    'report': path}. A figure whose window has no readings is skipped, so a list can be empty.
    """
    os.makedirs(graphs_folder, exist_ok=True)
    os.makedirs(report_folder, exist_ok=True)
    stages = {
        "full_history": __jobs_full_history(eyes, graphs_folder),
        "period_comparisons": __jobs_period_comparisons(eyes, analysis["period_edge_months"], graphs_folder),
        "recent": __jobs_recent(eyes, analysis["recent_months"], graphs_folder),
    }
    total = sum(len(jobs) for jobs in stages.values()) + 1  # + the report
    done = 0

    written = {}
    for stage, jobs in stages.items():
        written[stage] = []
        for message, draw in jobs:
            path = __draw(draw)
            done += 1
            if path:
                written[stage].append(path)
            if on_progress:
                on_progress(done, total, message)

    written["report"] = build_report(
        eyes={e["key"].upper(): {"df": e["df"], "annotations": e["annotations"]} for e in eyes},
        periods={e["key"].upper(): e["periods"] for e in eyes},
        threshold=IOP_THRESHOLD,
        output_path=report_folder,
    )
    if on_progress:
        on_progress(total, total, "Interactive report")
    return written


def __draw(draw):
    with PLOT_LOCK:
        return draw()


def __run(jobs):
    paths = (__draw(draw) for _, draw in jobs)
    return [path for path in paths if path]


def __jobs_full_history(eyes, output_path):
    jobs = []
    for eye in eyes:
        for year in sorted(int(y) for y in eye["df"]["Year"].unique()):
            year_start, year_end = iso_year_range(year)
            jobs.append((
                f"Weekly box plots {year}, {eye['label']}",
                lambda eye=eye, a=year_start, b=year_end: plot_weekly_box_plots_between_dates(
                    eye["df"], eye["label"], a, b, eye["annotations"],
                    output_path=output_path, y_limits=eye["limits"]),
            ))
    return jobs


def __jobs_period_comparisons(eyes, edge_months, output_path):
    jobs = []
    for eye in eyes:
        for start, end, label, washout in eye["periods"]:
            if washout:
                continue
            for window, window_start, window_end in period_edge_windows(start, end, edge_months):
                jobs.append((
                    f"{label} {window}, {eye['label']}",
                    lambda eye=eye, a=window_start, b=window_end, c=f"{label} {window}":
                        plot_distribution_plus_tod_boxplot_between_dates(
                            eye["df"], eye["label"], a, b, hours_group=2,
                            output_path=output_path, comments=c, y_limits=eye["limits"]),
                ))
    return jobs


def __jobs_recent(eyes, recent_months, output_path):
    last_reading = pd.concat([eye["df"]["Date / Time"] for eye in eyes]).max()  # NaT when there are no readings
    if pd.isna(last_reading):
        return []
    recent_start = last_reading - pd.DateOffset(months=recent_months)
    od, os_ = eyes[0], eyes[1]

    jobs = [(
        "IOP over time, both eyes",
        lambda: plot_iop_vs_time_both_eyes_raw_between_dates(
            od["df"], os_["df"], recent_start, last_reading, highlight_laying_down=True,
            output_path=output_path, y_limits_od=od["limits"], y_limits_os=os_["limits"]),
    )]
    for eye in eyes:
        jobs.append((
            f"Daily stats lines, {eye['label']}",
            lambda eye=eye: plot_daily_stats_lines_between_dates(
                eye["df"], eye["label"], recent_start, last_reading, eye["annotations"],
                save_prefix="", output_path=output_path, y_limits=eye["limits"]),
        ))
        jobs.append((
            f"Daily box plots, {eye['label']}",
            lambda eye=eye: plot_daily_box_plots_between_dates(
                eye["df"], eye["label"], recent_start, last_reading, eye["annotations"],
                save_prefix="", output_path=output_path, y_limits=eye["limits"]),
        ))
    return jobs
