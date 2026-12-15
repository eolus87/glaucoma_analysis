"""
Intra-ocular pressure (IOP) / glaucoma analysis driver.

Reads raw home-tonometry measurements (CSV exported from the IOP measurement
app), filters implausible readings per eye, then produces a set of figures and
statistics: time series, combined distribution/box plots per medication
period, weekly heatmaps, daily stats lines, and an interactive
HTML report (weekly explorer + medication-period comparison).

Usage
-----
Run from the repository root:

    uv run python main.py

Settings live in a YAML file (default config/config.yaml; copy
config/config.example.yaml to start). Pick another one with:

    uv run python main.py --config path/to/config.yaml

One work_folder per analysis. The raw export (a .csv in its root: downloaded with
download_fresh_csv, or placed there by hand; if several, the latest is used); outputs go
to graphs/, derived/ and report/ inside it.
"""

# Standard libraries
import argparse
import os

# Custom libraries
from config import find_input_csv, load_config
from preprocessing.preprocessor import (
    load_measurements_from_csv,
    include_week_and_year,
    calculate_weekly_stats,
    filter_last_n_months,
    clean_measurements,
)
from plotting.plotter import (
    IOP_THRESHOLD,
    plot_weekly_heatmap_separate_eyes,
    time_plot_both_eyes,
    plot_iop_distribution_between_dates,
    plot_combined_distribution_boxplot,
    plot_daily_stats_lines_between_dates,
)
from reporting.html_report import build_report


# ----------------------------------------------------------------------
# CONFIG (loaded from YAML; see config/config.example.yaml)
# ----------------------------------------------------------------------
# %%
_parser = argparse.ArgumentParser(description="IOP / glaucoma analysis")
_parser.add_argument("--config", default="config/config.yaml", help="Path to the YAML config file")
cfg = load_config(_parser.parse_known_args()[0].config)

WORK_FOLDER = cfg["work_folder"]
GRAPHS_FOLDER = cfg["graphs_folder"]
DERIVED_FOLDER = cfg["derived_folder"]
REPORT_FOLDER = cfg["report_folder"]
DOWNLOAD_FRESH_CSV = cfg["download_fresh_csv"]


# OS is the left eye, OD the right eye.
IOP_LIMITS = cfg["iop_limits"]

STATS_LINES_PERIODS = cfg["stats_lines_periods"]
DATES_TO_EXCLUDE = cfg["dates_to_exclude"]
annotations_left = cfg["annotations"]["os"]
annotations_right = cfg["annotations"]["od"]
MEDICATION_PERIODS = cfg["medication_periods"]


# ----------------------------------------------------------------------
# DOWNLOAD
# ----------------------------------------------------------------------
# %%
for folder in (WORK_FOLDER, GRAPHS_FOLDER, DERIVED_FOLDER, REPORT_FOLDER):
    os.makedirs(folder, exist_ok=True)

if DOWNLOAD_FRESH_CSV:
    from download_measurements import download_measurements
    download_measurements(cfg["download_file"])

# No .csv in work_folder -> error; several -> the most recently modified one.
INPUT_FILE_PATH = find_input_csv(WORK_FOLDER)
print(f"Analysing {INPUT_FILE_PATH}")


# ----------------------------------------------------------------------
# LOAD AND FILTER
# ----------------------------------------------------------------------
# %%
df_od, df_os = load_measurements_from_csv(INPUT_FILE_PATH)

# Cleaning, applied once so every output below uses the same data:
# plausibility limits per eye (a missing or 0 limit filters nothing), then excluded days.
df_od_filtered, df_os_filtered = clean_measurements(df_od, df_os, IOP_LIMITS, DATES_TO_EXCLUDE)
df_od_filtered.to_csv(os.path.join(DERIVED_FOLDER, "measurements_od_filtered.csv"), index=False)
df_os_filtered.to_csv(os.path.join(DERIVED_FOLDER, "measurements_os_filtered.csv"), index=False)

# Add ISO week / year columns.
df_od_raw = include_week_and_year(df_od_filtered.copy())
df_os_raw = include_week_and_year(df_os_filtered.copy())

# Per-week stats used by the weekly heatmaps, and a "last 2 months" slice.
weekly_stats_od = calculate_weekly_stats(df_od_raw)
weekly_stats_os = calculate_weekly_stats(df_os_raw)
df_od_recent = filter_last_n_months(df_od_raw, n_months=cfg["time_plot_window_months"])
df_os_recent = filter_last_n_months(df_os_raw, n_months=cfg["time_plot_window_months"])


# ----------------------------------------------------------------------
# STATIC FIGURES (PNG)
# ----------------------------------------------------------------------
# %%
time_plot_both_eyes(
    df_od_recent, df_os_recent,
    name=f"time_plot_both_eyes_last_{cfg['time_plot_window_months']}_months", highlight_laying_down=True,
    output_path=GRAPHS_FOLDER,
)

# Per-eye inputs shared by the figures below: (label, readings, weekly stats, y label, annotations).
EYES = [
    ("Right Eye (OD)", df_od_raw, weekly_stats_od, "IOP (mmHg) right eye", annotations_right),
    ("Left Eye (OS)", df_os_raw, weekly_stats_os, "IOP (mmHg) left eye", annotations_left),
]

# Weekly heatmaps: one figure per eye and per year present in the data.
for eye_label, df_eye, weekly_stats, ylabel, annotations in EYES:
    for year in sorted(int(y) for y in df_eye["Year"].unique()):
        plot_weekly_heatmap_separate_eyes(
            df_eye, eye_label, weekly_stats, ylabel, 0, annotations,
            output_path=GRAPHS_FOLDER, year=year,
        )

# Daily stats lines: one figure per eye and per configured [start, end] period.
for start, end in STATS_LINES_PERIODS:
    for eye_label, df_eye, _, _, annotations in EYES:
        plot_daily_stats_lines_between_dates(
            df_eye, eye_label, start, end,
            annotations, save_prefix="", output_path=GRAPHS_FOLDER,
        )

# Distribution, and combined distribution + time-of-day box plot, per left-eye medication period.
for start, end, comment in MEDICATION_PERIODS["OS"]:
    plot_iop_distribution_between_dates(df_os_raw, "Left Eye (OS)", start, end, output_path=GRAPHS_FOLDER, comments=comment)
    plot_combined_distribution_boxplot(df_os_raw, "Left Eye (OS)", start, end, hours_group=2, output_path=GRAPHS_FOLDER, comments=comment)


# ----------------------------------------------------------------------
# INTERACTIVE HTML REPORT
# Weekly explorer (click a week for detail) + medication-period comparison.
# ----------------------------------------------------------------------
# %%
build_report(
    eyes={
        "OD": dict(df=df_od_raw, annotations=annotations_right),
        "OS": dict(df=df_os_raw, annotations=annotations_left),
    },
    periods=MEDICATION_PERIODS,
    threshold=IOP_THRESHOLD,
    output_path=REPORT_FOLDER,
)
