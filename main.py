"""
Intra-ocular pressure (IOP) / glaucoma analysis driver, for running on your own computer.

Reads raw home-tonometry measurements (CSV exported from the IOP measurement
app), filters implausible readings per eye, then writes these figures:

  1. The full history as weekly box plots, one figure per eye and ISO year.
  2. For every medication period (washouts excluded), the first and the last
     analysis.period_edge_months months as a histogram + time-of-day box plot, for
     comparison. A period too short for both windows is plotted once, whole.
  3. The most recent analysis.recent_months months: IOP over time for both eyes, and
     daily stats lines and daily box plots per eye.

It also writes an interactive HTML report (weekly explorer + medication-period comparison).

Usage
-----
Run from the repository root:

    uv run python main.py

Settings live in a YAML file (default config/config.yaml; copy
config/config.example.yaml to start). Pick another one with:

    uv run python main.py --config path/to/config.yaml

One local.work_folder per analysis. The raw export (a .csv in its root: downloaded with
local.download_fresh_csv, or placed there by hand; if several, the latest is used); outputs go
to graphs/, derived/ and report/ inside it.
"""

# Standard libraries
import argparse
import os

# Third party libraries
import pandas as pd

# Custom libraries
from config import find_input_csv, load_config
from preprocessing.preprocessor import (
    load_measurements_from_csv,
    include_week_and_year,
    clean_measurements,
    iso_year_range,
    period_edge_windows,
)
from plotting.plotter import (
    IOP_THRESHOLD,
    plot_iop_vs_time_both_eyes_raw_between_dates,
    plot_weekly_box_plots_between_dates,
    plot_distribution_plus_tod_boxplot_between_dates,
    plot_daily_stats_lines_between_dates,
    plot_daily_box_plots_between_dates,
)
from reporting.html_report import build_report


# ----------------------------------------------------------------------
# CONFIG (loaded from YAML; see config/config.example.yaml)
# ----------------------------------------------------------------------
# %%
_parser = argparse.ArgumentParser(description="IOP / glaucoma analysis")
_parser.add_argument("--config", default="config/config.yaml", help="Path to the YAML config file")
cfg = load_config(_parser.parse_known_args()[0].config, require_local=True)

LOCAL = cfg["local"]
WORK_FOLDER = LOCAL["work_folder"]
GRAPHS_FOLDER = LOCAL["graphs_folder"]
DERIVED_FOLDER = LOCAL["derived_folder"]
REPORT_FOLDER = LOCAL["report_folder"]
DOWNLOAD_FRESH_CSV = LOCAL["download_fresh_csv"]

# Months of data in the figures: the most recent ones, and the first / last of each medication period.
RECENT_MONTHS = cfg["analysis"]["recent_months"]
PERIOD_EDGE_MONTHS = cfg["analysis"]["period_edge_months"]

# OD is the right eye, OS the left eye.
IOP_LIMITS = cfg["iop_limits"]
DISPLAY_LIMITS = cfg["display_limits"]   # y-axis range of the figures; filters nothing
DATES_TO_EXCLUDE = cfg["dates_to_exclude"]
ANNOTATIONS = cfg["annotations"]
MEDICATION_PERIODS = cfg["medication_periods"]


# ----------------------------------------------------------------------
# DOWNLOAD
# ----------------------------------------------------------------------
# %%
for folder in (WORK_FOLDER, GRAPHS_FOLDER, DERIVED_FOLDER, REPORT_FOLDER):
    os.makedirs(folder, exist_ok=True)

if DOWNLOAD_FRESH_CSV:
    from download_measurements import download_measurements
    download_measurements(LOCAL["download_file"])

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

# Per-eye inputs shared by the figures below:
# (label, readings, annotations, medication periods, display limits).
EYES = [
    ("Right Eye (OD)", df_od_raw, ANNOTATIONS["od"], MEDICATION_PERIODS["OD"], DISPLAY_LIMITS["od"]),
    ("Left Eye (OS)", df_os_raw, ANNOTATIONS["os"], MEDICATION_PERIODS["OS"], DISPLAY_LIMITS["os"]),
]


# ----------------------------------------------------------------------
# 1. FULL HISTORY: weekly box plots, one figure per eye and ISO year
# ----------------------------------------------------------------------
# %%
for eye_label, df_eye, annotations, _, limits in EYES:
    for year in sorted(int(y) for y in df_eye["Year"].unique()):
        year_start, year_end = iso_year_range(year)
        plot_weekly_box_plots_between_dates(
            df_eye, eye_label, year_start, year_end,
            annotations, output_path=GRAPHS_FOLDER, y_limits=limits,
        )


# ----------------------------------------------------------------------
# 2. MEDICATION PERIODS: first and last months side by side (washouts skipped)
# ----------------------------------------------------------------------
# %%
for eye_label, df_eye, _, periods, limits in EYES:
    for start, end, label, washout in periods:
        if washout:
            continue
        for window, window_start, window_end in period_edge_windows(start, end, PERIOD_EDGE_MONTHS):
            plot_distribution_plus_tod_boxplot_between_dates(
                df_eye, eye_label, window_start, window_end,
                hours_group=2, output_path=GRAPHS_FOLDER, comments=f"{label} {window}", y_limits=limits,
            )


# ----------------------------------------------------------------------
# 3. MOST RECENT MONTHS
# ----------------------------------------------------------------------
# %%
last_reading = max(df_od_raw["Date / Time"].max(), df_os_raw["Date / Time"].max())
recent_start = last_reading - pd.DateOffset(months=RECENT_MONTHS)

plot_iop_vs_time_both_eyes_raw_between_dates(
    df_od_raw, df_os_raw, recent_start, last_reading,
    highlight_laying_down=True, output_path=GRAPHS_FOLDER,
    y_limits_od=DISPLAY_LIMITS["od"], y_limits_os=DISPLAY_LIMITS["os"],
)
for eye_label, df_eye, annotations, _, limits in EYES:
    plot_daily_stats_lines_between_dates(
        df_eye, eye_label, recent_start, last_reading,
        annotations, save_prefix="", output_path=GRAPHS_FOLDER, y_limits=limits,
    )
    plot_daily_box_plots_between_dates(
        df_eye, eye_label, recent_start, last_reading,
        annotations, save_prefix="", output_path=GRAPHS_FOLDER, y_limits=limits,
    )


# ----------------------------------------------------------------------
# INTERACTIVE HTML REPORT
# Weekly explorer (click a week for detail) + medication-period comparison.
# ----------------------------------------------------------------------
# %%
build_report(
    eyes={
        "OD": dict(df=df_od_raw, annotations=ANNOTATIONS["od"]),
        "OS": dict(df=df_os_raw, annotations=ANNOTATIONS["os"]),
    },
    periods=MEDICATION_PERIODS,
    threshold=IOP_THRESHOLD,
    output_path=REPORT_FOLDER,
)
