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

    uv run python main_local.py

Settings live in a YAML file (default config/config.yaml; copy
config/config.example.yaml to start). Pick another one with:

    uv run python main_local.py --config path/to/config.yaml

One local.work_folder per analysis. The raw export (a .csv in its root: downloaded with
local.download_fresh_csv, or placed there by hand; if several, the latest is used); outputs go
to graphs/, derived/ and report/ inside it.
"""

# Standard libraries
import argparse
import logging
import os
import sys

# Custom libraries
from analysis import prepare_eyes, run_all
from config import find_input_csv, load_config
from preprocessing.preprocessor import clean_measurements, load_measurements_from_csv


# The libraries log what they do (readings removed, figures skipped, ...); show it on screen.
logging.basicConfig(level=logging.INFO, format="%(message)s")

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


# ----------------------------------------------------------------------
# DOWNLOAD
# ----------------------------------------------------------------------
# %%
for folder in (WORK_FOLDER, GRAPHS_FOLDER, DERIVED_FOLDER, REPORT_FOLDER):
    os.makedirs(folder, exist_ok=True)

if LOCAL["download_fresh_csv"]:
    from download_measurements import DownloadError, download_measurements
    try:
        download_measurements(LOCAL["download_file"])
    except DownloadError as error:
        sys.exit(str(error))

# No .csv in work_folder -> error; several -> the most recently modified one.
INPUT_FILE_PATH = find_input_csv(WORK_FOLDER)
print(f"Analysing {INPUT_FILE_PATH}")


# ----------------------------------------------------------------------
# LOAD AND CLEAN
# ----------------------------------------------------------------------
# %%
df_od, df_os = load_measurements_from_csv(INPUT_FILE_PATH)

# Cleaning, applied once so every output below uses the same data:
# plausibility limits per eye (a missing or 0 limit filters nothing), then excluded days.
df_od_clean, df_os_clean = clean_measurements(df_od, df_os, cfg["iop_limits"], cfg["dates_to_exclude"])
df_od_clean.to_csv(os.path.join(DERIVED_FOLDER, "measurements_od_filtered.csv"), index=False)
df_os_clean.to_csv(os.path.join(DERIVED_FOLDER, "measurements_os_filtered.csv"), index=False)


# ----------------------------------------------------------------------
# FIGURES AND INTERACTIVE REPORT (the workflow in analysis/analysis.py)
#   1. full history: weekly box plots, one figure per eye and ISO year
#   2. medication periods: first and last months side by side (washouts skipped)
#   3. most recent months
#   + the interactive HTML report (weekly explorer + medication-period comparison)
# ----------------------------------------------------------------------
# %%
eyes = prepare_eyes(df_od_clean, df_os_clean, cfg)
written = run_all(
    eyes, cfg["analysis"], GRAPHS_FOLDER, REPORT_FOLDER,
    on_progress=lambda done, total, message: print(f"[{done}/{total}] {message}"),
)

print(f"Wrote {sum(len(paths) for key, paths in written.items() if key != 'report')} figures to {GRAPHS_FOLDER}")
print(f"Report: {written['report']}")
