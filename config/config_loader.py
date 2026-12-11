"""
Load and validate the analysis configuration from a YAML file.

    cfg = load_config("config/config.yaml")

Copy config/config.example.yaml to config/config.yaml and edit it for your own
data. Dates in YAML must be quoted strings so they are not parsed as numbers.
"""
# Standard libraries
import glob
import os
import re
from datetime import date, datetime, timedelta

# Third party libraries
import yaml

EYES = ("od", "os")
DOWNLOAD_FILENAME = "measurements.csv"  # name used when the portal download is enabled

# Accepted date formats: (shape the text must have, strptime format that must parse it).
DAY_CODE = (r"\d{6}", "%y%m%d")                  # YYMMDD, e.g. 250920
ISO_DAY = (r"\d{4}-\d{2}-\d{2}", "%Y-%m-%d")    # e.g. 2025-09-20


def load_config(path, today=None):
    """Load and validate the YAML at `path`. `today` (a date) overrides the clock, for tests."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Config file not found: {path}\n"
            f"Copy config/config.example.yaml to {path} and edit it for your data."
        )
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if not raw.get("work_folder"):
        raise ValueError("config: 'work_folder' is required")

    end_of_today = ((today or date.today()) + timedelta(days=1)).strftime("%Y-%m-%d")
    work_folder = raw["work_folder"]
    filtering = raw.get("filtering") or {}
    annotations = raw.get("annotations", {})
    periods = raw.get("medication_periods", {})

    return {
        "work_folder": work_folder,
        "download_file": os.path.join(work_folder, DOWNLOAD_FILENAME),
        "graphs_folder": os.path.join(work_folder, "graphs"),
        "derived_folder": os.path.join(work_folder, "derived"),
        "report_folder": os.path.join(work_folder, "report"),
        "download_fresh_csv": bool(raw.get("download_fresh_csv", False)),
        "iop_limits": {eye: __iop_limits(filtering, eye) for eye in EYES},
        "stats_lines_periods": __stats_periods(raw.get("stats_lines_periods"), end_of_today),
        "time_plot_window_months": int(raw.get("time_plot_window_months", 2)),
        "dates_to_exclude": [__check_date(d, DAY_CODE, "dates_to_exclude") for d in raw.get("dates_to_exclude") or []],
        "annotations": {eye: __annotations(annotations.get(eye), eye) for eye in EYES},
        "medication_periods": {eye.upper(): __periods(periods.get(eye), eye, end_of_today) for eye in EYES},
    }


def find_input_csv(work_folder):
    """Return the raw export to analyse: the most recently modified *.csv directly in work_folder."""
    candidates = glob.glob(os.path.join(work_folder, "*.csv"))
    if not candidates:
        raise FileNotFoundError(
            f"No .csv file found in {work_folder}\n"
            "Put your export there, or set download_fresh_csv: true."
        )
    return max(candidates, key=os.path.getmtime)


def __check_date(value, date_format, what):
    """Return `value` as text if it has the right shape AND is a real calendar date."""
    shape, strptime_format = date_format
    value = str(value)
    if not re.fullmatch(shape, value):
        raise ValueError(f"{what}: invalid date {value!r}")
    try:
        datetime.strptime(value, strptime_format)
    except ValueError:
        raise ValueError(f"{what}: invalid date {value!r} (not a real calendar date)") from None
    return value


def __annotations(raw, eye):
    out = []
    for item in raw or []:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(f"annotations.{eye}: each entry must be [YYMMDD, label], got {item!r}")
        out.append([__check_date(item[0], DAY_CODE, f"annotations.{eye}"), str(item[1])])
    return out


def __resolve_end(end, end_of_today):
    """Resolve the 'today' keyword for a period end.

    Dates are compared at midnight, so ending at today's date would drop today's
    readings. 'today' therefore resolves to tomorrow's date (end of today).
    Any other value is returned unchanged.
    """
    return end_of_today if str(end).lower() == "today" else end


def __stats_periods(raw, end_of_today):
    out = []
    for item in raw or []:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(f"stats_lines_periods: each entry must be [start, end], got {item!r}")
        start, end = item
        out.append((__check_date(start, ISO_DAY, "stats_lines_periods"),
                    __check_date(__resolve_end(end, end_of_today), ISO_DAY, "stats_lines_periods")))
    return out


def __periods(raw, eye, end_of_today):
    out = []
    for item in raw or []:
        if not isinstance(item, (list, tuple)) or len(item) != 3:
            raise ValueError(f"medication_periods.{eye}: each entry must be [start, end, label], got {item!r}")
        start, end, label = item
        end = __resolve_end(end, end_of_today)
        out.append((__check_date(start, ISO_DAY, f"medication_periods.{eye}"),
                    __check_date(end, ISO_DAY, f"medication_periods.{eye}"),
                    str(label)))
    return out


def __iop_limits(filtering, eye):
    """Return {'min': float|None, 'max': float|None}; a missing or 0 limit means no filtering."""
    raw = (filtering or {}).get(eye) or {}
    limits = {}
    for bound in ("min", "max"):
        value = raw.get(bound)
        if value in (None, 0):
            limits[bound] = None
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
            raise ValueError(f"filtering.{eye}.{bound}: expected a positive number (mmHg), got {value!r}")
        limits[bound] = float(value)
    if limits["min"] is not None and limits["max"] is not None and limits["min"] >= limits["max"]:
        raise ValueError(f"filtering.{eye}: min ({limits['min']}) must be lower than max ({limits['max']})")
    return limits
