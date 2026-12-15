"""
Load and validate the analysis configuration from a YAML file.

    cfg = load_config("config/config.yaml")

Copy config/config.example.yaml to config/config.yaml and edit it for your own
data. Dates in YAML must be quoted strings so they are not parsed as numbers.

The `local:` section (work folder, portal download) is only needed by main_local.py, so
it is optional here: a server that keeps its own data can load the same file
without it. main_local.py asks for it with `require_local=True`.
"""
# Standard libraries
import glob
import os
import re
from datetime import date, datetime, timedelta

# Third party libraries
import yaml

# Custom libraries
from definitions import EYE_KEYS

DOWNLOAD_FILENAME = "measurements.csv"  # name used when the portal download is enabled

# Accepted date formats: (shape the text must have, strptime format that must parse it).
DAY_CODE = (r"\d{6}", "%y%m%d")                  # YYMMDD, e.g. 250920
ISO_DAY = (r"\d{4}-\d{2}-\d{2}", "%Y-%m-%d")    # e.g. 2025-09-20

PERIOD_KEYS = {"start", "end", "label", "washout"}
REQUIRED_PERIOD_KEYS = {"start", "end", "label"}

# How much data the figures cover, in months. Used when the `analysis:` section is missing or partial.
DEFAULT_ANALYSIS = {"recent_months": 3, "period_edge_months": 2}


def load_config(path, today=None, require_local=False):
    """
    Load and validate the YAML at `path`. `today` (a date) overrides the clock, for tests.

    The result has: local (folders and download flag, or None without a `local:` section),
    analysis ({'recent_months': int, 'period_edge_months': int}, defaults when absent),
    iop_limits, display_limits ({'od': {'min': float|None, 'max': float|None}}: y-axis range of
    the figures, nothing is filtered), dates_to_exclude, medication_periods ({'OD': [(start, end, label, washout)]}),
    and annotations ({'od': [[YYMMDD, label]]}: the events plus the start of every period).
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Config file not found: {path}\n"
            f"Copy config/config.example.yaml to {path} and edit it for your data."
        )
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    end_of_today = ((today or date.today()) + timedelta(days=1)).strftime("%Y-%m-%d")
    filtering = raw.get("filtering") or {}
    periods_raw = raw.get("medication_periods") or {}
    events_raw = raw.get("events") or {}

    periods = {eye.upper(): __periods(periods_raw.get(eye), eye, end_of_today) for eye in EYE_KEYS}
    events = {eye: __events(events_raw.get(eye), eye) for eye in EYE_KEYS}

    return {
        "local": __local(raw.get("local"), require_local),
        "analysis": __analysis(raw.get("analysis")),
        "iop_limits": {eye: __iop_limits(filtering, eye) for eye in EYE_KEYS},
        "display_limits": __display_limits(raw.get("display_limits")),
        "dates_to_exclude": [__check_date(d, DAY_CODE, "dates_to_exclude") for d in raw.get("dates_to_exclude") or []],
        "medication_periods": periods,
        "annotations": {eye: __annotations(events[eye], periods[eye.upper()]) for eye in EYE_KEYS},
    }


def find_input_csv(work_folder):
    """Return the raw export to analyse: the most recently modified *.csv directly in work_folder."""
    candidates = glob.glob(os.path.join(work_folder, "*.csv"))
    if not candidates:
        raise FileNotFoundError(
            f"No .csv file found in {work_folder}\n"
            "Put your export there, or set local.download_fresh_csv: true."
        )
    return max(candidates, key=os.path.getmtime)


def __local(raw, require_local):
    if not raw:
        if require_local:
            raise ValueError("config: the 'local' section with 'work_folder' is required to run main_local.py")
        return None
    if not isinstance(raw, dict) or not raw.get("work_folder"):
        raise ValueError("config: 'local.work_folder' is required")
    work_folder = raw["work_folder"]
    return {
        "work_folder": work_folder,
        "download_file": os.path.join(work_folder, DOWNLOAD_FILENAME),
        "graphs_folder": os.path.join(work_folder, "graphs"),
        "derived_folder": os.path.join(work_folder, "derived"),
        "report_folder": os.path.join(work_folder, "report"),
        "download_fresh_csv": bool(raw.get("download_fresh_csv", False)),
    }


def __analysis(raw):
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError(f"analysis: expected a mapping of {', '.join(DEFAULT_ANALYSIS)}, got {raw!r}")
    unknown = raw.keys() - DEFAULT_ANALYSIS.keys()
    if unknown:
        raise ValueError(f"analysis: unknown key(s) {sorted(unknown)}; known keys are {list(DEFAULT_ANALYSIS)}")
    out = {}
    for key, default in DEFAULT_ANALYSIS.items():
        value = raw.get(key, default)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"analysis.{key}: expected a whole number of months (1 or more), got {value!r}")
        out[key] = value
    return out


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


def __events(raw, eye):
    out = []
    for item in raw or []:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(f"events.{eye}: each entry must be [YYMMDD, label], got {item!r}")
        out.append([__check_date(item[0], DAY_CODE, f"events.{eye}"), str(item[1])])
    return out


def __resolve_end(end, end_of_today):
    """Resolve the 'today' keyword for a period end.

    Dates are compared at midnight, so ending at today's date would drop today's
    readings. 'today' therefore resolves to tomorrow's date (end of today).
    Any other value is returned unchanged.
    """
    return end_of_today if str(end).lower() == "today" else end


def __periods(raw, eye, end_of_today):
    what = f"medication_periods.{eye}"
    out = []
    for item in raw or []:
        if not isinstance(item, dict) or not REQUIRED_PERIOD_KEYS <= item.keys() or not item.keys() <= PERIOD_KEYS:
            raise ValueError(f"{what}: each entry must be a mapping with start, end and label "
                             f"(and optionally washout), got {item!r}")
        washout = item.get("washout", False)
        if not isinstance(washout, bool):
            raise ValueError(f"{what}: washout must be true or false, got {washout!r}")
        start = __check_date(item["start"], ISO_DAY, what)
        end = __check_date(__resolve_end(item["end"], end_of_today), ISO_DAY, what)
        if start >= end:
            raise ValueError(f"{what}: start {start} must be before end {end}")
        out.append((start, end, str(item["label"]), washout))
    return out


def __annotations(events, periods):
    """The events plus the start of every period, as [YYMMDD, label], oldest first.

    An event on the same day as a period start wins, so a label can be tuned by hand.
    """
    annotations = list(events)
    taken = {day for day, _ in events}
    for start, _, label, _ in periods:
        day = datetime.strptime(start, ISO_DAY[1]).strftime(DAY_CODE[1])
        if day not in taken:
            annotations.append([day, label])
            taken.add(day)
    return sorted(annotations)


def __display_limits(raw):
    """Return {'od': {'min', 'max'}, 'os': {...}}; a missing bound is None, meaning fit the data.

    Unlike the filtering limits, 0 is a real bound here (an axis may start at 0).
    """
    if raw is None:
        raw = {}
    if not isinstance(raw, dict) or raw.keys() - set(EYE_KEYS):
        raise ValueError(f"display_limits: expected a mapping with the keys {list(EYE_KEYS)}, got {raw!r}")
    out = {}
    for eye in EYE_KEYS:
        eye_raw = raw.get(eye) or {}
        if not isinstance(eye_raw, dict) or eye_raw.keys() - {"min", "max"}:
            raise ValueError(f"display_limits.{eye}: expected a mapping with min and/or max, got {eye_raw!r}")
        limits = {}
        for bound in ("min", "max"):
            value = eye_raw.get(bound)
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))):
                raise ValueError(f"display_limits.{eye}.{bound}: expected a number (mmHg), got {value!r}")
            limits[bound] = None if value is None else float(value)
        if None not in limits.values() and limits["min"] >= limits["max"]:
            raise ValueError(f"display_limits.{eye}: min ({limits['min']}) must be lower than max ({limits['max']})")
        out[eye] = limits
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
