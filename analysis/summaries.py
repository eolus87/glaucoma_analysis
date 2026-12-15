"""The numbers the MCP tools return, and the files that carry the readings themselves.

The statistics come from `preprocessing.preprocessor.describe`, the one place they are computed. The
legends of the figures use it too, so the figures and the tool summaries can never disagree.

A summary is per day for a window of up to 90 days and per week beyond that, so its size stays
small whatever the history. The readings behind it are written to files the model can read with
code (CSV, JSON) and a page a person can read (HTML), instead of being sent through its context.
"""
# Standard libraries
import html
import json
import math

# Third party libraries
import pandas as pd

# Custom libraries
from definitions import POSTURES
from preprocessing.preprocessor import DEFAULT_THRESHOLDS, align_range_to_weeks, describe

DAILY_MAX_DAYS = 90      # windows up to this many days are summarised per day, longer ones per week

READINGS_COLUMNS = ["date_time", "eye", "iop", "quality", "posture", "angle"]
READINGS_FORMAT = {
    "date_time": "local time as reported by the device, ISO 8601, no time zone",
    "eye": "od = right eye, os = left eye",
    "iop": "intraocular pressure in mmHg",
    "quality": "device quality code; see dictionaries.qualities (0 is the best)",
    "posture": "S, R or L; see dictionaries.postures",
    "angle": "degrees as reported by the device; the posture label is derived from it, see the ranges in dictionaries.postures",
}
SUMMARY_FORMAT = {
    "period": "the day, or for a weekly summary the Monday of the week (the row covers that Monday to Sunday)",
    "samples": "number of readings", "days": "distinct days with readings",
    "mean": "mmHg", "median": "mmHg", "std": "sample standard deviation, mmHg", "min": "mmHg",
    "q1": "25th percentile, mmHg", "q3": "75th percentile, mmHg", "iqr": "q3 - q1, mmHg",
    "p95": "95th percentile, mmHg", "max": "mmHg",
    "low_quality": "readings with a quality code above 0",
}


def plan_window(start_date, end_date, last_reading=None):
    """Decide the granularity of a request and the exact timestamps it covers.

    Returns {'granularity': 'day' | 'week', 'start', 'end'} (Timestamps, end inclusive). A weekly
    window is widened to whole ISO weeks, Monday to Sunday, but never past `last_reading`.
    Raises ValueError if the end is before the start.
    """
    start, end = pd.Timestamp(start_date).normalize(), pd.Timestamp(end_date).normalize()
    if end < start:
        raise ValueError("end_date is before start_date")
    if (end - start).days + 1 <= DAILY_MAX_DAYS:
        return {"granularity": "day", "start": start, "end": end + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)}
    first, last = align_range_to_weeks(start, end, last_reading)
    return {"granularity": "week", "start": first, "end": last}


def window_of(readings, window):
    return readings[(readings["Date / Time"] >= window["start"]) & (readings["Date / Time"] <= window["end"])]


def period_table(readings, window, thresholds=DEFAULT_THRESHOLDS):
    """Per-day or per-week statistics of `readings` inside `window` as {'columns': [...], 'rows': [[...]]}.

    Periods without readings are left out. Statistics are rounded to one decimal, like the legends.
    """
    selected = window_of(readings, window)
    days = selected["Date / Time"].dt.normalize()
    keys = days if window["granularity"] == "day" else days - pd.to_timedelta(days.dt.weekday, unit="D")
    rows = []
    for period, group in selected.groupby(keys):
        stats = describe(group, thresholds)
        rows.append([period.date().isoformat()] + [__plain(value) for value in stats.values()])
    columns = ["period"] + list(describe(selected.iloc[:0], thresholds))
    return {"columns": columns, "rows": rows}


def window_totals(readings, window, thresholds=DEFAULT_THRESHOLDS):
    """The statistics of the whole window, as {name: value}, rounded like the table."""
    return {name: __plain(value) for name, value in describe(window_of(readings, window), thresholds).items()}


def readings_table(df_od, df_os, window, postures=POSTURES):
    """The readings of both eyes inside `window` as one table with the READINGS_COLUMNS, ordered by time.

    Quality and posture are codes, and IOP is a whole number when every value is whole, to keep
    the files small; the dictionaries that decode them travel with the files.
    """
    codes = {posture.name: posture.code for posture in postures}
    parts = []
    for eye, frame in (("od", df_od), ("os", df_os)):
        selected = window_of(frame, window)
        parts.append(pd.DataFrame({
            "date_time": selected["Date / Time"].dt.strftime("%Y-%m-%dT%H:%M:%S"), "eye": eye,
            "iop": selected["IOP"], "quality": selected["Quality"],
            "posture": selected["Posture"].map(lambda label: codes.get(label, label)), "angle": selected["Angle"],
        }))
    table = pd.concat(parts, ignore_index=True).sort_values(["date_time", "eye"], kind="stable").reset_index(drop=True)
    for column in ("iop", "quality"):
        if (table[column].dropna() % 1 == 0).all():
            table[column] = table[column].astype("Int64")
    return table


def readings_files(table, window, data_as_of, dictionaries):
    """Render the readings table as {file name: bytes}: readings.csv, readings.json and readings.html."""
    span = {"start": window["start"].date().isoformat(), "end": window["end"].date().isoformat()}
    document = {
        "window": span, "data_as_of": data_as_of, "columns": READINGS_COLUMNS, "format": READINGS_FORMAT,
        "dictionaries": dictionaries,
        "rows": json.loads(table.to_json(orient="values", date_format="iso")),
    }
    return {
        "readings.csv": table.to_csv(index=False, lineterminator="\n").encode("utf-8"),
        "readings.json": json.dumps(document, separators=(",", ":")).encode("utf-8"),
        "readings.html": __html_page(table, span, data_as_of, dictionaries).encode("utf-8"),
    }


def summary_csv(table):
    """The period table as CSV bytes."""
    return pd.DataFrame(table["rows"], columns=table["columns"]).to_csv(index=False, lineterminator="\n").encode("utf-8")


def __plain(value):
    """A JSON-friendly value: counts stay integers, statistics are rounded to one decimal, NaN becomes None."""
    if isinstance(value, float) and math.isnan(value):
        return None
    return value if isinstance(value, int) else round(float(value), 1)


def __html_page(table, span, data_as_of, dictionaries):
    qualities = {entry["code"]: entry["name"] for entry in dictionaries.get("qualities", [])}
    postures = {entry["code"]: entry["name"] for entry in dictionaries.get("postures", []) if entry.get("code")}
    shown = pd.DataFrame({
        "Date / time": table["date_time"], "Eye": table["eye"].map({"od": "Right (OD)", "os": "Left (OS)"}),
        "IOP (mmHg)": table["iop"], "Quality": table["quality"].map(lambda code: qualities.get(code, code)),
        "Posture": table["posture"].map(lambda code: postures.get(code, code)), "Angle (deg)": table["angle"],
    })
    body = shown.to_html(index=False, border=0, na_rep="", table_id="readings")
    return (
        "<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"utf-8\"><title>Readings</title>"
        "<style>body{font-family:sans-serif;margin:1.5em}table{border-collapse:collapse}"
        "th,td{padding:2px 10px;text-align:right;border-bottom:1px solid #ddd}th{position:sticky;top:0;background:#fff}"
        "</style></head><body>"
        f"<h1>Readings {html.escape(span['start'])} to {html.escape(span['end'])}</h1>"
        f"<p>Data as of {html.escape(str(data_as_of))}. {len(shown)} readings, both eyes, ordered by time.</p>"
        f"{body}</body></html>"
    )
