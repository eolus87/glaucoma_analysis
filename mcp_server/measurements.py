"""The logic behind the `get_measurements` tool: plain Python, no MCP, so it can be tested directly.

One request goes through these steps:
1. check the dates (plain days; an end in the future is moved back to today and the result says so)
2. make sure the local history reaches the end date, going to the portal only if it must
3. apply the cleaning from the config (plausibility limits, excluded days)
4. summarise per day (up to 90 days) or per week, per eye
5. write the readings behind the summary to files and return links to them

The result holds numbers and links only. The readings themselves are never in it: the model can fetch
the files and process them with code if it wants to go further.
"""
# Standard libraries
import re
from datetime import datetime

# Third party libraries
import pandas as pd

# Custom libraries
from analysis.summaries import (
    READINGS_FORMAT,
    SUMMARY_FORMAT,
    period_table,
    plan_window,
    readings_files,
    readings_table,
    window_totals,
)
from artifacts import DEFAULT_RETENTION, create, url
from config.config_loader import load_config
from definitions import EYE_KEYS
from preprocessing.preprocessor import clean_measurements
from store import ensure_fresh, load, read_metadata

EYE_CHOICES = ("both",) + tuple(EYE_KEYS)
DAY_PATTERN = re.compile(r"\d{4}-\d{2}-\d{2}")


def get_measurements(store_dir, artifacts_dir, config_path, start_date, end_date, eye="both", *, download,
                     host=None, now=datetime.now, retention=DEFAULT_RETENTION, on_progress=None, safe_errors=()):
    """Summaries of the IOP readings between two dates, plus links to the readings themselves.

    `download(output_path)` fetches the portal export; it is called only if the local history does
    not reach `end_date`. `host` is the Host header of the request, used to build the links (a
    relative path is returned without it). `on_progress(done, total, message)` and `safe_errors` are
    passed to `store.ensure_fresh`. Raises ValueError for a request that cannot be answered, with a
    message meant for the model.
    """
    eye = __eye(eye)
    today = now().date()
    start, end = __day(start_date, "start_date"), __day(end_date, "end_date")
    if end < start:
        raise ValueError(f"end_date ({end}) is before start_date ({start}).")
    if start > today:
        raise ValueError(f"start_date ({start}) is in the future; today is {today}.")
    warnings = []
    end_clamped = end > today
    if end_clamped:
        end = today
        warnings.append(f"end_date was in the future, so it was set to today, {today}.")

    cfg = load_config(config_path, today=today)
    refresh = ensure_fresh(store_dir, end, download, now=now, on_progress=on_progress, safe_errors=safe_errors)
    metadata = read_metadata(store_dir)
    frames = dict(zip(EYE_KEYS, clean_measurements(*load(store_dir), cfg["iop_limits"], cfg["dates_to_exclude"])))
    chosen = EYE_KEYS if eye == "both" else (eye,)
    last_reading = pd.Timestamp(metadata["last_reading"]) if metadata.get("last_reading") else None
    window = plan_window(start, end, last_reading)

    warnings += __refresh_warnings(refresh, end)
    summary = {"columns": None}
    totals = {}
    for key in chosen:
        table = period_table(frames[key], window)
        summary["columns"] = table["columns"]
        summary[key] = table["rows"]
        totals[key] = window_totals(frames[key], window)
    if all(totals[key]["samples"] == 0 for key in chosen):
        warnings.append("There are no readings in this window.")

    dictionaries = {"postures": metadata.get("postures", []), "qualities": metadata.get("qualities", [])}
    return {
        "request": {"start_date": start_date, "end_date": end_date, "eye": eye},
        "window": {"granularity": window["granularity"], "start": window["start"].date().isoformat(),
                   "end": window["end"].date().isoformat(), "end_date_moved_to_today": end_clamped},
        "data_as_of": refresh["data_as_of"],
        "refresh": {"status": refresh["status"], "next_attempt_after": refresh["next_attempt_after"]},
        "warnings": warnings,
        "summary": summary,
        "totals": totals,
        "files": __readings_artifact(artifacts_dir, frames, chosen, window, refresh["data_as_of"], dictionaries,
                                     host, retention, now, totals),
        "format": {"summary": SUMMARY_FORMAT, "readings": READINGS_FORMAT,
                   "note": "Summary rows follow summary.columns; the readings files carry the same readings the summary "
                           "was computed from, after the cleaning below."},
        "dictionaries": dictionaries,
        "device_type": metadata.get("device_type"),
        "cleaning": {"iop_limits": cfg["iop_limits"], "excluded_days": cfg["dates_to_exclude"]},
    }


def __eye(eye):
    choice = str(eye).strip().lower()
    if choice not in EYE_CHOICES:
        raise ValueError(f"eye must be one of {', '.join(EYE_CHOICES)}; got {eye!r}.")
    return choice


def __day(text, name):
    """A plain YYYY-MM-DD date; a time of day or another format is refused."""
    try:
        if not DAY_PATTERN.fullmatch(str(text).strip()):
            raise ValueError
        return datetime.strptime(str(text).strip(), "%Y-%m-%d").date()
    except ValueError:
        raise ValueError(f"{name} must be a date written YYYY-MM-DD; got {text!r}.") from None


def __refresh_warnings(refresh, end):
    if refresh["warning"]:
        return [refresh["warning"]]
    if refresh["data_as_of"] is None:
        return ["The local history is empty."]
    if pd.Timestamp(refresh["data_as_of"]).date() < end:
        return [f"The local history ends on {refresh['data_as_of']}; days after that have no readings."]
    return []


def __readings_artifact(artifacts_dir, frames, chosen, window, data_as_of, dictionaries, host, retention, now, totals):
    """Write the readings of the chosen eyes as files and return their links, or None if there are none."""
    if all(totals[key]["samples"] == 0 for key in chosen):
        return None
    od, os_ = (frames[key] if key in chosen else frames[key].iloc[:0] for key in EYE_KEYS)
    files = readings_files(readings_table(od, os_, window), window, data_as_of, dictionaries)
    artifact = create(artifacts_dir, files, retention, now)
    links = {name: __link(host, artifact["id"], name) for name in artifact["files"]}
    return {"links": links, "expires": artifact["expires"],
            "use": "readings.csv or readings.json are for code (pandas.read_csv, json); readings.html is a table for a person."}


def __link(host, artifact_id, name):
    """An absolute link built from the Host header the client used, or a relative path if there is none."""
    try:
        return url(host, artifact_id, name)
    except ValueError:
        return f"/artifacts/{artifact_id}/{name}"
