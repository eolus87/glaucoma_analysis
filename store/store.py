"""The server's local history of one patient's readings.

The portal export is anonymised the moment it is ingested: the identity, serial and comment
columns never reach the store. What is kept is, in `store_dir`:

- `readings.csv`: one row per reading (`Date / Time`, `Eye`, `IOP`, `Quality`, `Posture`, `Angle`),
  sorted by time. Nothing is cleaned here, so a later config change can reinterpret old data.
- `metadata.json`: what the readings do not say by themselves (device type, the posture
  dictionary with the angle range observed so far, the quality dictionary, counts, first and last
  reading). Keys this module does not know are preserved, so other code can keep its own state
  in the same file.

Both files are replaced atomically. The two replacements are not atomic together: a crash
between them leaves the metadata one ingestion behind until the next ingestion.
"""
# Standard libraries
import json
import logging
import os
import tempfile
import threading
from pathlib import Path

# Third party libraries
import pandas as pd

# Custom libraries
from definitions import EYES, POSTURES, QUALITIES
from preprocessing.preprocessor import load_measurements_from_csv

logger = logging.getLogger(__name__)

READINGS_FILE = "readings.csv"
METADATA_FILE = "metadata.json"
SCHEMA_VERSION = 1

KEY_COLUMNS = ["Date / Time", "Eye"]
VALUE_COLUMNS = ["IOP", "Quality", "Posture", "Angle"]
STORE_COLUMNS = KEY_COLUMNS + VALUE_COLUMNS
READING_COLUMNS = ["Date / Time"] + VALUE_COLUMNS      # what `load` returns per eye

# One ingestion at a time: it reads the store, merges and writes it back.
STORE_LOCK = threading.Lock()


def ingest(raw_csv_path, store_dir, delete_raw=False):
    """Merge a portal export into the store and return what changed.

    New readings are added. A reading already stored (same time and eye) is replaced when the
    export carries different values, since the export is the newer source. Rows whose
    timestamp cannot be read are ignored. The result is
    {'added', 'updated', 'ignored', 'total'}.

    With `delete_raw=True` the export is deleted once the store has been written, because it
    contains the identity columns. If anything fails the export is left where it is and the
    caller decides what to do with it.

    Raises ValueError if the file is not an iCare export.
    """
    incoming, device_types, ignored = __parse_export(raw_csv_path)
    __warn_about_unknown_labels(incoming)
    store_dir = Path(store_dir)
    with STORE_LOCK:
        store_dir.mkdir(parents=True, exist_ok=True)
        merged, added, updated = __merge(__read_readings(store_dir), incoming)
        __atomic_write(store_dir / READINGS_FILE, lambda handle: merged.to_csv(handle, index=False, lineterminator="\n"))
        __write_metadata(store_dir, merged, device_types)
    if delete_raw:
        Path(raw_csv_path).unlink()
    logger.info("Store: %d readings added, %d updated, %d ignored, %d in total", added, updated, ignored, len(merged))
    return {"added": added, "updated": updated, "ignored": ignored, "total": len(merged)}


def load(store_dir):
    """Return the stored readings as (df_od, df_os), ordered by time.

    Each frame has the columns `load_measurements_from_csv` returns for a portal export, so
    the rest of the pipeline cannot tell where the readings came from. An empty or missing
    store gives two empty frames.
    """
    readings = __read_readings(Path(store_dir))
    return tuple(
        readings[readings["Eye"] == eye.key][READING_COLUMNS].reset_index(drop=True)
        for eye in EYES
    )


def read_metadata(store_dir):
    """Return the metadata dict, or an empty dict if the store has none yet."""
    path = Path(store_dir) / METADATA_FILE
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def update_metadata(store_dir, **fields):
    """Set keys in the metadata file, keeping every other key. Used by code that keeps its own state there."""
    store_dir = Path(store_dir)
    with STORE_LOCK:
        store_dir.mkdir(parents=True, exist_ok=True)
        metadata = read_metadata(store_dir)
        metadata.update(fields)
        __atomic_write(store_dir / METADATA_FILE, lambda handle: json.dump(metadata, handle, indent=2))


def __parse_export(raw_csv_path):
    """Read an export into one long frame of readings, the device types and the count of ignored rows."""
    try:
        device_types = pd.read_csv(raw_csv_path, sep=";", usecols=["Device type"])["Device type"].dropna().unique()
        frames = load_measurements_from_csv(str(raw_csv_path))
    except (KeyError, ValueError) as error:
        raise ValueError(f"Not a valid iCare export ({type(error).__name__}: {error})") from None
    readings = pd.concat([df.assign(Eye=eye.key) for eye, df in zip(EYES, frames)], ignore_index=True)[STORE_COLUMNS]
    unreadable = readings["Date / Time"].isna()
    if unreadable.any():
        logger.warning("Ignored %d readings with an unreadable timestamp", unreadable.sum())
    readings = readings[~unreadable].drop_duplicates(KEY_COLUMNS, keep="last")
    return __typed(readings), [str(name) for name in device_types], int(unreadable.sum())


def __typed(readings):
    return readings.astype({"IOP": "float64", "Quality": "float64", "Posture": "str", "Angle": "int64", "Eye": "str"})


def __empty_readings():
    return __typed(pd.DataFrame({
        "Date / Time": pd.Series(dtype="datetime64[ns]"), "Eye": [], "IOP": [], "Quality": [], "Posture": [], "Angle": [],
    }))[STORE_COLUMNS]


def __read_readings(store_dir):
    path = store_dir / READINGS_FILE
    if not path.exists():
        return __empty_readings()
    readings = pd.read_csv(path, parse_dates=["Date / Time"])
    return __typed(readings)[STORE_COLUMNS]


def __merge(existing, incoming):
    """Merge `incoming` over `existing`; return the sorted result and how many rows were added and updated."""
    old = existing.set_index(KEY_COLUMNS)
    new = incoming.set_index(KEY_COLUMNS)
    common = new.index.intersection(old.index)
    before, after = old.loc[common, VALUE_COLUMNS], new.loc[common, VALUE_COLUMNS]
    same = ((before == after) | (before.isna() & after.isna())).all(axis=1)
    merged = pd.concat([old[~old.index.isin(common)], new]).reset_index()
    merged = merged.sort_values(KEY_COLUMNS, kind="stable").reset_index(drop=True)
    return __typed(merged)[STORE_COLUMNS], len(new) - len(common), int((~same).sum())


def __warn_about_unknown_labels(readings):
    unknown_postures = sorted(set(readings["Posture"]) - {posture.name for posture in POSTURES})
    if unknown_postures:
        logger.warning("Posture labels with no definition are stored as received: %s", unknown_postures)
    unknown_qualities = sorted(set(readings["Quality"].dropna()) - {float(quality.code) for quality in QUALITIES})
    if unknown_qualities:
        logger.warning("Quality codes with no definition are stored as received: %s", unknown_qualities)


def __posture_dictionary(readings):
    """The defined postures, then any other label seen, each with the angle range observed so far."""
    defined = {posture.name: posture for posture in POSTURES}
    unknown = sorted(set(readings["Posture"]) - set(defined))
    entries = []
    for name in list(defined) + unknown:
        angles = readings.loc[readings["Posture"] == name, "Angle"]
        posture = defined.get(name)
        entries.append({
            "name": name,
            "code": posture.code if posture else None,
            "description": posture.description if posture else None,
            "angle_min": int(angles.min()) if len(angles) else None,
            "angle_max": int(angles.max()) if len(angles) else None,
            "readings": len(angles),
        })
    return entries


def __quality_dictionary(readings):
    """The defined qualities, then any other code seen, each with how many readings carry it."""
    defined = {float(quality.code): quality.name for quality in QUALITIES}
    unknown = sorted(set(readings["Quality"].dropna()) - set(defined))
    return [
        {"code": int(code) if float(code).is_integer() else float(code),
         "name": defined.get(code),
         "readings": int((readings["Quality"] == code).sum())}
        for code in list(defined) + unknown
    ]


def __write_metadata(store_dir, readings, device_types):
    metadata = read_metadata(store_dir)
    known = [name for name in str(metadata.get("device_type") or "").split(", ") if name]
    all_types = sorted(set(known) | set(device_types))
    metadata.update({
        "schema_version": SCHEMA_VERSION,
        "device_type": ", ".join(all_types) or None,
        "readings": {eye.key: int((readings["Eye"] == eye.key).sum()) for eye in EYES},
        "first_reading": readings["Date / Time"].min().isoformat() if len(readings) else None,
        "last_reading": readings["Date / Time"].max().isoformat() if len(readings) else None,
        "postures": __posture_dictionary(readings),
        "qualities": __quality_dictionary(readings),
    })
    __atomic_write(store_dir / METADATA_FILE, lambda handle: json.dump(metadata, handle, indent=2))


def __atomic_write(path, write):
    """Write through a temp file in the same folder, then replace `path`, so a crash never leaves half a file."""
    descriptor, temp_path = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            write(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
    except BaseException:
        Path(temp_path).unlink(missing_ok=True)
        raise
