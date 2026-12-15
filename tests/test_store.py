"""Tests for store/store.py: anonymised ingestion, merging, atomic writes and the metadata file."""
# Standard libraries
import json
import logging
import threading
import time

# Third party libraries
import pandas as pd
import pytest

# Custom libraries
import store.store as store_module
from preprocessing.preprocessor import load_measurements_from_csv
from store import METADATA_FILE, READINGS_FILE, ingest, load, read_metadata
from tests.helpers import SYNTHETIC_CSV

READINGS_IN_EXPORT = {"od": 4335, "os": 4335}
CANARIES = {   # unmistakable values for every column that must never reach the store
    "Device name": "ZZ-DEVICE-NAME-9",
    "Patient ID": "ZZ-PATIENT-ID-7",
    "First name": "ZZ-FIRSTNAME",
    "Last name": "ZZ-LASTNAME",
    "National ID": "ZZ-NATIONAL-ID-5",
    "OD Comment": "ZZ-COMMENT-OD",
    "OS Comment": "ZZ-COMMENT-OS",
}


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def write_export(path, frame):
    frame.to_csv(path, sep=";", index=False)
    return str(path)


@pytest.fixture
def export():
    """The synthetic export as text-valued rows, for building variants of it."""
    return pd.read_csv(SYNTHETIC_CSV, sep=";", dtype=str, keep_default_na=False)


@pytest.fixture
def store_dir(tmp_path):
    return tmp_path / "store"


def expected_readings(path=SYNTHETIC_CSV):
    """What the existing loader makes of an export, ordered by time (independent of the store)."""
    return tuple(
        df.sort_values("Date / Time", kind="stable").reset_index(drop=True)
        for df in load_measurements_from_csv(str(path))
    )


def stored_files(store_dir):
    return sorted(path.name for path in store_dir.iterdir())


# ----------------------------------------------------------------------
# ingest and load
# ----------------------------------------------------------------------
def test_a_first_ingestion_stores_every_reading_and_reports_it(store_dir):
    result = ingest(SYNTHETIC_CSV, store_dir)
    assert result == {"added": 8670, "updated": 0, "ignored": 0, "total": 8670}
    assert stored_files(store_dir) == [METADATA_FILE, READINGS_FILE]


def test_what_is_loaded_is_exactly_what_the_loader_makes_of_the_export(store_dir):
    ingest(SYNTHETIC_CSV, store_dir)
    for stored, expected in zip(load(store_dir), expected_readings()):
        pd.testing.assert_frame_equal(stored, expected)


def test_ingesting_the_same_export_again_changes_nothing(store_dir):
    ingest(SYNTHETIC_CSV, store_dir)
    before = (store_dir / READINGS_FILE).read_bytes()
    result = ingest(SYNTHETIC_CSV, store_dir)
    assert result == {"added": 0, "updated": 0, "ignored": 0, "total": 8670}
    assert (store_dir / READINGS_FILE).read_bytes() == before


def test_overlapping_exports_are_merged_without_duplicates(store_dir, export, tmp_path):
    first = write_export(tmp_path / "first.csv", export.iloc[:5000])
    second = write_export(tmp_path / "second.csv", export.iloc[3000:])
    assert ingest(first, store_dir)["added"] == 5000
    result = ingest(second, store_dir)
    assert result["added"] == len(export) - 5000 and result["updated"] == 0
    for stored, expected in zip(load(store_dir), expected_readings()):
        pd.testing.assert_frame_equal(stored, expected)


def test_rows_arriving_out_of_order_are_stored_in_time_order(store_dir, export, tmp_path):
    ingest(write_export(tmp_path / "reversed.csv", export.iloc[::-1]), store_dir)
    for stored, expected in zip(load(store_dir), expected_readings()):
        pd.testing.assert_frame_equal(stored, expected)


def test_a_repeated_row_inside_one_export_is_stored_once(store_dir, export, tmp_path):
    doubled = pd.concat([export, export.iloc[:10]])
    assert ingest(write_export(tmp_path / "doubled.csv", doubled), store_dir)["total"] == 8670


def test_a_reading_the_export_changed_replaces_the_stored_one(store_dir, export, tmp_path):
    ingest(SYNTHETIC_CSV, store_dir)
    row = export.index[export["IOP (OD)"] != ""][0]
    changed = export.copy()
    changed.loc[row, "IOP (OD)"] = "33"
    result = ingest(write_export(tmp_path / "changed.csv", changed.iloc[[row]]), store_dir)
    assert (result["added"], result["updated"], result["total"]) == (0, 1, 8670)
    od, _ = load(store_dir)
    assert od.loc[od["Date / Time"] == pd.Timestamp(export.loc[row, "Date / Time"]), "IOP"].item() == 33


def test_an_unreadable_timestamp_is_ignored_and_the_rest_is_kept(store_dir, export, tmp_path, caplog):
    broken = export.copy()
    broken.loc[0, "Date / Time"] = "not a date"
    with caplog.at_level(logging.WARNING):
        result = ingest(write_export(tmp_path / "broken.csv", broken), store_dir)
    assert (result["ignored"], result["added"]) == (1, 8669)
    assert "unreadable timestamp" in caplog.text


def test_an_export_with_only_a_header_adds_nothing(store_dir, export, tmp_path):
    result = ingest(write_export(tmp_path / "empty.csv", export.iloc[:0]), store_dir)
    assert result == {"added": 0, "updated": 0, "ignored": 0, "total": 0}
    assert [len(df) for df in load(store_dir)] == [0, 0]


def test_a_missing_or_empty_store_loads_as_two_empty_frames_with_the_usual_columns(store_dir):
    columns = list(expected_readings()[0].columns)
    for _ in range(2):
        frames = load(store_dir)
        assert [len(df) for df in frames] == [0, 0]
        assert all(list(df.columns) == columns for df in frames)
        store_dir.mkdir(exist_ok=True)


def test_a_file_that_is_not_an_export_is_refused_naming_what_is_wrong(store_dir, export, tmp_path):
    without_serial_column = export.drop(columns=["Position"])
    path = write_export(tmp_path / "other.csv", without_serial_column)
    with pytest.raises(ValueError, match="Not a valid iCare export.*Position"):
        ingest(path, store_dir)
    assert not store_dir.exists() or READINGS_FILE not in stored_files(store_dir)


# ----------------------------------------------------------------------
# anonymisation
# ----------------------------------------------------------------------
def export_with_canaries(export, tmp_path):
    marked = export.copy()
    for column, value in CANARIES.items():
        marked[column] = value
    return write_export(tmp_path / "marked.csv", marked)


def test_no_identity_value_reaches_any_file_of_the_store(store_dir, export, tmp_path):
    ingest(export_with_canaries(export, tmp_path), store_dir)
    for path in store_dir.iterdir():
        text = path.read_text(encoding="utf-8")
        leaked = [value for value in CANARIES.values() if value in text]
        assert not leaked, f"{path.name} contains {leaked}"


def test_no_identity_column_name_reaches_the_store(store_dir, export, tmp_path):
    ingest(export_with_canaries(export, tmp_path), store_dir)
    header = (store_dir / READINGS_FILE).read_text(encoding="utf-8").splitlines()[0]
    assert header == "Date / Time,Eye,IOP,Quality,Posture,Angle"
    text = (store_dir / METADATA_FILE).read_text(encoding="utf-8")
    for column in CANARIES:
        assert column not in text


def test_the_loaded_frames_carry_no_identity_either(store_dir, export, tmp_path):
    ingest(export_with_canaries(export, tmp_path), store_dir)
    for frame in load(store_dir):
        assert not set(CANARIES) & set(frame.columns)
        assert not frame.astype(str).apply(lambda column: column.isin(CANARIES.values())).any().any()


# ----------------------------------------------------------------------
# the export file
# ----------------------------------------------------------------------
def test_the_export_is_deleted_after_a_successful_ingestion_when_asked(store_dir, export, tmp_path):
    path = export_with_canaries(export, tmp_path)
    ingest(path, store_dir, delete_raw=True)
    assert not (tmp_path / "marked.csv").exists()
    assert sum(len(df) for df in load(store_dir)) == 8670


def test_the_export_is_kept_by_default(store_dir, export, tmp_path):
    path = export_with_canaries(export, tmp_path)
    ingest(path, store_dir)
    assert (tmp_path / "marked.csv").exists()


def test_the_export_is_kept_when_the_ingestion_fails(store_dir, export, tmp_path):
    path = write_export(tmp_path / "bad.csv", export.drop(columns=["Position"]))
    with pytest.raises(ValueError):
        ingest(path, store_dir, delete_raw=True)
    assert (tmp_path / "bad.csv").exists()


# ----------------------------------------------------------------------
# crash safety and concurrency
# ----------------------------------------------------------------------
def test_a_crash_while_writing_leaves_the_previous_store_and_the_export_untouched(store_dir, export, tmp_path, monkeypatch):
    first = write_export(tmp_path / "first.csv", export.iloc[:4000])
    ingest(first, store_dir)
    snapshot = {name: (store_dir / name).read_bytes() for name in stored_files(store_dir)}

    def crash(source, destination):
        raise OSError("disk went away")
    monkeypatch.setattr(store_module.os, "replace", crash)
    with pytest.raises(OSError, match="disk went away"):
        ingest(SYNTHETIC_CSV, store_dir, delete_raw=False)
    monkeypatch.undo()

    assert stored_files(store_dir) == sorted(snapshot)                       # no temp files left behind
    assert {name: (store_dir / name).read_bytes() for name in snapshot} == snapshot


def test_a_crash_does_not_delete_the_export(store_dir, export, tmp_path, monkeypatch):
    path = export_with_canaries(export, tmp_path)
    monkeypatch.setattr(store_module.os, "replace", lambda *args: (_ for _ in ()).throw(OSError("full")))
    with pytest.raises(OSError):
        ingest(path, store_dir, delete_raw=True)
    assert (tmp_path / "marked.csv").exists()


def test_two_ingestions_at_the_same_time_do_not_lose_each_others_rows(store_dir, export, tmp_path, monkeypatch):
    first = write_export(tmp_path / "first.csv", export.iloc[:4000])
    second = write_export(tmp_path / "second.csv", export.iloc[4000:])
    real_read = store_module.__dict__["__read_readings"]
    calls = []

    def slow_read(directory):
        readings = real_read(directory)
        calls.append(1)
        time.sleep(0.5)       # long enough for an unprotected second ingestion to read the same old state
        return readings
    monkeypatch.setattr(store_module, "__read_readings", slow_read)

    threads = [threading.Thread(target=ingest, args=(path, store_dir)) for path in (first, second)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    monkeypatch.undo()
    assert sum(len(df) for df in load(store_dir)) == 8670


# ----------------------------------------------------------------------
# metadata
# ----------------------------------------------------------------------
def posture_ranges_in_export(export):
    """Angle range per posture, worked out from the Position text without the store's parsing."""
    ranges = {}
    for position in export["Position"]:
        label, angle = position.rsplit(" ", 1)
        angle = int(angle.rstrip("°"))
        low, high = ranges.get(label, (angle, angle))
        ranges[label] = (min(low, angle), max(high, angle))
    return ranges


def test_the_metadata_describes_the_device_the_counts_and_the_time_span(store_dir, export):
    ingest(SYNTHETIC_CSV, store_dir)
    metadata = read_metadata(store_dir)
    assert metadata["device_type"] == export["Device type"].iloc[0]
    assert metadata["readings"] == READINGS_IN_EXPORT
    assert metadata["first_reading"] == export["Date / Time"].min()
    assert metadata["last_reading"] == export["Date / Time"].max()


def test_the_posture_dictionary_holds_the_observed_angle_range_of_each_posture(store_dir, export):
    ingest(SYNTHETIC_CSV, store_dir)
    expected = posture_ranges_in_export(export)
    entries = {entry["name"]: entry for entry in read_metadata(store_dir)["postures"]}
    assert list(entries) == ["Sitting", "Reclined", "Lying down"]
    assert {name: (e["angle_min"], e["angle_max"]) for name, e in entries.items()} == expected
    assert [entry["code"] for entry in entries.values()] == ["S", "R", "L"]
    assert sum(entry["readings"] for entry in entries.values()) == 8670


def test_the_angle_range_widens_when_a_later_export_goes_further(store_dir, export, tmp_path):
    ingest(SYNTHETIC_CSV, store_dir)
    later = export.iloc[:1].copy()
    later["Date / Time"] = "2030-01-01T10:00:00"
    later["Position"] = "Lying down -89°"
    ingest(write_export(tmp_path / "later.csv", later), store_dir)
    lying = next(e for e in read_metadata(store_dir)["postures"] if e["name"] == "Lying down")
    assert lying["angle_min"] == -89
    assert read_metadata(store_dir)["last_reading"] == "2030-01-01T10:00:00"


def test_an_unknown_posture_label_is_stored_as_received_and_warned_about(store_dir, export, tmp_path, caplog):
    odd = export.iloc[:1].copy()
    odd["Position"] = "Hanging 5°"
    with caplog.at_level(logging.WARNING):
        ingest(write_export(tmp_path / "odd.csv", odd), store_dir)
    assert "Hanging" in caplog.text
    entries = {entry["name"]: entry for entry in read_metadata(store_dir)["postures"]}
    assert entries["Hanging"]["code"] is None and entries["Hanging"]["readings"] == 1
    assert list(entries)[:3] == ["Sitting", "Reclined", "Lying down"]      # defined ones keep their place
    assert {df["Posture"].iloc[0] for df in load(store_dir) if len(df)} == {"Hanging"}


def test_the_quality_dictionary_counts_each_code_and_names_it(store_dir, export):
    ingest(SYNTHETIC_CSV, store_dir)
    entries = read_metadata(store_dir)["qualities"]
    assert [(e["code"], e["name"]) for e in entries] == [(0, "Excellent"), (1, "Good"), (2, "Satisfactory")]
    for entry in entries:       # counted from the export's own quality columns, both eyes together
        expected = sum((export[f"Quality {eye} raw"] == str(entry["code"])).sum() for eye in ("OD", "OS"))
        assert entry["readings"] == expected
    assert sum(entry["readings"] for entry in entries) == 8670


def test_an_unknown_quality_code_is_stored_as_received_and_warned_about(store_dir, export, tmp_path, caplog):
    odd = export.iloc[:1].copy()
    odd["Quality OD raw"] = "7"
    odd["IOP (OD)"] = "15"
    with caplog.at_level(logging.WARNING):
        ingest(write_export(tmp_path / "odd.csv", odd), store_dir)
    assert "7.0" in caplog.text
    entries = read_metadata(store_dir)["qualities"]
    assert [e["code"] for e in entries] == [0, 1, 2, 7]
    assert entries[-1]["name"] is None and entries[-1]["readings"] == 1
    assert [e["readings"] for e in entries[:3]] == [0, 0, 0]


def test_metadata_keys_this_module_does_not_know_survive_an_ingestion(store_dir, export, tmp_path):
    ingest(SYNTHETIC_CSV, store_dir)
    path = store_dir / METADATA_FILE
    metadata = json.loads(path.read_text(encoding="utf-8"))
    metadata["last_download_success"] = "2030-01-01T00:00:00"
    path.write_text(json.dumps(metadata), encoding="utf-8")
    later = export.iloc[:1].copy()
    later["Date / Time"] = "2030-01-02T10:00:00"
    ingest(write_export(tmp_path / "later.csv", later), store_dir)
    assert read_metadata(store_dir)["last_download_success"] == "2030-01-01T00:00:00"


def test_the_device_type_accumulates_when_the_device_changes(store_dir, export, tmp_path):
    ingest(SYNTHETIC_CSV, store_dir)
    other = export.iloc[:1].copy()
    other["Date / Time"] = "2030-01-02T10:00:00"
    other["Device type"] = "OTHER"
    ingest(write_export(tmp_path / "other.csv", other), store_dir)
    assert read_metadata(store_dir)["device_type"] == "OTHER, SYNTHETIC"


def test_metadata_of_a_store_without_one_is_empty(store_dir):
    assert read_metadata(store_dir) == {}
