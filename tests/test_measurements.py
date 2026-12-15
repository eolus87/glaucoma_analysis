"""Tests for mcp_server/measurements.py: what one get_measurements request returns, with no MCP in the way.

The portal is a fake that copies the synthetic export (or fails) and the clock is fixed, so nothing
here opens a browser or depends on today's date.
"""
# Standard libraries
import json
import shutil
from datetime import datetime
from pathlib import Path

# Third party libraries
import pandas as pd
import pytest

# Custom libraries
import artifacts
from mcp_server.measurements import get_measurements
from store import ingest, read_metadata
from tests.helpers import CORRUPTED_DAY, LAST_READING_DAY, SYNTHETIC_CSV

NOW = datetime(2030, 1, 10, 9, 0)                  # long after the synthetic data ends
IDENTITY_VALUES = ["SYN-0000", "synthetic-patient-0001"]   # the Device name and Patient ID of the synthetic export
DAILY = ("2025-03-01", "2025-04-15")               # 46 days
WEEKLY = ("2025-01-01", "2025-06-30")


class FakePortal:
    def __init__(self, fail_with=None):
        self.calls = 0
        self.fail_with = fail_with

    def __call__(self, output_path):
        self.calls += 1
        if self.fail_with:
            raise self.fail_with
        shutil.copy(SYNTHETIC_CSV, output_path)


@pytest.fixture
def dirs(tmp_path):
    return {"store_dir": tmp_path / "store", "artifacts_dir": tmp_path / "artifacts"}


@pytest.fixture
def full_store(dirs):
    ingest(SYNTHETIC_CSV, dirs["store_dir"])
    return dirs


@pytest.fixture
def ask(full_store, write_config):
    """ask(start, end, eye=..., **overrides): one request against the full store, with a fake portal."""
    config_path = write_config()
    portal = FakePortal()

    def __ask(start, end, eye="both", host="192.168.0.7:8000", **overrides):
        options = {"download": portal, "host": host, "now": lambda: NOW}
        options.update(overrides)
        return get_measurements(full_store["store_dir"], full_store["artifacts_dir"], config_path, start, end, eye, **options)

    __ask.portal = portal
    __ask.dirs = full_store
    return __ask


def readings_in(frame, start, end):
    return frame[(frame["Date / Time"] >= start) & (frame["Date / Time"] < pd.Timestamp(end) + pd.Timedelta(days=1))]


def test_up_to_90_days_gives_one_row_per_day_with_readings(ask, cleaned):
    result = ask(*DAILY)
    assert result["window"]["granularity"] == "day"
    assert (result["window"]["start"], result["window"]["end"]) == DAILY
    for key, frame in zip(("od", "os"), cleaned):
        days = readings_in(frame, *DAILY)["Date / Time"].dt.strftime("%Y-%m-%d").unique()   # independent of the code under test
        assert [row[0] for row in result["summary"][key]] == sorted(days)
    columns = result["summary"]["columns"]
    assert columns[:4] == ["period", "samples", "days", "mean"]
    row = result["summary"]["os"][0]
    day = readings_in(cleaned[1], row[0], row[0])
    assert row[columns.index("samples")] == len(day)
    assert row[columns.index("median")] == round(float(day["IOP"].median()), 1)


def test_longer_than_90_days_gives_weekly_rows_labelled_by_monday(ask):
    result = ask(*WEEKLY)
    assert result["window"]["granularity"] == "week"
    assert result["window"]["start"] == "2024-12-30"                       # the Monday of the week of 2025-01-01
    mondays = [row[0] for row in result["summary"]["os"]]
    assert all(pd.Timestamp(day).weekday() == 0 for day in mondays) and len(mondays) >= 25


def test_the_totals_cover_the_whole_window(ask, cleaned):
    result = ask(*DAILY)
    for key, frame in zip(("od", "os"), cleaned):
        assert result["totals"][key]["samples"] == len(readings_in(frame, *DAILY))
        assert sum(row[1] for row in result["summary"][key]) == result["totals"][key]["samples"]


@pytest.mark.parametrize("eye, other", [("od", "os"), ("os", "od")])
def test_one_eye_returns_only_that_eye_in_the_summary_the_totals_and_the_files(ask, eye, other):
    result = ask(*DAILY, eye=eye)
    assert eye in result["summary"] and other not in result["summary"]
    assert list(result["totals"]) == [eye]
    table = pd.read_csv(__fetch(ask, result, "readings.csv"))
    assert set(table["eye"]) == {eye}
    assert len(table) == result["totals"][eye]["samples"]


def test_the_eye_defaults_to_both_and_is_case_insensitive(ask):
    assert list(ask(*DAILY)["totals"]) == ["od", "os"]
    assert list(ask(*DAILY, eye="OS")["totals"]) == ["os"]
    with pytest.raises(ValueError, match="eye must be one of both, od, os"):
        ask(*DAILY, eye="left")


def test_the_links_point_at_the_files_through_the_host_the_client_used(ask):
    result = ask(*DAILY, host="192.168.0.7:8000")
    links = result["files"]["links"]
    assert sorted(links) == ["readings.csv", "readings.html", "readings.json"]
    artifact_id = links["readings.csv"].split("/")[-2]
    assert links["readings.csv"] == f"http://192.168.0.7:8000/artifacts/{artifact_id}/readings.csv"
    assert all(link.startswith(f"http://192.168.0.7:8000/artifacts/{artifact_id}/") for link in links.values())
    assert artifacts.resolve(ask.dirs["artifacts_dir"], artifact_id, "readings.json") is not None


def test_without_a_host_the_links_are_relative_and_a_bad_host_is_not_used(ask):
    for host in (None, "evil.example/x?y"):
        link = ask(*DAILY, host=host)["files"]["links"]["readings.csv"]
        assert link.startswith("/artifacts/") and "evil" not in link


def test_the_files_hold_exactly_the_readings_the_summary_counts(ask, cleaned):
    result = ask(*DAILY)
    table = pd.read_csv(__fetch(ask, result, "readings.csv"))
    document = json.loads(__fetch(ask, result, "readings.json").read_text(encoding="utf-8"))
    assert len(table) == len(document["rows"]) == sum(t["samples"] for t in result["totals"].values())
    assert list(table.columns) == document["columns"]
    assert document["data_as_of"] == result["data_as_of"]
    assert document["dictionaries"] == result["dictionaries"]
    expected_od = readings_in(cleaned[0], *DAILY)
    assert sorted(table[table["eye"] == "od"]["iop"]) == sorted(expected_od["IOP"].astype(int))


def test_the_cleaning_of_the_config_is_applied(ask):
    day = pd.Timestamp("20" + CORRUPTED_DAY).strftime("%Y-%m-%d")               # an excluded day in the config
    result = ask(day, day)
    assert result["totals"]["od"]["samples"] == 0 and result["totals"]["os"]["samples"] == 0
    assert result["cleaning"]["excluded_days"] == [CORRUPTED_DAY]
    assert result["cleaning"]["iop_limits"]["od"] == {"min": 5, "max": 40}


def test_a_window_without_readings_has_no_files_and_says_so(ask):
    result = ask("2020-01-01", "2020-01-31")
    assert result["files"] is None
    assert "There are no readings in this window." in result["warnings"]
    assert result["summary"]["os"] == []


def test_a_covered_request_does_not_contact_the_portal(ask):
    result = ask(*DAILY)
    assert ask.portal.calls == 0
    assert result["refresh"]["status"] == "covered"
    assert result["data_as_of"] == LAST_READING_DAY and result["warnings"] == []


def test_an_end_date_in_the_future_is_moved_to_today_and_the_result_says_so(ask):
    result = ask("2026-06-01", "2030-02-01")
    assert result["window"]["end_date_moved_to_today"] is True
    assert "end_date was in the future, so it was set to today, 2030-01-10." in result["warnings"]
    assert ask.portal.calls == 1                                # today is beyond the data, so the portal was asked
    assert any("no readings after" in warning for warning in result["warnings"])
    assert result["window"]["end"] == LAST_READING_DAY          # a weekly window never goes past the last reading
    assert result["request"]["end_date"] == "2030-02-01"        # what was asked is still shown


def test_a_future_end_does_not_cause_a_login_when_the_history_is_current_up_to_today(ask):
    on_the_last_day = lambda: datetime(2026, 6, 30, 22, 0)       # the day of the last reading
    result = ask("2026-06-20", "2026-07-15", now=on_the_last_day)
    assert ask.portal.calls == 0 and result["refresh"]["status"] == "covered"
    assert result["window"]["end"] == LAST_READING_DAY           # the days after today were never asked for
    assert result["window"]["end_date_moved_to_today"] is True and result["data_as_of"] == LAST_READING_DAY
    assert not any("local history ends" in warning for warning in result["warnings"])


def test_a_request_ending_today_is_not_moved(ask):
    assert ask("2026-06-01", "2030-01-10")["window"]["end_date_moved_to_today"] is False


def test_a_failed_portal_is_a_warning_and_the_local_history_still_answers(dirs, write_config):
    export = pd.read_csv(SYNTHETIC_CSV, sep=";", dtype=str, keep_default_na=False)
    part = dirs["store_dir"].parent / "part.csv"
    export.iloc[:5000].to_csv(part, sep=";", index=False)
    ingest(part, dirs["store_dir"])
    portal = FakePortal(fail_with=RuntimeError("password hunter2 rejected"))
    result = get_measurements(dirs["store_dir"], dirs["artifacts_dir"], write_config(), "2025-03-01", "2025-12-01",
                              download=portal, now=lambda: NOW)
    assert result["refresh"]["status"] == "failed" and portal.calls == 1
    assert result["totals"]["os"]["samples"] > 0
    assert result["data_as_of"] == pd.Timestamp(read_metadata(dirs["store_dir"])["last_reading"]).date().isoformat()
    assert any("could not be used" in warning for warning in result["warnings"])
    assert "hunter2" not in json.dumps(result)                  # the text of an unexpected error is never shown


def test_an_empty_history_with_a_failing_portal_is_a_warning_not_a_crash(dirs, write_config):
    result = get_measurements(dirs["store_dir"], dirs["artifacts_dir"], write_config(), "2025-03-01", "2025-03-31",
                              download=FakePortal(fail_with=RuntimeError("down")), now=lambda: NOW)
    assert result["data_as_of"] is None and result["files"] is None
    assert result["totals"]["od"]["samples"] == 0


@pytest.mark.parametrize("start, end, message", [
    ("2025-04-15", "2025-03-01", "end_date .* is before start_date"),
    ("2030-02-01", "2030-03-01", "start_date .* is in the future"),
    ("2025-3-1", "2025-03-05", "start_date must be a date written YYYY-MM-DD"),
    ("2025-03-01T10:00", "2025-03-05", "start_date must be a date written YYYY-MM-DD"),
    ("2025-03-01", "yesterday", "end_date must be a date written YYYY-MM-DD"),
    ("2025-02-30", "2025-03-05", "start_date must be a date written YYYY-MM-DD"),
    ("", "2025-03-05", "start_date must be a date written YYYY-MM-DD"),
])
def test_a_request_that_cannot_be_answered_is_refused_with_a_reason(ask, start, end, message):
    with pytest.raises(ValueError, match=message):
        ask(start, end)
    assert ask.portal.calls == 0                                # a bad request never reaches the portal


def test_the_dictionaries_and_formats_travel_with_the_result(ask):
    result = ask(*DAILY)
    assert [entry["code"] for entry in result["dictionaries"]["postures"]] == ["S", "R", "L"]
    assert [entry["code"] for entry in result["dictionaries"]["qualities"]] == [0, 1, 2]
    assert result["device_type"] == "SYNTHETIC"
    assert set(result["format"]["summary"]) >= set(result["summary"]["columns"]) - {"pct_above_18", "pct_above_21"}
    assert "iop" in result["format"]["readings"]


def test_nothing_that_identifies_the_patient_or_the_device_is_in_the_result_or_the_files(ask):
    result = ask(*DAILY)
    everything = json.dumps(result) + "".join(
        __fetch(ask, result, name).read_text(encoding="utf-8") for name in result["files"]["links"])
    for value in IDENTITY_VALUES:
        assert value not in everything


def test_the_result_is_plain_json(ask):
    assert json.loads(json.dumps(ask(*WEEKLY))) is not None     # no NaN, Timestamp or numpy value slips through


def __fetch(ask, result, name):
    artifact_id = result["files"]["links"][name].split("/")[-2]
    return Path(artifacts.resolve(ask.dirs["artifacts_dir"], artifact_id, name))
