"""Tests for store/refresh.py: when the portal is contacted, the waits, failures and concurrency.

Nothing here touches a browser: the downloader is a fake that copies the synthetic export (or
fails), and the clock is a list of moments the test controls.
"""
# Standard libraries
import logging
import shutil
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

# Third party libraries
import pandas as pd
import pytest

# Custom libraries
import store.refresh as refresh_module
from store import ensure_fresh, ingest, load, read_metadata
from tests.helpers import SYNTHETIC_CSV

T0 = datetime(2030, 1, 10, 9, 0)           # an arbitrary "now", long after the synthetic data
LAST_DAY = "2026-06-30"                     # last reading day of the synthetic export
AFTER_LAST_DAY = "2026-07-15"               # a request the full export cannot cover either
OLD_PART = 5000                             # rows of the export held by the store before a refresh
SUCCESS_COOLDOWN = timedelta(hours=24)      # the agreed waits, written out here on purpose: tests must not
FAILURE_COOLDOWN = timedelta(hours=1)       # read them from the code they check


class FakePortal:
    """A downloader that copies the synthetic export, or fails, and remembers what it was asked."""

    def __init__(self, fail_with=None, delay=0.0, source=SYNTHETIC_CSV):
        self.calls = []
        self.fail_with = fail_with
        self.delay = delay
        self.source = source

    def __call__(self, output_path):
        self.calls.append(output_path)
        time.sleep(self.delay)
        if self.fail_with:
            raise self.fail_with
        shutil.copy(self.source, output_path)


@pytest.fixture
def store_dir(tmp_path):
    return tmp_path / "store"


@pytest.fixture
def old_store(store_dir, tmp_path):
    """A store holding the first part of the export: it ends well before LAST_DAY."""
    export = pd.read_csv(SYNTHETIC_CSV, sep=";", dtype=str, keep_default_na=False)
    part = tmp_path / "part.csv"
    export.iloc[:OLD_PART].to_csv(part, sep=";", index=False)
    ingest(part, store_dir)
    return store_dir


def last_day(store_dir):
    return read_metadata(store_dir)["last_reading"][:10]


def clock(*moments):
    """A clock that returns the given moments one after the other."""
    queue = list(moments)
    return lambda: queue.pop(0)


# ----------------------------------------------------------------------
# when the store is enough
# ----------------------------------------------------------------------
def test_a_request_the_store_covers_does_not_touch_the_portal(old_store):
    portal = FakePortal()
    result = ensure_fresh(old_store, last_day(old_store), portal, now=clock())
    assert portal.calls == []
    assert result == {"status": "covered", "data_as_of": last_day(old_store), "warning": None, "next_attempt_after": None}


def test_an_earlier_end_date_is_covered_too(old_store):
    portal = FakePortal()
    assert ensure_fresh(old_store, "2025-01-05", portal, now=clock())["status"] == "covered"
    assert portal.calls == []


def test_only_the_date_counts_not_the_time_of_day(old_store):
    portal = FakePortal()
    late_that_day = datetime.fromisoformat(last_day(old_store) + "T23:59:59")
    assert ensure_fresh(old_store, late_that_day, portal, now=clock())["status"] == "covered"
    day_after = pd.Timestamp(last_day(old_store)) + pd.Timedelta(days=1)
    ensure_fresh(old_store, day_after, portal, now=clock(T0))
    assert len(portal.calls) == 1


# ----------------------------------------------------------------------
# downloading
# ----------------------------------------------------------------------
def test_a_gap_triggers_one_download_that_updates_the_store(old_store):
    portal = FakePortal()
    result = ensure_fresh(old_store, LAST_DAY, portal, now=clock(T0))
    assert len(portal.calls) == 1
    assert (result["status"], result["data_as_of"], result["warning"]) == ("refreshed", LAST_DAY, None)
    assert sum(len(df) for df in load(old_store)) == 8670
    assert read_metadata(old_store)["last_download_success"] == T0.isoformat()


def test_an_empty_store_downloads_the_history(store_dir):
    portal = FakePortal()
    result = ensure_fresh(store_dir, "2025-03-01", portal, now=clock(T0))
    assert (len(portal.calls), result["status"], result["data_as_of"]) == (1, "refreshed", LAST_DAY)


def test_the_raw_export_never_outlives_the_refresh(old_store):
    portal = FakePortal()
    ensure_fresh(old_store, LAST_DAY, portal, now=clock(T0))
    assert not Path(portal.calls[0]).exists() and not Path(portal.calls[0]).parent.exists()


def test_a_portal_with_nothing_newer_is_reported_as_such(old_store):
    result = ensure_fresh(old_store, AFTER_LAST_DAY, FakePortal(), now=clock(T0))
    assert result["status"] == "refreshed" and result["data_as_of"] == LAST_DAY
    assert result["warning"] == f"The portal has no readings after {LAST_DAY}."


def test_progress_is_reported_around_the_download_and_not_when_nothing_is_downloaded(old_store):
    seen = []
    ensure_fresh(old_store, LAST_DAY, FakePortal(), now=clock(T0), on_progress=lambda *args: seen.append(args))
    assert [(done, total) for done, total, _ in seen] == [(0, 2), (1, 2), (2, 2)]
    assert all(message for _, _, message in seen)
    seen.clear()
    ensure_fresh(old_store, LAST_DAY, FakePortal(), now=clock(), on_progress=lambda *args: seen.append(args))
    assert seen == []


# ----------------------------------------------------------------------
# the waits between logins
# ----------------------------------------------------------------------
def test_after_a_successful_download_the_portal_is_left_alone_for_24_hours(old_store):
    portal = FakePortal()
    ensure_fresh(old_store, AFTER_LAST_DAY, portal, now=clock(T0))
    just_before = T0 + SUCCESS_COOLDOWN - timedelta(minutes=1)
    result = ensure_fresh(old_store, AFTER_LAST_DAY, portal, now=clock(just_before))
    assert len(portal.calls) == 1
    assert result["status"] == "waiting" and result["next_attempt_after"] == (T0 + SUCCESS_COOLDOWN).isoformat(timespec="minutes")
    assert result["data_as_of"] == LAST_DAY and "not contacted again" in result["warning"]
    ensure_fresh(old_store, AFTER_LAST_DAY, portal, now=clock(T0 + SUCCESS_COOLDOWN))   # exactly 24 hours: allowed
    assert len(portal.calls) == 2


def test_after_a_failed_download_the_portal_is_retried_after_one_hour(old_store):
    portal = FakePortal(fail_with=RuntimeError("down"))
    ensure_fresh(old_store, LAST_DAY, portal, now=clock(T0))
    ensure_fresh(old_store, LAST_DAY, portal, now=clock(T0 + FAILURE_COOLDOWN - timedelta(minutes=1)))
    assert len(portal.calls) == 1
    ensure_fresh(old_store, LAST_DAY, portal, now=clock(T0 + FAILURE_COOLDOWN))
    assert len(portal.calls) == 2


def test_the_most_recent_attempt_decides_which_wait_applies(old_store):
    portal = FakePortal(fail_with=RuntimeError("down"))
    ensure_fresh(old_store, AFTER_LAST_DAY, portal, now=clock(T0))                       # fails
    portal.fail_with = None
    one_hour = T0 + FAILURE_COOLDOWN
    ensure_fresh(old_store, AFTER_LAST_DAY, portal, now=clock(one_hour))                 # succeeds
    assert len(portal.calls) == 2
    two_hours = T0 + timedelta(hours=2)                                                  # failure wait over, success wait not
    assert ensure_fresh(old_store, AFTER_LAST_DAY, portal, now=clock(two_hours))["status"] == "waiting"
    assert len(portal.calls) == 2


def test_a_failure_after_an_old_success_only_waits_one_hour(old_store):
    portal = FakePortal()
    ensure_fresh(old_store, AFTER_LAST_DAY, portal, now=clock(T0))                       # succeeds
    portal.fail_with = RuntimeError("down")
    failed_at = T0 + timedelta(hours=30)
    ensure_fresh(old_store, AFTER_LAST_DAY, portal, now=clock(failed_at))                # fails
    portal.fail_with = None
    soon = ensure_fresh(old_store, AFTER_LAST_DAY, portal, now=clock(failed_at + timedelta(minutes=30)))
    assert soon["status"] == "waiting" and len(portal.calls) == 2        # the fresh failure counts, not the old success
    ensure_fresh(old_store, AFTER_LAST_DAY, portal, now=clock(failed_at + FAILURE_COOLDOWN))
    assert len(portal.calls) == 3


# ----------------------------------------------------------------------
# failures
# ----------------------------------------------------------------------
def test_a_failed_download_serves_the_local_data_with_a_warning(old_store):
    before = last_day(old_store)
    result = ensure_fresh(old_store, LAST_DAY, FakePortal(fail_with=RuntimeError("down")), now=clock(T0))
    assert (result["status"], result["data_as_of"]) == ("failed", before)
    assert "RuntimeError" in result["warning"] and "local history" in result["warning"]
    assert result["next_attempt_after"] == (T0 + FAILURE_COOLDOWN).isoformat(timespec="minutes")
    assert sum(len(df) for df in load(old_store)) == OLD_PART
    assert read_metadata(old_store)["last_download_failure"] == T0.isoformat()


def test_a_failure_with_an_empty_store_says_there_is_no_data(store_dir):
    result = ensure_fresh(store_dir, "2025-03-01", FakePortal(fail_with=RuntimeError("down")), now=clock(T0))
    assert (result["status"], result["data_as_of"]) == ("failed", None)


def test_the_text_of_an_unexpected_error_is_never_shown_stored_or_logged(old_store, caplog):
    portal = FakePortal(fail_with=RuntimeError("password hunter2 rejected"))
    with caplog.at_level(logging.DEBUG):
        result = ensure_fresh(old_store, LAST_DAY, portal, now=clock(T0))
    everything = [result["warning"], (old_store / "metadata.json").read_text(encoding="utf-8"), caplog.text]
    assert not [text for text in everything if "hunter2" in text]
    assert "RuntimeError" in result["warning"]


def test_the_text_of_an_error_the_caller_vouches_for_is_shown(old_store):
    class PortalError(RuntimeError):
        pass
    portal = FakePortal(fail_with=PortalError("The portal rejected the login.\nsecond line"))
    result = ensure_fresh(old_store, LAST_DAY, portal, now=clock(T0), safe_errors=(PortalError,))
    assert "The portal rejected the login." in result["warning"] and "second line" not in result["warning"]
    assert read_metadata(old_store)["last_download_error"] == "The portal rejected the login."


def test_a_file_that_is_not_an_export_counts_as_a_failure_and_is_removed(old_store, tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("a;b\n1;2\n", encoding="utf-8")
    portal = FakePortal(source=bad)
    result = ensure_fresh(old_store, LAST_DAY, portal, now=clock(T0))
    assert (result["status"], sum(len(df) for df in load(old_store))) == ("failed", OLD_PART)
    assert not Path(portal.calls[0]).parent.exists()


def test_a_success_clears_the_recorded_error(old_store):
    portal = FakePortal(fail_with=RuntimeError("down"))
    ensure_fresh(old_store, AFTER_LAST_DAY, portal, now=clock(T0))
    assert read_metadata(old_store)["last_download_error"] == "RuntimeError"
    portal.fail_with = None
    ensure_fresh(old_store, AFTER_LAST_DAY, portal, now=clock(T0 + FAILURE_COOLDOWN))
    assert read_metadata(old_store)["last_download_error"] is None


# ----------------------------------------------------------------------
# concurrency
# ----------------------------------------------------------------------
def test_simultaneous_requests_share_one_download(old_store):
    portal = FakePortal(delay=0.4)
    results = []
    moments = clock(T0, T0)

    def request():
        results.append(ensure_fresh(old_store, LAST_DAY, portal, now=moments))
    threads = [threading.Thread(target=request) for _ in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(portal.calls) == 1
    assert sorted(result["status"] for result in results) == ["covered", "covered", "refreshed"]
    assert {result["data_as_of"] for result in results} == {LAST_DAY}
