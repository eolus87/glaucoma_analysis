"""Decides when the server has to go back to the portal, and does it.

Every tool calls `ensure_fresh` with the last day it needs. The store answers when it already
holds a reading on that day or later. Otherwise the portal is asked for the full history,
subject to two waits: after a successful download no new login for 24 hours, and after a
failed one none for 1 hour. The attempt that happened last decides which wait applies.

Only dates matter here, never times of day: a request for "up to today" is covered as soon as
the store holds any reading from today, so evening readings arrive with the next day's download.

If the portal cannot be used the local history is still served, with a warning and the date it
is current up to (`data_as_of`).

The browser behind `download` uses Playwright's sync API, which cannot run inside an event loop,
so a server must call `ensure_fresh` from a worker thread.
"""
# Standard libraries
import logging
import tempfile
import threading
from datetime import datetime, timedelta
from pathlib import Path

# Third party libraries
import pandas as pd

# Custom libraries
from store.store import ingest, read_metadata, update_metadata

logger = logging.getLogger(__name__)

SUCCESS_COOLDOWN = timedelta(hours=24)   # no new login this long after a successful download
FAILURE_COOLDOWN = timedelta(hours=1)    # no new login this long after a failed one

# One download at a time: concurrent requests share it instead of opening several browsers.
REFRESH_LOCK = threading.Lock()


def ensure_fresh(store_dir, end_date, download, now=datetime.now, on_progress=None, safe_errors=()):
    """Make sure the store can answer a request that ends on `end_date`, downloading only if it must.

    `download(output_path)` must write the portal's full export to `output_path` and raise if it
    cannot. `now()` is the clock. `on_progress(done, total, message)` is called around the
    download. Only the text of exceptions in `safe_errors` is ever shown or stored; for any other
    exception just its class name is, because its text could contain credentials.

    Returns {'status', 'data_as_of', 'warning', 'next_attempt_after'}:
    - status 'covered': the store already had the data, the portal was not contacted.
    - status 'refreshed': the portal was used and the store updated (with a warning if it still
      holds nothing as recent as `end_date`).
    - status 'waiting': the data is missing, but a wait since the last attempt forbids a login now.
    - status 'failed': the download or the merge failed.
    `data_as_of` is the date of the last stored reading (None if the store is empty).
    """
    end = pd.Timestamp(end_date).date()
    if __covers(read_metadata(store_dir), end):
        return __result("covered", store_dir)
    with REFRESH_LOCK:
        metadata = read_metadata(store_dir)          # another request may have refreshed while this one waited
        if __covers(metadata, end):
            return __result("covered", store_dir)
        moment = now()
        allowed_from = __next_attempt_allowed(metadata)
        if allowed_from is not None and moment < allowed_from:
            warning = f"The portal was used recently, so it is not contacted again before {allowed_from.isoformat(timespec='minutes')}."
            return __result("waiting", store_dir, warning, allowed_from)
        return __download(store_dir, end, download, moment, on_progress, safe_errors)


def __covers(metadata, end):
    last_reading = metadata.get("last_reading")
    return last_reading is not None and pd.Timestamp(last_reading).date() >= end


def __next_attempt_allowed(metadata):
    """When a new login may happen, judged by the most recent attempt; None if there is no wait."""
    attempts = []
    if metadata.get("last_download_success"):
        attempts.append((datetime.fromisoformat(metadata["last_download_success"]), SUCCESS_COOLDOWN))
    if metadata.get("last_download_failure"):
        attempts.append((datetime.fromisoformat(metadata["last_download_failure"]), FAILURE_COOLDOWN))
    if not attempts:
        return None
    moment, cooldown = max(attempts, key=lambda attempt: attempt[0])
    return moment + cooldown


def __download(store_dir, end, download, moment, on_progress, safe_errors):
    progress = on_progress or (lambda *args: None)
    progress(0, 2, "Downloading the measurements from the portal")
    # The export holds identity columns: it lives in a temporary folder that is always removed.
    with tempfile.TemporaryDirectory() as folder:
        raw_path = Path(folder) / "measurements.csv"
        try:
            download(str(raw_path))
            progress(1, 2, "Merging the new readings into the local history")
            ingested = ingest(raw_path, store_dir, delete_raw=True)
        except Exception as error:
            reason = str(error).splitlines()[0] if isinstance(error, safe_errors) and str(error) else type(error).__name__
            logger.warning("Portal refresh failed: %s", reason)
            update_metadata(store_dir, last_download_failure=moment.isoformat(), last_download_error=reason)
            allowed_from = moment + FAILURE_COOLDOWN
            warning = f"The portal could not be used ({reason}). Showing the local history; the portal is not contacted again before {allowed_from.isoformat(timespec='minutes')}."
            return __result("failed", store_dir, warning, allowed_from)
    update_metadata(store_dir, last_download_success=moment.isoformat(), last_download_error=None)
    progress(2, 2, "Local history updated")
    logger.info("Portal refresh done: %s", ingested)
    result = __result("refreshed", store_dir)
    if not __covers(read_metadata(store_dir), end):
        result["warning"] = f"The portal has no readings after {result['data_as_of']}."
    return result


def __result(status, store_dir, warning=None, next_attempt_after=None):
    last_reading = read_metadata(store_dir).get("last_reading")
    return {
        "status": status,
        "data_as_of": pd.Timestamp(last_reading).date().isoformat() if last_reading else None,
        "warning": warning,
        "next_attempt_after": next_attempt_after.isoformat(timespec="minutes") if next_attempt_after else None,
    }
