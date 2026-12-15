"""Tests for download_measurements.py against a fake browser: errors are safe to show, nothing real is contacted."""
# Standard libraries
import os
from pathlib import Path
from unittest.mock import MagicMock

# Third party libraries
import pytest

# Custom libraries
import download_measurements as module
from download_measurements import DownloadError, download_measurements

# Invented values, deliberately not the ones in the developer's real .env (which the module loads on import).
EMAIL, PASSWORD, COUNTRY = "patient@example.test", "pa55-w0rd-example", "Narnia"


@pytest.fixture(autouse=True)
def credentials_and_no_real_portal(monkeypatch):
    """Every test starts with known credentials and cannot launch a real browser by accident."""
    monkeypatch.setenv("ICARE_EMAIL", EMAIL)
    monkeypatch.setenv("ICARE_PASSWORD", PASSWORD)
    monkeypatch.setenv("ICARE_COUNTRY", COUNTRY)

    def __refuse():
        raise AssertionError("a test tried to start a real browser")

    monkeypatch.setattr(module, "sync_playwright", __refuse)


@pytest.fixture
def portal(monkeypatch):
    """A fake Playwright. Returns (page, context, browser); the download writes a small CSV."""
    page = MagicMock()
    page.expect_download.return_value.__exit__.return_value = False   # do not swallow exceptions
    page.expect_download.return_value.__enter__.return_value.value.save_as.side_effect = (
        lambda path: Path(path).write_text("Date / Time;IOP (OD)\n", encoding="utf-8"))
    playwright = MagicMock()
    browser = playwright.chromium.launch.return_value
    context = browser.new_context.return_value
    context.new_page.return_value = page
    manager = MagicMock()
    manager.__enter__.return_value = playwright
    manager.__exit__.return_value = False
    monkeypatch.setattr(module, "sync_playwright", lambda: manager)
    return page, context, browser


# ----------------------------------------------------------------------
# Credentials
# ----------------------------------------------------------------------
@pytest.mark.parametrize("missing", [
    ["ICARE_EMAIL"], ["ICARE_PASSWORD"], ["ICARE_COUNTRY"],
    ["ICARE_EMAIL", "ICARE_PASSWORD", "ICARE_COUNTRY"],
], ids=lambda names: "+".join(n.replace("ICARE_", "").lower() for n in names))
def test_missing_credentials_are_named_and_the_others_are_not_revealed(monkeypatch, tmp_path, missing):
    for name in missing:
        monkeypatch.delenv(name)
    with pytest.raises(DownloadError) as error:
        download_measurements(str(tmp_path / "measurements.csv"))   # the autouse fixture forbids a browser

    message = str(error.value)
    assert all(name in message for name in missing)
    assert not any(value in message for value in (EMAIL, PASSWORD, COUNTRY))


def test_an_empty_credential_counts_as_missing(monkeypatch, tmp_path):
    monkeypatch.setenv("ICARE_PASSWORD", "")
    with pytest.raises(DownloadError, match="ICARE_PASSWORD"):
        download_measurements(str(tmp_path / "measurements.csv"))


# ----------------------------------------------------------------------
# A successful download
# ----------------------------------------------------------------------
def test_a_successful_download_saves_the_file_and_returns_its_path(portal, tmp_path):
    page, context, browser = portal
    output = str(tmp_path / "measurements.csv")

    assert download_measurements(output) == output
    assert os.path.getsize(output) > 0
    page.get_by_role.assert_any_call("textbox", name="Email")
    page.get_by_role.return_value.fill.assert_any_call(EMAIL)
    page.get_by_role.return_value.fill.assert_any_call(PASSWORD)
    context.close.assert_called_once()
    browser.close.assert_called_once()
    page.screenshot.assert_not_called()


# ----------------------------------------------------------------------
# A failure on the portal
# ----------------------------------------------------------------------
def test_a_portal_failure_is_a_download_error_that_does_not_leak_credentials(portal, tmp_path):
    page, _, _ = portal
    # Playwright's call log can quote what was typed, in the first line or in later ones.
    page.goto.side_effect = TimeoutError(
        f"Locator.fill: Timeout 60000ms exceeded for {EMAIL}\n  - fill(\"{PASSWORD}\")\n  - waiting for textbox")

    with pytest.raises(DownloadError) as error:
        download_measurements(str(tmp_path / "measurements.csv"))

    message = str(error.value)
    assert "TimeoutError" in message and "Timeout 60000ms" in message   # still tells what happened
    assert EMAIL not in message and PASSWORD not in message
    assert "***" in message
    assert "waiting for textbox" not in message                         # only the first line is kept


def test_the_original_exception_is_not_chained_because_its_text_may_contain_secrets(portal, tmp_path):
    page, _, _ = portal
    page.goto.side_effect = RuntimeError(f"typed {PASSWORD}")
    with pytest.raises(DownloadError) as error:
        download_measurements(str(tmp_path / "measurements.csv"))
    assert error.value.__cause__ is None
    assert error.value.__suppress_context__


def test_the_failing_page_is_saved_as_a_screenshot_in_the_requested_folder(portal, tmp_path):
    page, _, _ = portal
    page.goto.side_effect = RuntimeError("boom")
    screenshots = tmp_path / "screenshots"
    screenshots.mkdir()

    with pytest.raises(DownloadError) as error:
        download_measurements(str(tmp_path / "measurements.csv"), screenshot_dir=str(screenshots))

    expected = os.path.join(str(screenshots), "download_failure.png")
    page.screenshot.assert_called_once_with(path=expected)
    assert expected in str(error.value)


def test_by_default_the_screenshot_goes_next_to_the_output_file(portal, tmp_path):
    page, _, _ = portal
    page.goto.side_effect = RuntimeError("boom")
    with pytest.raises(DownloadError):
        download_measurements(str(tmp_path / "measurements.csv"))
    page.screenshot.assert_called_once_with(path=os.path.join(str(tmp_path), "download_failure.png"))


def test_a_screenshot_that_cannot_be_taken_does_not_hide_the_real_error(portal, tmp_path):
    page, _, _ = portal
    page.goto.side_effect = RuntimeError("the page crashed")
    page.screenshot.side_effect = RuntimeError("page closed")

    with pytest.raises(DownloadError) as error:
        download_measurements(str(tmp_path / "measurements.csv"))

    assert "the page crashed" in str(error.value)
    assert "screenshot saved" not in str(error.value)


def test_the_browser_is_closed_after_a_failure(portal, tmp_path):
    page, context, browser = portal
    page.goto.side_effect = RuntimeError("boom")
    with pytest.raises(DownloadError):
        download_measurements(str(tmp_path / "measurements.csv"))
    context.close.assert_called_once()
    browser.close.assert_called_once()


def test_a_failure_while_saving_the_download_is_also_a_download_error(portal, tmp_path):
    page, _, _ = portal
    page.expect_download.return_value.__enter__.return_value.value.save_as.side_effect = OSError(
        f"disk full while writing for {EMAIL}")
    with pytest.raises(DownloadError) as error:
        download_measurements(str(tmp_path / "measurements.csv"))
    assert "OSError" in str(error.value) and EMAIL not in str(error.value)
