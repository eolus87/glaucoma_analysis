"""
Download the home-tonometry CSV report from the iCare clinic portal.

Credentials come from environment variables (a gitignored .env file is loaded
automatically):
    ICARE_EMAIL, ICARE_PASSWORD, ICARE_COUNTRY (country picked on the login page)

Every failure is raised as DownloadError, whose message is safe to show to anyone: it
names what went wrong but never contains a credential or the content of a portal page.
When the portal page fails, a screenshot is saved on this machine to diagnose selector
breakage; it is never part of the error.

Usage:
    uv run python download_measurements.py "<path>\\measurements.csv"
    uv run python download_measurements.py "<path>\\measurements.csv" --headed
"""
# Standard libraries
import argparse
import os
import sys

# Third party libraries
from dotenv import load_dotenv
from playwright.sync_api import sync_playwright

load_dotenv()

LOGIN_URL = "https://europe.clinic.icaretonometer.com/login"
TIMEOUT_MS = 60_000
CREDENTIAL_VARIABLES = ("ICARE_EMAIL", "ICARE_PASSWORD", "ICARE_COUNTRY")


class DownloadError(RuntimeError):
    """The portal download could not be completed. The message never contains credentials."""


def download_measurements(output_path: str, headless: bool = True, screenshot_dir: str = None) -> str:
    """
    Log in to the portal, download the full measurements CSV and save it at `output_path`.

    On a failure while using the portal, a screenshot is saved as download_failure.png in
    `screenshot_dir` (default: the folder of `output_path`). Raises DownloadError.
    """
    email, password, country = __credentials()
    screenshot_dir = screenshot_dir or os.path.dirname(os.path.abspath(output_path))

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=headless)
        context = browser.new_context(accept_downloads=True)
        context.set_default_timeout(TIMEOUT_MS)
        page = context.new_page()
        try:
            page.goto(LOGIN_URL)
            page.locator("svg").first.click()
            page.locator("#react-select-2-input").fill(country[:3].lower())
            page.get_by_text(country, exact=True).click()
            page.get_by_role("textbox", name="Email").fill(email)
            page.get_by_role("textbox", name="Password").fill(password)
            page.get_by_role("button", name="Submit login").click()
            page.get_by_role("button", name="Report").click()
            page.locator(".highcharts-button-symbol").first.click()
            with page.expect_download() as download_info:
                page.get_by_text("Download CSV").click()
            download_info.value.save_as(output_path)
        except Exception as error:
            screenshot = __save_screenshot(page, screenshot_dir)
            # `from None`: the original exception can carry a call log that quotes what was typed.
            raise DownloadError(__failure_message(error, [email, password], screenshot)) from None
        finally:
            context.close()
            browser.close()
    return output_path


def __credentials():
    values = {name: os.environ.get(name) for name in CREDENTIAL_VARIABLES}
    missing = [name for name, value in values.items() if not value]
    if missing:
        raise DownloadError(f"Missing {', '.join(missing)}: set them in the environment (e.g. in a .env file).")
    return tuple(values[name] for name in CREDENTIAL_VARIABLES)


def __save_screenshot(page, folder):
    """Save the failing page next to the data; None if that is not possible."""
    path = os.path.join(folder, "download_failure.png")
    try:
        page.screenshot(path=path)
    except Exception:
        return None
    return path


def __failure_message(error, secrets, screenshot):
    """One line: the kind of failure and the first line of its text, with the secrets masked."""
    lines = str(error).strip().splitlines()
    detail = lines[0] if lines else ""
    for secret in secrets:
        detail = detail.replace(secret, "***")
    message = f"Portal download failed: {type(error).__name__}: {detail}".rstrip(": ")
    if screenshot:
        message += f" (screenshot saved to {screenshot})"
    return message


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output_path", help="Where to save the CSV (e.g. the INPUT_FILE_PATH used by main_local.py)")
    parser.add_argument("--headed", action="store_true", help="Show the browser window (debugging)")
    args = parser.parse_args()
    try:
        print(f"Saved measurements to {download_measurements(args.output_path, headless=not args.headed)}")
    except DownloadError as error:
        sys.exit(str(error))
