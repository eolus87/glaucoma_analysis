"""
Download the home-tonometry CSV report from the iCare clinic portal.

Credentials come from environment variables (a gitignored .env file is loaded
automatically):
    ICARE_EMAIL, ICARE_PASSWORD, ICARE_COUNTRY (country picked on the login page)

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


def download_measurements(output_path: str, headless: bool = True) -> str:
    email = os.environ.get("ICARE_EMAIL")
    password = os.environ.get("ICARE_PASSWORD")
    country = os.environ.get("ICARE_COUNTRY")
    if not email or not password or not country:
        sys.exit("Set ICARE_EMAIL, ICARE_PASSWORD and ICARE_COUNTRY (e.g. in a .env file).")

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
        except Exception:
            failure_png = os.path.join(os.path.dirname(os.path.abspath(output_path)), "download_failure.png")
            page.screenshot(path=failure_png)
            print(f"Download failed; screenshot saved to {failure_png}", file=sys.stderr)
            raise
        finally:
            context.close()
            browser.close()
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output_path", help="Where to save the CSV (e.g. the INPUT_FILE_PATH used by main_local.py)")
    parser.add_argument("--headed", action="store_true", help="Show the browser window (debugging)")
    args = parser.parse_args()
    print(f"Saved measurements to {download_measurements(args.output_path, headless=not args.headed)}")
