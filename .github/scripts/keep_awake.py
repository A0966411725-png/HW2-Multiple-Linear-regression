"""Open the deployed Streamlit app in a real (headless) browser so it never goes to sleep.
If it is already asleep, press the wake-up button. Streamlit Cloud sometimes answers a few of the
page's JavaScript files with HTTP 500, which leaves the page blank, so a blank page is reloaded and
retried. Fails (non-zero exit) if the app still does not render."""
import re
import sys

from playwright.sync_api import sync_playwright

URL = "https://hw2-mlr-yenkai.streamlit.app/"
MARKER = "King County"  # text shown by problem 1, the default page
ATTEMPTS = 4


def rendered(page):
    return any(MARKER in (f.content() or "") for f in page.frames)


with sync_playwright() as p:
    browser = p.chromium.launch()
    for attempt in range(1, ATTEMPTS + 1):
        page = browser.new_page()  # fresh page, so a failed JS file is fetched again
        page.goto(URL, timeout=120_000)
        page.wait_for_timeout(10_000)
        wake = page.get_by_role("button", name=re.compile("get this app back up", re.I))
        if wake.count():
            print("App was asleep -> waking it up")
            wake.first.click()
            page.wait_for_timeout(5_000)
        for _ in range(30):  # up to ~2.5 minutes for a cold start
            if rendered(page):
                print(f"App is awake and rendering (attempt {attempt}).")
                browser.close()
                sys.exit(0)
            page.wait_for_timeout(5_000)
        print(f"Attempt {attempt}: page did not render, retrying.")
        if attempt == ATTEMPTS:
            page.screenshot(path="keep_awake_failure.png", full_page=True)
        page.close()
    print("App did not render after all attempts (it may need a Reboot from Manage app).")
    browser.close()
    sys.exit(1)
