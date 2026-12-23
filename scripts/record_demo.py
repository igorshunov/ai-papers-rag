"""Record the local application with the installed Chrome browser."""

import subprocess
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import urlencode

import httpx
from playwright.sync_api import sync_playwright

BASE = "http://127.0.0.1:8000"
QUESTION = "обнаружение галлюцинаций больших языковых моделей"


def pause(page):
    page.wait_for_timeout(4000)


def submit(page):
    with page.expect_response(lambda response: "/ask?" in response.url, timeout=180000) as pending:
        page.get_by_role("button", name="Найти ответ").click()
    if not pending.value.ok:
        raise RuntimeError(f"Search failed: {pending.value.status}")
    page.wait_for_selector("#sources li", timeout=180000)


def show_initial_search(page, screenshots):
    page.goto(BASE, wait_until="networkidle", timeout=180000)
    page.wait_for_function("!document.querySelector('#stats').textContent.includes('Загружаем')")
    pause(page)
    page.locator("#stats").hover()
    pause(page)
    page.locator("#question").fill(QUESTION)
    pause(page)
    page.locator('select[name="mode"]').select_option("hybrid")
    pause(page)
    submit(page)
    pause(page)
    page.screenshot(path=screenshots / "answer.png", full_page=True)
    page.locator(".result-heading").scroll_into_view_if_needed()
    pause(page)
    page.locator("#fragments article").first.scroll_into_view_if_needed()
    pause(page)
    page.locator("#sources a").first.scroll_into_view_if_needed()
    pause(page)


def show_filters(page, screenshots):
    page.locator('select[name="source_kind"]').scroll_into_view_if_needed()
    page.locator('select[name="source_kind"]').select_option("arxiv")
    pause(page)
    date_from = (datetime.now(UTC) - timedelta(days=14)).date().isoformat()
    page.locator('input[name="date_from"]').fill(date_from)
    pause(page)
    submit(page)
    pause(page)
    page.screenshot(path=screenshots / "filters.png", full_page=True)
    page.locator(".result-heading").scroll_into_view_if_needed()
    pause(page)
    page.locator("#sources a").first.scroll_into_view_if_needed()
    pause(page)


def show_source_and_json(page, screenshots):
    url = page.locator("#sources a").first.get_attribute("href")
    response = page.goto(url, wait_until="domcontentloaded", timeout=15000)
    if not response or not response.ok:
        raise RuntimeError("The source page could not be opened")
    print(f"Opened source HTTP {response.status}: {url}", flush=True)
    pause(page)
    page.mouse.wheel(0, 400)
    pause(page)
    params = urlencode({"q": QUESTION, "mode": "hybrid", "source_kind": "arxiv"})
    page.goto(BASE + "/search?" + params, wait_until="networkidle", timeout=180000)
    pause(page)
    page.screenshot(path=screenshots / "search-json.png", full_page=True)
    page.mouse.wheel(0, 400)
    pause(page)


def record():
    screenshots = Path("docs/screenshots")
    screenshots.mkdir(parents=True, exist_ok=True)
    httpx.get(BASE + "/stats", timeout=180).raise_for_status()
    with tempfile.TemporaryDirectory(dir="docs") as temporary:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)  # windowless chrome-headless-shell
            context = browser.new_context(
                viewport={"width": 1440, "height": 900},
                record_video_dir=temporary,
                record_video_size={"width": 1440, "height": 900},
            )
            page = context.new_page()
            show_initial_search(page, screenshots)
            show_filters(page, screenshots)
            show_source_and_json(page, screenshots)
            video = page.video.path()
            context.close()
            browser.close()
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-ss",
                "1",
                "-i",
                str(video),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "docs/demo.mp4",
            ],
            check=True,
        )


if __name__ == "__main__":
    record()
