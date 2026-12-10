"""Record the local application with the installed Chrome browser."""

import subprocess
import tempfile
from pathlib import Path
from urllib.parse import urlencode

from playwright.sync_api import sync_playwright

BASE = "http://127.0.0.1:8000"
QUESTION = "Как обучать модели рассуждать без размеченных цепочек рассуждений?"


def pause(page, milliseconds=1800):
    page.wait_for_timeout(milliseconds)


def search(page):
    page.locator("#question").fill(QUESTION)
    page.locator('select[name="mode"]').select_option("hybrid")
    with page.expect_response(lambda response: "/ask?" in response.url, timeout=180000):
        page.get_by_role("button", name="Найти ответ").click()
    page.wait_for_selector("#sources li", timeout=180000)
    pause(page, 3000)


def record():
    screenshots = Path("docs/screenshots")
    screenshots.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir="docs") as temporary:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(channel="chrome", headless=True)
            context = browser.new_context(
                viewport={"width": 1440, "height": 900},
                record_video_dir=temporary,
                record_video_size={"width": 1440, "height": 900},
            )
            page = context.new_page()
            page.goto(BASE + "/stats", wait_until="networkidle", timeout=180000)
            pause(page)
            page.goto(BASE, wait_until="networkidle", timeout=180000)
            search(page)
            page.screenshot(path=screenshots / "answer.png", full_page=True)
            page.locator('select[name="source_kind"]').select_option("arxiv")
            page.locator('input[name="date_from"]').fill("2026-12-01")
            with page.expect_response(lambda response: "/ask?" in response.url, timeout=180000):
                page.get_by_role("button", name="Найти ответ").click()
            page.wait_for_selector("#sources li", timeout=180000)
            pause(page, 3000)
            page.screenshot(path=screenshots / "filters.png", full_page=True)
            url = page.locator("#sources a").first.get_attribute("href")
            try:
                page.goto(url, wait_until="domcontentloaded", timeout=15000)
                pause(page)
            except Exception:
                pass
            params = urlencode({"q": QUESTION, "mode": "hybrid", "source_kind": "arxiv"})
            page.goto(BASE + "/search?" + params, wait_until="networkidle", timeout=180000)
            pause(page, 3000)
            page.screenshot(path=screenshots / "search-json.png", full_page=True)
            video = page.video.path()
            context.close()
            browser.close()
        subprocess.run(
            [
                "ffmpeg",
                "-y",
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
