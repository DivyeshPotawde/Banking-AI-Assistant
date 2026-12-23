r"""Capture README screenshots by driving the real Streamlit UI with Playwright.

Usage (app must already be running on :8501):
    .\.venv\Scripts\python.exe scripts\capture_screenshots.py

Writes PNGs to docs/screenshots/. The script uses the seeded demo customer
(mobile 9876543210, demo OTP from .env) and CANCELS the cheque-book and
appointment flows before they complete, so it creates no business records.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "screenshots"
OUT.mkdir(parents=True, exist_ok=True)

URL = os.getenv("APP_URL", "http://localhost:8501")
DEMO_MOBILE = "9876543210"
DEMO_OTP = os.getenv("DEMO_OTP", "123456")

MSG = '[data-testid="stChatMessage"]'
INPUT = 'textarea[data-testid="stChatInputTextArea"]'


def shot(page: Page, name: str) -> None:
    path = OUT / name
    page.screenshot(path=str(path), full_page=False)
    print(f"saved {path.relative_to(ROOT)}")


def wait_idle(page: Page, extra_ms: int = 1500) -> None:
    """Wait until Streamlit shows no running indicator."""
    page.wait_for_timeout(800)
    try:
        page.wait_for_selector('[data-testid="stStatusWidget"]', state="detached", timeout=120_000)
    except Exception:
        pass
    page.wait_for_timeout(extra_ms)


def send(page: Page, text: str, settle_ms: int = 2500) -> None:
    before = page.locator(MSG).count()
    box = page.locator(INPUT)
    box.click()
    box.fill(text)
    box.press("Enter")
    # user bubble + assistant bubble
    try:
        page.wait_for_function(
            "(args) => document.querySelectorAll(args.sel).length >= args.n",
            arg={"sel": MSG, "n": before + 2},
            timeout=120_000,
        )
    except Exception:
        print(f"  (timeout waiting for reply to: {text!r})")
    wait_idle(page, settle_ms)


def goto_section(page: Page, label_regex: str) -> None:
    page.locator('section[data-testid="stSidebar"]').get_by_text(re.compile(label_regex)).first.click()
    wait_idle(page, 1500)


def pick_radio(page: Page, text: str) -> None:
    page.get_by_text(text, exact=True).first.click()
    wait_idle(page, 1500)


def scroll_bottom(page: Page) -> None:
    page.evaluate(
        "const m=document.querySelector('section.main, [data-testid=\"stMain\"]');"
        "if(m){m.scrollTo(0,m.scrollHeight);}"
    )
    page.wait_for_timeout(600)


def main() -> int:
    with sync_playwright() as p:
        browser = p.chromium.launch()
        ctx = browser.new_context(viewport={"width": 1440, "height": 900}, device_scale_factor=1.5)
        page = ctx.new_page()
        page.goto(URL, wait_until="networkidle")
        wait_idle(page, 3000)

        # 1. Upload page - LangChain ingestion
        shot(page, "01-upload-documents.png")

        # 2. Upload page - Custom RAG ingestion
        pick_radio(page, "Custom RAG")
        shot(page, "02-upload-custom-rag.png")

        # 3. Chat page with the three-pipeline switch
        goto_section(page, r"Chat$")
        pick_radio(page, "LangGraph")
        shot(page, "03-chat-pipelines.png")

        # 4. RAG answer with citation
        send(page, "What is the home loan APR per the rate sheet?")
        scroll_bottom(page)
        shot(page, "04-rag-citation.png")

        # 5. EMI calculator tool
        send(page, "What is the EMI on a 500000 loan at 8.5% annual rate for 60 months?")
        scroll_bottom(page)
        shot(page, "05-emi-tool.png")

        # 6. Inline OTP login triggered by a protected question
        send(page, "Show me my balance")
        shot(page, "06-login-prompt.png")
        send(page, DEMO_MOBILE)
        send(page, DEMO_OTP)
        send(page, "Savings", settle_ms=6000)
        scroll_bottom(page)
        shot(page, "07-balance-after-login.png")

        # 7. Cheque-book human-in-the-loop confirmation (then cancel)
        send(page, "I need a cheque book")
        scroll_bottom(page)
        shot(page, "08-cheque-book-confirmation.png")
        send(page, "no")

        # 8. Appointment flow first step (then cancel)
        send(page, "Book me an appointment")
        scroll_bottom(page)
        shot(page, "09-appointment-flow.png")
        send(page, "cancel")

        browser.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
