"""
Screenshots of every viewer page for the documentation (docs/images/viewer_<page>.png).

Start the viewer on a finished run, then point this script at it:

    diffgrammar view tutorials/hepg2_vs_k562/config.toml        # on the machine with the run
    python docs/screenshots.py http://localhost:8501            # where a browser is: pip install playwright,
                                                                # then playwright install chromium

Each page is opened by its address (?page=...), left to finish rendering, and captured at its full height.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from urllib.parse import quote

PAGES = ['Summary', 'Families', 'Co-occurrence', 'Pair effects', 'Effects']
OUT = Path(__file__).resolve().parent / 'images'


def settle(page, timeout: float = 600.0, quiet: float = 3.0):
    """Wait until Streamlit has shown no running indicator for `quiet` seconds."""
    page.wait_for_selector('[data-testid="stApp"]', timeout=timeout * 1000)
    start = calm = time.time()
    while time.time() - start < timeout:
        running = page.locator('[data-testid="stStatusWidget"]').count() > 0
        if running:
            calm = time.time()
        elif time.time() - calm >= quiet:
            return
        time.sleep(0.5)
    raise TimeoutError(f'the page was still rendering after {timeout:.0f} s')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('url', nargs='?', default='http://localhost:8501')
    ap.add_argument('--width', type=int, default=1440)
    ap.add_argument('--max-height', type=int, default=4000)
    ap.add_argument('--pages', nargs='*', default=PAGES)
    a = ap.parse_args()
    from playwright.sync_api import sync_playwright

    OUT.mkdir(exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={'width': a.width, 'height': 1000}, device_scale_factor=2)
        for name in a.pages:
            page.goto(f"{a.url.rstrip('/')}/?page={quote(name)}")
            settle(page)
            height = page.evaluate("""() => Math.max(...[...document.querySelectorAll(
                '[data-testid="stMain"], [data-testid="stAppViewContainer"], section.main')].map(e => e.scrollHeight),
                document.body.scrollHeight)""")
            page.set_viewport_size({'width': a.width, 'height': min(int(height), a.max_height)})
            settle(page, quiet=1.0)
            f = OUT / f"viewer_{name.lower().replace(' ', '_').replace('-', '')}.png"
            page.screenshot(path=str(f))
            print(f'{name}: {f}')
            page.set_viewport_size({'width': a.width, 'height': 1000})
        browser.close()


if __name__ == '__main__':
    main()
