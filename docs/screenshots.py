"""
Screenshots of every viewer page for the documentation (docs/images/viewer_<page>.png).

Start the viewer on a finished run, then point this script at it:

    diffgrammar view tutorials/hepg2_vs_k562/config.toml        # on the machine with the run
    python docs/screenshots.py http://localhost:8501            # where a browser is: pip install playwright,
                                                                # then playwright install chromium

Each page is opened by its address (?page=...) in one fixed window, left to finish rendering, and cropped below its
last visible element. Pages open in their default state; the images in docs/images were taken with the HNF4 family
opened on Families and HNF4 against FOXA on Effects.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from urllib.parse import quote

PAGES = ['Summary', 'Families', 'Co-occurrence', 'Pair effects', 'Effects']
OUT = Path(__file__).resolve().parent / 'images'
HIDE = ('[data-testid="stToolbar"], [data-testid="stDecoration"], [data-testid="stStatusWidget"] '
        '{ visibility: hidden !important; }')        # Streamlit's own toolbar is not part of the viewer
BOTTOM = """() => {
    const ids = ['stMarkdownContainer', 'stCaptionContainer', 'stImage', 'stVegaLiteChart', 'stExpander', 'stDataFrame',
                 'stIFrame', 'stAlertContainer', 'stButtonGroup', 'stRadio', 'stMultiSelect', 'stSelectbox',
                 'stNumberInput', 'stTabs', 'stHeading', 'stTable'];
    const els = [...document.querySelectorAll(ids.map(i => `[data-testid="${i}"]`).join(', '))].filter(e => {
        const r = e.getBoundingClientRect(), d = e.closest('details');
        return r.height > 2 && r.width > 2 && !(d && !d.open && !e.matches('[data-testid="stExpander"]'));
    });
    return Math.max(...els.map(e => e.getBoundingClientRect().bottom));
}"""


def settle(page, quiet: float = 3.0, timeout: float = 600.0):
    """Wait until Streamlit has shown no running indicator or spinner for `quiet` seconds."""
    page.wait_for_selector('[data-testid="stApp"]', timeout=timeout * 1000)
    start = calm = time.time()
    while time.time() - start < timeout:
        if page.locator('[data-testid="stStatusWidget"] *, [data-testid="stSpinner"]').count():
            calm = time.time()
        elif time.time() - calm >= quiet:
            return
        time.sleep(0.5)
    raise TimeoutError(f'the page was still rendering after {timeout:.0f} s')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('url', nargs='?', default='http://localhost:8501')
    ap.add_argument('--width', type=int, default=1400)
    ap.add_argument('--height', type=int, default=2600, help='the window; a page taller than it is cut at it')
    ap.add_argument('--pages', nargs='*', default=PAGES)
    a = ap.parse_args()
    from playwright.sync_api import sync_playwright

    OUT.mkdir(exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={'width': a.width, 'height': a.height}, device_scale_factor=2)
        for name in a.pages:
            page.goto(f"{a.url.rstrip('/')}/?page={quote(name)}")
            settle(page)
            page.add_style_tag(content=HIDE)
            time.sleep(0.5)
            bottom = page.evaluate(BOTTOM)
            f = OUT / f"viewer_{name.lower().replace(' ', '_').replace('-', '')}.png"
            page.screenshot(path=str(f), clip={'x': 0, 'y': 0, 'width': a.width,
                                               'height': min(int(bottom) + 40, a.height)})
            print(f'{name}: {f}')
        browser.close()


if __name__ == '__main__':
    main()
