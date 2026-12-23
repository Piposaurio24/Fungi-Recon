"""Check the browser app in a real browser (Edge) before and after deploying.

The Node check (web/check/accuracy.mjs) measures accuracy but runs the model without the page's
worker. This script opens the page, identifies photos one after another and fails on any error.
The photos include a 4000 x 3000 photo, a PNG, and photos of deadly species, which must show the
deadly-species warning. It also fails if the "never eat" notice is missing or if a result card ever
says "edible" / "comestible". With --screenshots DIR it saves what each language looks like.

Usage:
    python tools/serve_web.py &                       # local copy of web/
    python tools/check_web.py                         # http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import re
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd
from PIL import Image
from playwright.sync_api import sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from paths import IMAGES_DIR, PROCESSED, SPLITS_CSV  # noqa: E402

EDIBLE = re.compile(r"(?i)\b(edible|comestible)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--photos", type=int, default=20, help="validation photos to try (the first N)")
    p.add_argument("--deadly", type=int, default=6, help="test photos of deadly species to try")
    p.add_argument("--screenshots", help="folder for screenshots of a deadly and a harmless result")
    args = p.parse_args()

    splits = pd.read_csv(SPLITS_CSV)
    info = pd.read_csv(PROCESSED / "species_info.csv", keep_default_na=False)
    deadly_ids = set(info.loc[info["toxicity"] == "deadly", "taxon_id"])
    val = splits.query("split == 'val'")
    files = [str(IMAGES_DIR / f) for f in val["path"].head(args.photos)]
    tmp = Path(tempfile.mkdtemp())
    Image.open(files[0]).convert("RGB").resize((4000, 3000)).save(tmp / "large.jpg", quality=92)
    Image.open(files[1]).convert("RGB").save(tmp / "photo.png")
    files += [str(tmp / "large.jpg"), str(tmp / "photo.png")]
    deadly = splits.query("split == 'test' and taxon_id in @deadly_ids").groupby("taxon_id").head(2).head(args.deadly)
    deadly_files = [str(IMAGES_DIR / f) for f in deadly["path"]]

    errors, failed, unwarned, edible, times = [], [], [], [], []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="msedge")
        for lang in ("en-US", "es-CL"):
            page = browser.new_page(locale=lang, viewport={"width": 1200, "height": 1000})
            page.on("pageerror", lambda e: errors.append(f"page error: {e}"))
            page.on("console", lambda m: m.type == "error" and errors.append(f"console: {m.text}"))
            page.goto(args.url)
            page.wait_for_selector("body[data-ready='1']", timeout=600_000)
            if len(page.inner_text("#never-eat")) < 50:
                errors.append(f"{lang}: the 'never eat' notice is missing")
            for f in (files if lang == "en-US" else []) + deadly_files:
                page.evaluate("document.querySelector('#timing').textContent = ''; document.querySelector('#card').textContent = ''")
                start = time.time()
                page.set_input_files("#file", f)
                page.wait_for_function("document.querySelector('#timing').textContent.length > 0 || "
                                       "document.querySelector('#card .warn')", timeout=600_000)
                times.append(time.time() - start)
                if page.query_selector("#card .warn"):
                    failed.append(Path(f).name)
                if EDIBLE.search(page.inner_text("#card")):
                    edible.append(f"{lang} {Path(f).name}")
                if f in deadly_files and not page.query_selector("#card .notice.danger"):
                    unwarned.append(f"{lang} {Path(f).name}")
                if args.screenshots and f in (deadly_files[0], files[2]):
                    out = Path(args.screenshots)
                    out.mkdir(parents=True, exist_ok=True)
                    name = "deadly" if f in deadly_files else "harmless"
                    page.wait_for_function("(() => { const i = document.querySelector('#ref-photo');"
                                           " return i.complete && i.style.visibility !== 'hidden'; })()")
                    page.screenshot(path=str(out / f"{name}_{lang[:2]}.png"), full_page=True)
            page.close()
        browser.close()

    n = len(files) + 2 * len(deadly_files)
    print(f"{n - len(failed)}/{n} identifications ran; deadly warning shown for "
          f"{2 * len(deadly_files) - len(unwarned)}/{2 * len(deadly_files)} deadly-species photos; "
          f"median {sorted(times)[len(times) // 2]:.1f} s per photo")
    for line in failed + errors:
        print("  ", line)
    for line in unwarned:
        print("   no deadly warning:", line)
    for line in edible:
        print("   card says edible:", line)
    if failed or errors or edible:
        sys.exit(1)


if __name__ == "__main__":
    main()
