"""Export the HTML presentation to PDF, one page per slide in its final state.

    python scripts/deck/export_pdf.py --lang en --theme paper --out slides/deck_en.pdf

Uses headless Google Chrome to screenshot every slide at 1920x1080 (URL parameters ?print=1&slide=i
make the deck show slide i with all animation steps completed and no presenter chrome), then
joins the screenshots with Pillow.  Animations are replaced by their final state.
"""
import argparse
import os
import re
import subprocess
import tempfile

from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--html", default=os.path.join(ROOT, "slides", "deck.html"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--lang", default="en", choices=["en", "zh"])
    ap.add_argument("--theme", default="paper", choices=["paper", "ink"])
    ap.add_argument("--chrome", default=CHROME)
    ap.add_argument("--no_backup", action="store_true", help="leave out the backup slides")
    args = ap.parse_args()
    out = args.out or os.path.join(ROOT, "slides", f"deck_{args.lang}.pdf")
    html = open(args.html, encoding="utf-8").read()
    tags = re.findall(r'<section class="slide([^"]*)"([^>]*)>', html)
    kinds = [t[0] for t in tags]
    shots = []                      # (slide index, step or None); data-print-steps="2,4" prints those steps as separate pages
    for i, (k, rest) in enumerate(tags):
        if args.no_backup and "backup" in k:
            continue
        m = re.search(r'data-print-steps="([^"]+)"', rest)
        shots += [(i, int(x)) for x in m.group(1).split(",")] if m else [(i, None)]
    pages = []
    with tempfile.TemporaryDirectory() as tmp:
        for n, (i, step) in enumerate(shots):
            png = os.path.join(tmp, f"s{n:02d}.png")
            url = f"file://{os.path.abspath(args.html)}?print=1&slide={i}&lang={args.lang}&theme={args.theme}" + (f"&step={step}" if step is not None else "")
            subprocess.run([args.chrome, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=1",
                            "--window-size=1920,1080", "--virtual-time-budget=6000", f"--screenshot={png}", url],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)
            pages.append(Image.open(png).convert("RGB"))
            print(f"page {n + 1}/{len(shots)} (slide {i})", flush=True)
        pages[0].save(out, save_all=True, append_images=pages[1:], resolution=144.0, quality=92)
    print("wrote", out, f"{os.path.getsize(out) / 1e6:.1f} MB, {len(pages)} pages")


if __name__ == "__main__":
    main()
