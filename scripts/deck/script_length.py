"""Estimate how long the speaker notes of the main slides take to say.

    python scripts/deck/script_length.py [--git REV]     # REV: measure an older version of slides.html

Chinese: syllables = CJK characters + digits + 2 per Latin word, at 270 syllables per minute.
English: words at 150 per minute.  Backup slides are excluded.
"""
import argparse
import os
import re
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--git", default=None)
    a = ap.parse_args()
    rel = "slides/deck/slides.html"
    html = subprocess.run(["git", "show", f"{a.git}:{rel}"], cwd=ROOT, capture_output=True, text=True, check=True).stdout if a.git else open(os.path.join(ROOT, rel), encoding="utf-8").read()
    tz = te = clicks = 0
    for cls, sid, st, notes in re.findall(r'<section class="slide([^"]*)" id="([^"]+)" data-steps="(\d+)".*?<aside class="notes">(.*?)</aside>', html, flags=re.S):
        if "backup" in cls:
            continue
        zh = re.sub(r"<[^>]+>", "", re.search(r'<div lang="zh">(.*?)</div>\s*<div lang="en">', notes, flags=re.S).group(1))
        en = re.sub(r"<[^>]+>", "", re.search(r'<div lang="en">(.*?)</div>\s*$', notes.strip(), flags=re.S).group(1))
        nz = len(re.findall(r"[一-鿿]", zh)) + len(re.findall(r"[0-9]", zh)) + 2 * len(re.findall(r"[A-Za-z]+", zh))
        ne = len(en.split())
        tz += nz; te += ne; clicks += int(st)
        print(f"{sid:10s} clicks {st}  zh {nz:4d} ({nz / 270 * 60:4.0f} s)   en {ne:4d} ({ne / 150 * 60:4.0f} s)")
    print(f"total      clicks {clicks}  zh {tz} = {tz / 270:.1f} min   en {te} = {te / 150:.1f} min")


if __name__ == "__main__":
    main()
