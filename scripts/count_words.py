"""Word count of the main body of report/report.md (title block, tables, figure lines, comments, references and appendices excluded).

    python scripts/count_words.py [--git REV]
"""
import argparse
import os
import re
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--git", default=None)
    a = ap.parse_args()
    s = subprocess.run(["git", "show", f"{a.git}:report/report.md"], cwd=ROOT, capture_output=True, text=True, check=True).stdout if a.git else open(os.path.join(ROOT, "report", "report.md"), encoding="utf-8").read()
    body = s[s.index("## 1."):s.index("## References")]
    words = tabs = caps = 0; per = {}; sec = ""
    for line in body.split("\n"):
        if line.startswith("## ") or line.startswith("### "):
            sec = line.lstrip("# ").strip()
        if line.startswith("<!--"):
            continue
        if line.startswith("!["):                                   # figure caption: the alt text only
            caps += len(re.findall(r"\S+", line[2:line.index("](")])); continue
        n = len(re.findall(r"\S+", re.sub(r"[*_`]", "", line)))
        if line.startswith("**Table"):
            caps += n; continue
        if line.startswith("|"):
            tabs += n if not set(line) <= set("|- ") else 0
            continue
        words += n; per[sec] = per.get(sec, 0) + n
    for k, v in per.items():
        print(f"{v:5d}  {k}")
    print(f"prose: {words} words; table and figure captions: {caps}; prose + captions: {words + caps}; table cells: {tabs}")


if __name__ == "__main__":
    main()
