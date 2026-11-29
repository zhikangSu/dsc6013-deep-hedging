"""Word count of the abstract and the main body of report/report.md (Sections 1 to 5; the rest of the cover page,
comments, references and appendices excluded).

The strict count includes headings, prose, table and figure captions and every table cell, which is what a word
processor reports for this text; the abstract (with its heading) is added so that the stated figure is an upper
bound however the limit is read. It is the figure the report states on its cover page.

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
    ap.add_argument("--write", action="store_true", help="write the strict count into the title blocks of report.md and report_zh.md")
    a = ap.parse_args()
    s = subprocess.run(["git", "show", f"{a.git}:report/report.md"], cwd=ROOT, capture_output=True, text=True, check=True).stdout if a.git else open(os.path.join(ROOT, "report", "report.md"), encoding="utf-8").read()
    abstract = s[s.index("### Abstract"):s.index("### Article Info")]
    n_abstract = len(re.findall(r"\S+", re.sub(r"[#*_`]", "", abstract)))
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
            tabs += len(re.findall(r"\S+", re.sub(r"[*_`|]", " ", line))) if not set(line) <= set("|-: ") else 0
            continue
        words += n; per[sec] = per.get(sec, 0) + n
    for k, v in per.items():
        print(f"{v:5d}  {k}")
    print(f"prose: {words} words; table and figure captions: {caps}; prose + captions: {words + caps}; table cells: {tabs}")
    total = words + caps + tabs + n_abstract
    print(f"Sections 1-5, strict (headings, prose, captions and table cells): {words + caps + tabs}; abstract with its heading: {n_abstract}")
    print(f"stated count (abstract and Sections 1-5): {total}")
    if a.write and not a.git:
        for fn, pat, rep in (("report.md", r"(Word count: )(?:\[WORDS\]|[\d,]+)( \(abstract and Sections 1–5)", f"{total:,}"),
                             ("report_zh.md", r"(英文版摘要与第 1 至 5 节共 )(?:\[WORDS\]|[\d,]+)( 词)", f"{total}")):
            path = os.path.join(ROOT, "report", fn)
            t = open(path, encoding="utf-8").read()
            t2, n = re.subn(pat, lambda m: m.group(1) + rep + m.group(2), t)
            open(path, "w", encoding="utf-8").write(t2)
            print(f"{fn}: count written ({n} place)")


if __name__ == "__main__":
    main()
