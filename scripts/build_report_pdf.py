"""Build the print version of a report: Markdown -> HTML with print CSS -> PDF with headless Chrome.

    python scripts/build_report_pdf.py --md report/report.md --out report/report.pdf
    python scripts/build_report_pdf.py --md report/report_zh.md --out report/report_zh.pdf --lang zh

Figures are placed at text width with their captions, tables with twelve or more columns get a landscape page,
and the placeholder [APPENDIX_CODE] is replaced by a listing of the source files (the same set as the Word
version, see code_files). Page numbers are CSS paged-media margin boxes (Chrome 131 or later).
"""
from __future__ import annotations

import argparse
import glob
import html
import os
import re
import subprocess

import markdown

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
CODE_PATTERNS = ["deephedge/**/*.py", "scripts/*.py", "scripts/diagnostics/*.py", "scripts/deck/*.py", "scripts/*.sh",
                 "experiments/*.yaml", "tests/*.py"]


def code_files(root: str = ROOT) -> list[str]:
    """Every source file listed in Appendix B, in a fixed order (package, scripts, drivers, configuration, tests)."""
    out = []
    for pat in CODE_PATTERNS:
        out += sorted(f for f in glob.glob(os.path.join(root, pat), recursive=True)
                      if os.path.getsize(f) > 0 and "__pycache__" not in f)
    return out


CSS_COMMON = """
@page { size: A4; margin: 20mm 19mm 21mm 19mm;
        @bottom-center { content: counter(page); font-size: 8.5pt; color: #555; } }
@page landscape { size: A4 landscape; margin: 14mm 15mm 16mm 15mm; }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { margin: 0; color: #141414; }
.landscape { page: landscape; }
.titleblock { margin: 0 0 1.4em; padding-bottom: .9em; border-bottom: 1px solid #999; }
.titleblock h1 { font-size: 18.5pt; line-height: 1.22; margin: 0 0 .55em; }
.titleblock p { margin: .25em 0; font-size: 9.6pt; color: #333; text-align: left; }
h2 { font-size: 13.2pt; margin: 1.25em 0 .45em; break-after: avoid; }
h3 { font-size: 11.2pt; margin: 1em 0 .35em; break-after: avoid; }
h2.newpage { break-before: page; margin-top: 0; }
p { margin: 0 0 .55em; }
ul, ol { margin: .2em 0 .7em; padding-left: 1.3em; }
li { margin: .15em 0; }
.refs li { margin: .25em 0; padding-left: 0; }
table { border-collapse: collapse; width: 100%; margin: .25em 0 1.05em; font-size: 8.1pt; line-height: 1.28; }
table.dense { font-size: 7.3pt; }
.landscape table { font-size: 7.6pt; }
thead th { border-top: 1.1pt solid #222; border-bottom: .7pt solid #222; text-align: left; vertical-align: bottom;
           padding: 2.5px 4.5px; font-weight: 600; }
td { border-bottom: .35pt solid #c8c8c8; padding: 2.2px 4.5px; vertical-align: top; }
tbody tr:last-child td { border-bottom: 1.1pt solid #222; }
tr { break-inside: avoid; }
p.tcap { font-size: 9pt; line-height: 1.35; margin: .9em 0 .25em; break-after: avoid; text-align: left; }
figure { margin: .7em 0 1.1em; break-inside: avoid; }
figure img { width: 100%; display: block; }
figcaption { font-size: 9pt; line-height: 1.35; margin-top: .35em; }
code { font-size: .86em; }
.src { break-inside: auto; }
.src h4 { font-size: 8.4pt; margin: 1.1em 0 .25em; padding: 2px 5px; background: #eee; border-left: 3px solid #555; break-after: avoid; }
pre { font-size: 6.5pt; line-height: 1.24; white-space: pre-wrap; overflow-wrap: anywhere; margin: 0 0 .6em; }
"""
CSS_EN = """
body { font-family: Charter, "Bitstream Charter", Georgia, serif; font-size: 10.4pt; line-height: 1.42; }
p { text-align: justify; hyphens: auto; }
h1, h2, h3, .titleblock p, table, p.tcap, figcaption { font-family: "Avenir Next", "Helvetica Neue", Arial, sans-serif; }
code, pre, .src h4 { font-family: Menlo, Consolas, monospace; }
"""
CSS_ZH = """
body { font-family: "Songti SC", "STSong", serif; font-size: 10.4pt; line-height: 1.62; }
p { text-align: justify; }
h1, h2, h3, .titleblock p, table, p.tcap, figcaption { font-family: "PingFang SC", "Heiti SC", sans-serif; }
code, pre, .src h4 { font-family: Menlo, monospace; }
"""


def md_to_html(md_path: str, lang: str) -> str:
    base = os.path.dirname(os.path.abspath(md_path))
    text = open(md_path, encoding="utf-8").read()
    text = re.sub(r"<!--.*?-->\n?", "", text, flags=re.S)

    def figure(m):
        cap, src = m.group(1), m.group(2)
        path = os.path.abspath(os.path.join(base, src))
        cap_html = markdown.markdown(cap).removeprefix("<p>").removesuffix("</p>")
        cap_html = re.sub(r"^((?:Figure|图) [A0-9]+[.．])", r"<strong>\1</strong>", cap_html)
        return f'\n<figure><img src="file://{path}"><figcaption>{cap_html}</figcaption></figure>\n'
    text = re.sub(r"^!\[([^\]]*)\]\(([^)]+)\)\s*$", figure, text, flags=re.M)
    body = markdown.markdown(text, extensions=["tables", "fenced_code"])

    # title block: everything before the first section heading
    i = body.index("<h2")
    body = f'<div class="titleblock">{body[:i]}</div>' + body[i:]
    # captions of tables, and the layout of each table by its number of columns
    body = re.sub(r"<p><strong>((?:Table|表) [A0-9]+[.．])([^<]*)</strong></p>", r'<p class="tcap"><strong>\1</strong>\2</p>', body)

    def place(m):
        cap, tab = m.group(1) or "", m.group(2)
        ncol = len(re.findall(r"<th[ >]", tab.split("</tr>")[0]))
        if ncol >= 12:
            return f'<div class="landscape">{cap}{tab}</div>'
        if ncol >= 8:
            tab = tab.replace("<table>", '<table class="dense">', 1)
        return cap + tab
    body = re.sub(r'(<p class="tcap">.*?</p>\s*)?(<table>.*?</table>)', place, body, flags=re.S)
    # appendices start on a new page; the reference list gets its own style
    body = re.sub(r"<h2>((?:Appendix|附录) [AB][.．][^<]*)</h2>", r'<h2 class="newpage">\1</h2>', body)
    body = re.sub(r"(<h2>(?:References|参考文献)</h2>\s*)<ul>", r'\1<ul class="refs">', body)
    # plain-text subscripts (S_k, δ_{k−1}, u_S, p_ε) become <sub>, outside code, preformatted text and links
    def subs(t):
        t = re.sub(r"[₀₁₂₃₄₅₆₇₈₉]+", lambda m: "<sub>" + m.group(0).translate(str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")) + "</sub>", t)
        t = re.sub(r"\^\(([^()<>]{1,16})\)", r"<sup>\1</sup>", t)
        t = re.sub(r"(?<=[A-Za-zΔδρσεπ²])_\{([^}<>]{1,12})\}", r"<sub>\1</sub>", t)
        return re.sub(r"(?<=[A-Za-zΔδρσεπ²])_([A-Za-z0-9εδ]{1,3})(?![A-Za-z0-9_])", r"<sub>\1</sub>", t)
    pieces = re.split(r"(<code>.*?</code>|<pre>.*?</pre>|<a [^>]*>.*?</a>|<[^>]+>)", body, flags=re.S)
    body = "".join(x if (x.startswith("<") or "http" in x) else subs(x) for x in pieces)
    # Appendix B: the source listing
    parts = []
    for f in code_files():
        rel = os.path.relpath(f, ROOT)
        src = open(f, encoding="utf-8").read()
        parts.append(f'<section class="src"><h4>{html.escape(rel)} · {len(src.splitlines())} lines</h4><pre>{html.escape(src)}</pre></section>')
    body = body.replace("<p>[APPENDIX_CODE]</p>", "\n".join(parts))
    css = CSS_COMMON + (CSS_ZH if lang == "zh" else CSS_EN)
    title = re.search(r"<h1>(.*?)</h1>", body).group(1)
    return (f'<!doctype html><html lang="{lang}"><head><meta charset="utf-8"><title>{re.sub("<[^>]+>", "", title)}</title>'
            f"<style>{css}</style></head><body>{body}</body></html>")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", default="report/report.md")
    ap.add_argument("--out", default="report/report.pdf")
    ap.add_argument("--lang", default="en", choices=["en", "zh"])
    ap.add_argument("--html", default=None, help="also keep the intermediate HTML here")
    ap.add_argument("--chrome", default=CHROME)
    a = ap.parse_args()
    page = md_to_html(a.md, a.lang)
    tmp = a.html or os.path.splitext(os.path.abspath(a.out))[0] + ".print.html"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(page)
    out = os.path.abspath(a.out)
    subprocess.run([a.chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--virtual-time-budget=15000",
                    f"--print-to-pdf={out}", "file://" + os.path.abspath(tmp)], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=600)
    if not a.html:
        os.remove(tmp)
    print("wrote", out, f"{os.path.getsize(out) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
