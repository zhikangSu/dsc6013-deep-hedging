"""Build the print version of a report: Markdown -> HTML with print CSS -> PDF with headless Chrome.

    python scripts/build_report_pdf.py --md report/report.md --out report/report.pdf
    python scripts/build_report_pdf.py --md report/report_zh.md --out report/report_zh.pdf --lang zh

Everything before the first section heading becomes the cover page (group, members, title, date, abstract,
keywords, word count). Figures are placed at text width with their captions, tables with twelve or more columns get
a landscape page, and the placeholders of Appendix B are filled from scripts/appendix_code.py:
[APPENDIX_CODE_INDEX] by the index table, [APPENDIX_CODE B.n] by the listing of group B.n (the same files as the
Word version). Page numbers are CSS paged-media margin boxes (Chrome 131 or later).
"""
from __future__ import annotations

import argparse
import html
import os
import re
import subprocess

import markdown
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import get_lexer_for_filename

from appendix_code import group, index_md

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
LOGO = os.path.join(ROOT, "slides", "deck", "cityu_logo.svg")      # university logo for the cover page (transparent vector)


CSS_COMMON = """
@page { size: A4; margin: 20mm 19mm 21mm 19mm;
        @bottom-center { content: counter(page); font-size: 8.5pt; color: #555; } }
@page :first { @bottom-center { content: none; } }
@page landscape { size: A4 landscape; margin: 14mm 15mm 16mm 15mm; }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { margin: 0; color: #141414; }
.landscape { page: landscape; }
.cover { break-after: page; padding-top: 2mm; }
.cover img.cover-logo { display: block; height: 15mm; margin: 0 0 17mm; }
.cover p.group { font-size: 21pt; font-weight: 700; margin: 0 0 .45em; text-align: left; }
.cover p.members { font-size: 10.6pt; line-height: 1.55; margin: 0 0 20mm; text-align: left; }
.cover h1 { font-size: 23pt; line-height: 1.2; font-weight: 600; margin: 0 0 .7em; }
.cover p.date { font-weight: 700; margin: 0 0 .35em; text-align: left; }
.cover p.course { font-size: 9.8pt; color: #333; margin: 0 0 14mm; text-align: left; }
.cover h3 { font-size: 12.5pt; font-weight: 500; margin: 1.6em 0 .55em; }
.cover p.wc { font-size: 9pt; color: #444; text-align: left; }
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
a { color: inherit; text-decoration: underline; text-decoration-color: #999; text-underline-offset: 2px; }
h3.srcgroup { font-size: 11.2pt; margin: 1.6em 0 .2em; padding-bottom: .2em; border-bottom: .8pt solid #555; }
.src { break-inside: auto; }
.src h4 { font-size: 8.4pt; margin: 1.1em 0 .25em; padding: 2px 5px; background: #eee; border-left: 3px solid #555; break-after: avoid; }
pre { font-size: 6.5pt; line-height: 1.24; white-space: pre-wrap; overflow-wrap: anywhere; margin: 0 0 .6em; }
.src h4 .fd { font-weight: 400; color: #555; }
/* listings: one block per source line, the line number hanging in the left margin */
.lnrow { display: block; padding-left: 3.4em; text-indent: -3.4em; }
.lnno { display: inline-block; width: 2.8em; margin-right: .6em; text-align: right; color: #a3a3a3; text-indent: 0; }
/* syntax colours, chosen to stay readable in print */
.src .k, .src .kn, .src .kd, .src .kc, .src .kr, .src .kp, .src .kt, .src .ow, .src .nb, .src .bp { color: #1d4f91; }
.src .k, .src .kn, .src .kd, .src .kr, .src .ow { font-weight: 600; }
.src .c, .src .c1, .src .cm, .src .ch, .src .cs, .src .cp, .src .cpf { color: #6b7780; font-style: italic; }
.src .s, .src .s1, .src .s2, .src .sa, .src .sb, .src .sc, .src .se, .src .sh, .src .si, .src .sx, .src .sr, .src .ss, .src .dl { color: #a23b10; }
.src .sd { color: #4f6f52; }
.src .m, .src .mi, .src .mf, .src .mh, .src .mo, .src .mb, .src .il { color: #0b7a6e; }
.src .nf, .src .fm, .src .nc { color: #6a3d9a; font-weight: 600; }
.src .nd { color: #6a3d9a; }
"""
CSS_EN = """
body { font-family: Charter, "Bitstream Charter", Georgia, serif; font-size: 10.4pt; line-height: 1.42; }
p { text-align: justify; hyphens: auto; }
h1, h2, h3, .cover p.group, .cover p.members, .cover p.date, .cover p.course, .cover p.wc, table, p.tcap, figcaption { font-family: "Avenir Next", "Helvetica Neue", Arial, sans-serif; }
code, pre, .src h4 { font-family: Menlo, Consolas, monospace; }
"""
CSS_ZH = """
body { font-family: "Songti SC", "STSong", serif; font-size: 10.4pt; line-height: 1.62; }
p { text-align: justify; }
h1, h2, h3, .cover p.group, .cover p.members, .cover p.date, .cover p.course, .cover p.wc, table, p.tcap, figcaption { font-family: "PingFang SC", "Heiti SC", sans-serif; }
code, pre, .src h4 { font-family: Menlo, monospace; }
"""


def listing_html(rel: str, src: str) -> str:
    """Syntax-highlighted source, one block per line with its line number."""
    lexer = get_lexer_for_filename(rel, stripnl=False)
    lines = highlight(src, lexer, HtmlFormatter(nowrap=True)).split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    assert len(lines) == len(src.splitlines()), (rel, len(lines), len(src.splitlines()))
    return "".join(f'<span class="lnrow"><span class="lnno">{i}</span>{line or " "}</span>' for i, line in enumerate(lines, 1))


def md_to_html(md_path: str, lang: str) -> str:
    base = os.path.dirname(os.path.abspath(md_path))
    text = open(md_path, encoding="utf-8").read()
    text = re.sub(r"<!--.*?-->\n?", "", text, flags=re.S)
    text = text.replace("[APPENDIX_CODE_INDEX]", index_md(lang))

    def figure(m):
        cap, src = m.group(1), m.group(2)
        path = os.path.abspath(os.path.join(base, src))
        cap_html = markdown.markdown(cap).removeprefix("<p>").removesuffix("</p>")
        cap_html = re.sub(r"^((?:Figure|图) [A0-9]+[.．])", r"<strong>\1</strong>", cap_html)
        return f'\n<figure><img src="file://{path}"><figcaption>{cap_html}</figcaption></figure>\n'
    text = re.sub(r"^!\[([^\]]*)\]\(([^)]+)\)\s*$", figure, text, flags=re.M)
    body = markdown.markdown(text, extensions=["tables", "fenced_code"])

    # cover page: everything before the first section heading
    i = body.index("<h2")
    cover = re.sub(r"<p><strong>([^<]*)</strong></p>", r'<p class="group">\1</p>', body[:i], count=1)
    cover = re.sub(r"<p>((?:Group members|小组成员)[:：].*?)</p>",
                   lambda m: '<p class="members">' + m.group(1).replace("\n", "<br>") + "</p>", cover, flags=re.S)
    cover = re.sub(r"(</h1>\s*)<p>([^<]*)</p>\s*<p>", r'\1<p class="date">\2</p>\n<p class="course">', cover, count=1)
    cover = re.sub(r"<p>((?:Word count|字数)[:：].*?)</p>", r'<p class="wc">\1</p>', cover, flags=re.S)
    logo = f'<img class="cover-logo" src="file://{LOGO}" alt="City University of Hong Kong">' if os.path.exists(LOGO) else ""
    body = f'<section class="cover">{logo}{cover}</section>' + body[i:]
    # captions of tables, and the layout of each table by its number of columns
    body = re.sub(r"<p><strong>((?:Table|表) [AB0-9]+[.．])([^<]*)</strong></p>", r'<p class="tcap"><strong>\1</strong>\2</p>', body)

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
    # Appendix B: one heading and the listings per group
    def listing(m):
        gid, title_en, title_zh, files = group(m.group(1))
        parts = [f'<h3 class="srcgroup">{gid} {html.escape(title_zh if lang == "zh" else title_en)}</h3>']
        for f, en, zh in files:
            src = open(os.path.join(ROOT, f), encoding="utf-8").read()
            unit = "行" if lang == "zh" else "lines"
            purpose = zh if lang == "zh" else en
            parts.append(f'<section class="src"><h4>{html.escape(f)} · {len(src.splitlines())} {unit}<span class="fd"> · {html.escape(purpose)}</span></h4>'
                         f'<pre>{listing_html(f, src)}</pre></section>')
        return "\n".join(parts)
    body = re.sub(r"<p>\[APPENDIX_CODE (B\.\d)\]</p>", listing, body)
    assert "[APPENDIX_CODE" not in body, "unfilled Appendix B placeholder"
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
    # --disable-pdf-tagging: Chrome's accessibility tags give every highlighted token of Appendix B its own structure
    # element, which makes the PDF about ten times larger (17 MB instead of 2 MB)
    subprocess.run([a.chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--disable-pdf-tagging", "--virtual-time-budget=15000",
                    f"--print-to-pdf={out}", "file://" + os.path.abspath(tmp)], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=600)
    if not a.html:
        os.remove(tmp)
    print("wrote", out, f"{os.path.getsize(out) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
