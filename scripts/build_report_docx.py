"""Build the Word report from report/report.md (+ code appendix) with python-docx.

    python scripts/build_report_docx.py --md report/report.md --out report/report.docx

Supported markdown: #/##/### headings, paragraphs, '* ' / '- ' bullets, '1. ' numbered items,
pipe tables, images ![caption](path), inline **bold**, *italic* and `code`, HTML comments (dropped).
Appendix B is generated from the source tree (deephedge/ and scripts/), as the TA requires all
source code to be included in the report appendix.
"""
from __future__ import annotations

import argparse
import glob
import os
import re

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Pt, Inches, RGBColor


def set_cjk_font(doc: Document, font: str):
    """Use `font` for East Asian text in the common styles (python-docx only sets the Latin font)."""
    for name in ("Normal", "Title", "Heading 1", "Heading 2", "Heading 3", "List Bullet", "List Number", "Caption"):
        try:
            st = doc.styles[name]
        except KeyError:
            continue
        st.font.name = font
        rpr = st.element.get_or_add_rPr()
        rfonts = rpr.find(qn("w:rFonts"))
        if rfonts is None:
            rfonts = rpr.makeelement(qn("w:rFonts"), {})
            rpr.append(rfonts)
        rfonts.set(qn("w:eastAsia"), font)
        rfonts.set(qn("w:ascii"), font)
        rfonts.set(qn("w:hAnsi"), font)


ITALIC = r"(?<![*\w])\*(?![\s*])[^*\n]+?(?<![\s*])\*(?![*\w])"


def add_runs(par, text):
    """Inline **bold**, *italic* and `code`; \\* is a literal asterisk."""
    text = text.replace("\\*", "\u2217")            # protect escaped asterisks from the emphasis patterns
    pos = 0
    for m in re.finditer(r"(\*\*[^*]+\*\*|`[^`]+`|" + ITALIC + ")", text):
        if m.start() > pos:
            par.add_run(text[pos:m.start()])
        tok = m.group(0)
        if tok.startswith("**"):
            r = par.add_run(tok[2:-2]); r.bold = True
        elif tok.startswith("*"):
            r = par.add_run(tok[1:-1]); r.italic = True
        else:
            r = par.add_run(tok[1:-1]); r.font.name = "Consolas"; r.font.size = Pt(9)
        pos = m.end()
    if pos < len(text):
        par.add_run(text[pos:])
    for r in par.runs:
        if "\u2217" in r.text:
            r.text = r.text.replace("\u2217", "*")


def add_table(doc, rows):
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    cells = [r for r in cells if not all(re.fullmatch(r":?-{2,}:?", c) for c in r)]
    if not cells:
        return
    ncol = max(len(r) for r in cells)
    t = doc.add_table(rows=len(cells), cols=ncol)
    t.style = "Light Grid Accent 1"
    for i, r in enumerate(cells):
        for j in range(ncol):
            txt = r[j] if j < len(r) else ""
            cell = t.cell(i, j)
            cell.text = ""
            p = cell.paragraphs[0]
            add_runs(p, txt)
            for run in p.runs:
                run.font.size = Pt(8.5)
                if i == 0:
                    run.bold = True
    doc.add_paragraph()


def md_to_docx(md_path: str, doc: Document, base_dir: str):
    lines = open(md_path, encoding="utf-8").read().splitlines()
    i = 0
    in_comment = False
    while i < len(lines):
        line = lines[i]
        if "<!--" in line:
            in_comment = "-->" not in line
            i += 1; continue
        if in_comment:
            if "-->" in line:
                in_comment = False
            i += 1; continue
        s = line.rstrip()
        if not s.strip() or s.strip() == "[APPENDIX_CODE]":      # the listing itself is appended by add_code_appendix
            i += 1; continue
        if s.startswith("# "):
            h = doc.add_heading(s[2:].strip(), level=0)
        elif s.startswith("## "):
            doc.add_heading(s[3:].strip(), level=1)
        elif s.startswith("### "):
            doc.add_heading(s[4:].strip(), level=2)
        elif s.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(lines[i]); i += 1
            add_table(doc, rows)
            continue
        elif re.match(r"^\s*!\[", s):
            m = re.match(r"^\s*!\[(.*?)\]\((.*?)\)", s)
            path = os.path.join(base_dir, m.group(2)) if not os.path.isabs(m.group(2)) else m.group(2)
            if os.path.exists(path):
                doc.add_picture(path, width=Inches(6.3))
                doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
                cap = doc.add_paragraph(m.group(1)); cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for r in cap.runs:
                    r.italic = True; r.font.size = Pt(9)
            else:
                doc.add_paragraph(f"[missing figure: {m.group(2)}]")
        elif re.match(r"^\s*[*-] ", s):
            p = doc.add_paragraph(style="List Bullet"); add_runs(p, re.sub(r"^\s*[*-] ", "", s))
        elif re.match(r"^\s*\d+\. ", s):
            p = doc.add_paragraph(style="List Number"); add_runs(p, re.sub(r"^\s*\d+\. ", "", s))
        else:
            # merge consecutive non-empty plain lines into one paragraph
            buf = [s.strip()]
            while i + 1 < len(lines) and lines[i + 1].strip() and not re.match(r"^(#|\||\s*[*-] |\s*\d+\. |\s*!\[)", lines[i + 1]):
                i += 1; buf.append(lines[i].strip())
            p = doc.add_paragraph(); add_runs(p, " ".join(buf))
        i += 1


def add_code_appendix(doc: Document, root: str):
    from build_report_pdf import code_files            # the same file list as the PDF version
    for f in code_files(root):
        rel = os.path.relpath(f, root)
        doc.add_heading(f"{rel} · {len(open(f, encoding='utf-8').read().splitlines())} lines", level=2)
        code = open(f, encoding="utf-8").read().splitlines()
        for chunk_start in range(0, len(code), 60):
            p = doc.add_paragraph()
            r = p.add_run("\n".join(code[chunk_start:chunk_start + 60]))
            r.font.name = "Consolas"; r.font.size = Pt(7)
            p.paragraph_format.space_after = Pt(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", default="report/report.md")
    ap.add_argument("--out", default="report/report.docx")
    ap.add_argument("--no-code", action="store_true")
    ap.add_argument("--cjk-font", default=None, help="East Asian font for a Chinese report, e.g. 'Microsoft YaHei'")
    args = ap.parse_args()
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    doc = Document()
    st = doc.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(10.5)
    if args.cjk_font:
        set_cjk_font(doc, args.cjk_font)
    md_to_docx(args.md, doc, os.path.dirname(os.path.abspath(args.md)))
    if not args.no_code:
        add_code_appendix(doc, root)
    doc.save(args.out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
