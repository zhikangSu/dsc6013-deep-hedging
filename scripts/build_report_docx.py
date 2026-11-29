"""Build the Word report from report/report.md (+ code appendix) with python-docx.

    python scripts/build_report_docx.py --md report/report.md --out report/report.docx

Supported markdown: #/##/### headings, paragraphs, '* ' / '- ' bullets, '1. ' numbered items,
pipe tables, images ![caption](path), inline **bold**, *italic* and `code`, HTML comments (dropped).
Everything before the first section heading is the cover page: its lines keep their line breaks and a page
break follows. Appendix B is filled from scripts/appendix_code.py, as in the PDF version:
[APPENDIX_CODE_INDEX] becomes the index table, [APPENDIX_CODE B.n] the heading and listings of group B.n.
"""
from __future__ import annotations

import argparse
import os
import re

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Pt, Inches, RGBColor

from pygments.lexers import get_lexer_for_filename
from pygments.token import Token

from appendix_code import ROOT, group, index_md

LOGO_PNG = os.path.join(ROOT, "slides", "deck", "cityu_logo.png")   # Word cannot place the SVG; same logo, transparent PNG

# syntax colours of the listings (the same as the PDF version): token type, RGB, bold, italic; first match wins
CODE_STYLE = [(Token.Comment, (0x6b, 0x77, 0x80), False, True), (Token.Literal.String.Doc, (0x4f, 0x6f, 0x52), False, False),
              (Token.Literal.String, (0xa2, 0x3b, 0x10), False, False), (Token.Literal.Number, (0x0b, 0x7a, 0x6e), False, False),
              (Token.Keyword, (0x1d, 0x4f, 0x91), True, False), (Token.Operator.Word, (0x1d, 0x4f, 0x91), True, False),
              (Token.Name.Builtin, (0x1d, 0x4f, 0x91), False, False), (Token.Name.Function, (0x6a, 0x3d, 0x9a), True, False),
              (Token.Name.Class, (0x6a, 0x3d, 0x9a), True, False), (Token.Name.Decorator, (0x6a, 0x3d, 0x9a), False, False)]


def code_style(ttype):
    for t, rgb, bold, italic in CODE_STYLE:
        if ttype in t:
            return rgb, bold, italic
    return None, False, False


def code_lines(rel: str, src: str) -> list[list[tuple]]:
    """Per source line, the runs (text, style) with neighbouring tokens of the same style merged."""
    lines = [[]]
    for ttype, value in get_lexer_for_filename(rel, stripnl=False).get_tokens(src):
        for k, part in enumerate(value.split("\n")):
            if k:
                lines.append([])
            if part:
                st = code_style(ttype)
                if lines[-1] and lines[-1][-1][1] == st:
                    lines[-1][-1] = (lines[-1][-1][0] + part, st)
                else:
                    lines[-1].append((part, st))
    while lines and not lines[-1]:
        lines.pop()
    return lines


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
    text = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r"\1", text)   # [text](url) -> text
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


def md_to_docx(md_path: str, doc: Document, base_dir: str, lang: str = "en"):
    lines = open(md_path, encoding="utf-8").read().replace("[APPENDIX_CODE_INDEX]", index_md(lang)).splitlines()
    if os.path.exists(LOGO_PNG):                            # cover page: university logo above the group line
        doc.add_picture(LOGO_PNG, width=Inches(2.9))
        doc.paragraphs[-1].paragraph_format.space_after = Pt(28)
    i = 0
    in_comment = False
    cover = True                                            # until the first section heading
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
        if not s.strip():
            i += 1; continue
        m = re.fullmatch(r"\[APPENDIX_CODE (B\.\d)\]", s.strip())
        if m:
            add_code_group(doc, m.group(1), lang)
            i += 1; continue
        if s.startswith("# "):
            h = doc.add_heading(s[2:].strip(), level=0)
        elif s.startswith("## "):
            if cover:
                doc.add_page_break(); cover = False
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
            p = doc.add_paragraph(); add_runs(p, ("\n" if cover else " ").join(buf))   # python-docx turns \n into a line break
        i += 1


def add_code_group(doc: Document, gid: str, lang: str = "en"):
    """Heading and listings of one group of Appendix B (the same files as the PDF version)."""
    _, title_en, title_zh, files = group(gid)
    doc.add_heading(f"{gid} {title_zh if lang == 'zh' else title_en}", level=2)
    for rel, en, zh in files:
        src = open(os.path.join(ROOT, rel), encoding="utf-8").read()
        p = doc.add_paragraph()
        r = p.add_run(f"{rel} · {len(src.splitlines())} {'行' if lang == 'zh' else 'lines'}"); r.bold = True; r.font.name = "Consolas"; r.font.size = Pt(8.5)
        r = p.add_run(f" · {zh if lang == 'zh' else en}"); r.font.size = Pt(8.5); r.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
        p.paragraph_format.space_before = Pt(8); p.paragraph_format.keep_with_next = True
        lines = code_lines(rel, src)
        for chunk_start in range(0, len(lines), 60):
            p = doc.add_paragraph()
            p.paragraph_format.space_after = Pt(0)
            for i, runs in enumerate(lines[chunk_start:chunk_start + 60], chunk_start + 1):
                if i > chunk_start + 1:
                    p.add_run().add_break()
                r = p.add_run(f"{i:>4}  "); r.font.color.rgb = RGBColor(0xa3, 0xa3, 0xa3)
                for text, (rgb, bold, italic) in runs:
                    r = p.add_run(text)
                    if rgb:
                        r.font.color.rgb = RGBColor(*rgb)
                    if bold:
                        r.bold = True
                    if italic:
                        r.italic = True
            for r in p.runs:
                r.font.name = "Consolas"; r.font.size = Pt(7)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", default="report/report.md")
    ap.add_argument("--out", default="report/report.docx")
    ap.add_argument("--lang", default=None, choices=["en", "zh"], help="default: zh if the file name ends in _zh.md")
    ap.add_argument("--cjk-font", default=None, help="East Asian font for a Chinese report, e.g. 'Microsoft YaHei'")
    args = ap.parse_args()
    lang = args.lang or ("zh" if args.md.endswith("_zh.md") else "en")
    doc = Document()
    st = doc.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(10.5)
    if args.cjk_font:
        set_cjk_font(doc, args.cjk_font)
    md_to_docx(args.md, doc, os.path.dirname(os.path.abspath(args.md)), lang)
    doc.save(args.out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
