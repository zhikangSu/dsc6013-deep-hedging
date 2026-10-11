"""Build the 16:9 slide deck from slides/content.yaml with python-pptx.

    python scripts/build_slides.py --spec slides/content.yaml --out slides/deck.pptx

Spec format:
  title: ...
  subtitle: ...
  slides:
    - title: ...
      bullets: [..]          # optional
      image: path.png        # optional; placed right of the bullets, or full width if no bullets
      table: [[h1, h2], [a, b], ...]   # optional small table
      notes: speaker notes
"""
from __future__ import annotations

import argparse
import os

import yaml
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.oxml.ns import qn

ACCENT = RGBColor(0x0F, 0x6E, 0x66)
INK = RGBColor(0x17, 0x21, 0x1F)
MUTED = RGBColor(0x5A, 0x66, 0x63)
FONT = "Calibri"


def style_run(run, size, bold=False, color=INK):
    run.font.size = Pt(size); run.font.bold = bold; run.font.color.rgb = color; run.font.name = FONT
    rpr = run._r.get_or_add_rPr()
    for tag in ("a:ea", "a:cs"):
        el = rpr.find(qn(tag))
        if el is None:
            el = rpr.makeelement(qn(tag), {})
            rpr.append(el)
        el.set("typeface", FONT)


def add_text(slide, left, top, width, height, lines, size=18, bold=False, color=INK, bullet=False):
    tb = slide.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame; tf.word_wrap = True
    first = True
    for ln in lines:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        level = 0
        txt = ln
        if isinstance(ln, str) and ln.startswith("  "):
            level = 1; txt = ln.strip()
        p.text = ("• " if bullet and level == 0 else ("– " if bullet else "")) + str(txt)
        p.level = level
        for r in p.runs:
            style_run(r, size - 3 * level, bold, color)
        p.space_after = Pt(6)
    return tb


def build(spec, out):
    prs = Presentation()
    prs.slide_width = Inches(13.333); prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]
    W, H = prs.slide_width, prs.slide_height
    # title slide
    s = prs.slides.add_slide(blank)
    bar = s.shapes.add_shape(1, 0, 0, W, Inches(0.35)); bar.fill.solid(); bar.fill.fore_color.rgb = ACCENT; bar.line.fill.background()
    add_text(s, Inches(0.8), Inches(2.3), Inches(11.5), Inches(1.5), [spec["title"]], size=40, bold=True)
    add_text(s, Inches(0.8), Inches(3.9), Inches(11.5), Inches(1.2), [spec.get("subtitle", "")], size=20, color=MUTED)
    add_text(s, Inches(0.8), Inches(5.6), Inches(11.5), Inches(1.0), spec.get("authors", []), size=16, color=MUTED)
    for i, sl in enumerate(spec["slides"], start=2):
        s = prs.slides.add_slide(blank)
        bar = s.shapes.add_shape(1, 0, 0, W, Inches(0.18)); bar.fill.solid(); bar.fill.fore_color.rgb = ACCENT; bar.line.fill.background()
        add_text(s, Inches(0.6), Inches(0.35), Inches(12), Inches(0.9), [sl["title"]], size=28, bold=True)
        has_img = sl.get("image") and os.path.exists(sl["image"])
        has_bul = bool(sl.get("bullets"))
        has_tab = bool(sl.get("table"))
        if has_bul:
            width = Inches(6.0) if (has_img or has_tab) else Inches(12.0)
            add_text(s, Inches(0.6), Inches(1.4), width, Inches(5.5), sl["bullets"], size=18, bullet=True)
        if has_img:
            left = Inches(6.9) if has_bul else Inches(1.5)
            maxw = Inches(6.0) if has_bul else Inches(10.3)
            pic = s.shapes.add_picture(sl["image"], left, Inches(1.4))
            ratio = min(maxw / pic.width, Inches(5.5) / pic.height)
            pic.width = int(pic.width * ratio); pic.height = int(pic.height * ratio)
            if not has_bul:
                pic.left = int((W - pic.width) / 2)
        if has_tab:
            rows = sl["table"]
            left = Inches(6.9) if has_bul else Inches(0.8)
            width = Inches(6.0) if has_bul else Inches(11.7)
            tbl = s.shapes.add_table(len(rows), len(rows[0]), left, Inches(1.5), width, Inches(0.4) * len(rows)).table
            for r, row in enumerate(rows):
                for c, val in enumerate(row):
                    cell = tbl.cell(r, c); cell.text = str(val)
                    for p in cell.text_frame.paragraphs:
                        for run in p.runs:
                            style_run(run, 12 if r else 13, bold=(r == 0))
        add_text(s, Inches(0.6), Inches(7.0), Inches(12), Inches(0.4), [f"{i} / {len(spec['slides']) + 1}"], size=10, color=MUTED)
        if sl.get("notes"):
            s.notes_slide.notes_text_frame.text = sl["notes"]
    prs.save(out)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default="slides/content.yaml")
    ap.add_argument("--out", default="slides/deck.pptx")
    ap.add_argument("--font", default="Calibri", help="font for all text, e.g. 'Microsoft YaHei' for a Chinese deck")
    args = ap.parse_args()
    global FONT
    FONT = args.font
    with open(args.spec) as f:
        spec = yaml.safe_load(f)
    build(spec, args.out)


if __name__ == "__main__":
    main()
