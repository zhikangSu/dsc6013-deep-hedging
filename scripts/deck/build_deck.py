"""Assemble the single-file HTML presentation.

    python scripts/deck/collect_data.py     # results -> slides/deck/data.json
    python scripts/deck/build_deck.py       # sources + data -> slides/deck.html, slides/讲稿.md, slides/讲稿_中英对照.md

Sources live in slides/deck/: template.html, deck.css, engine.js, viz_a.js, viz_b.js, slides.html, data.json,
cityu_logo.svg. The output has no local dependencies: open slides/deck.html in any browser.

The university logo (cityu_logo.svg, transparent background) is embedded once in the CSS and shown large at the top
left of the title slide and small at the top right of every other slide.
"""
import base64
import html
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "slides", "deck")
read = lambda name: open(os.path.join(SRC, name), encoding="utf-8").read()


def export_notes(slides_html: str, data_note: str) -> str:
    """The speaker notes as a script, Chinese then English, one section per slide."""
    out = ["# 讲稿（由 slides/deck/slides.html 的备注生成，勿手改）", "", data_note, ""]
    strip = lambda s: html.unescape(re.sub(r"<[^>]+>", "", s)).strip()
    for lang, title in (("zh", "## 中文"), ("en", "## English")):
        out += [title, ""]
        for m in re.finditer(r'<section class="slide([^"]*)" id="([^"]+)"[^>]*>(.*?)</section>', slides_html, flags=re.S):
            cls, sid, body = m.groups()
            h = re.search(r"<h[12][^>]*>(.*?)</h[12]>", body, flags=re.S)
            head = ""
            if h:
                t = re.search(rf'<span lang="{lang}">(.*?)</span>(?=<span lang=|$)', h.group(1), flags=re.S)
                head = strip(re.sub(r"<br\s*/?>", " " if lang == "en" else "", t.group(1) if t else h.group(1)))
            notes = re.search(rf'<aside class="notes">.*?<div lang="{lang}">(.*?)</div>', body, flags=re.S)
            out.append(f"### {'备用页 · ' if 'backup' in cls and lang == 'zh' else 'Backup · ' if 'backup' in cls else ''}{head}")
            out.append("")
            if notes:
                for p in re.finditer(r'<p data-s="(\d+)">(.*?)</p>', notes.group(1), flags=re.S):
                    out.append(f"{'（点击 ' + p.group(1) + '）' if lang == 'zh' else '(click ' + p.group(1) + ') '}{strip(p.group(2))}")
                    out.append("")
    return "\n".join(out)


def export_bilingual(slides_html: str) -> str:
    """The speaker notes with Chinese and English side by side: one table per slide, one row per click."""
    strip = lambda s: html.unescape(re.sub(r"<[^>]+>", "", s)).strip().replace("|", "\\|").replace("\n", " ")
    zh_len = lambda t: len(re.findall(r"[一-鿿]", t)) + len(re.findall(r"[0-9]", t)) + 2 * len(re.findall(r"[A-Za-z]+", t))
    main, backup, tz, te = [], [], 0, 0
    n = 0
    for m in re.finditer(r'<section class="slide([^"]*)" id="([^"]+)"[^>]*>(.*?)</section>', slides_html, flags=re.S):
        cls, sid, body = m.groups()
        is_backup = "backup" in cls
        h = re.search(r"<h[12][^>]*>(.*?)</h[12]>", body, flags=re.S)
        head = {}
        for lang in ("zh", "en"):
            t = re.search(rf'<span lang="{lang}">(.*?)</span>(?=<span lang=|$)', h.group(1), flags=re.S) if h else None
            head[lang] = strip(re.sub(r"<br\s*/?>", " " if lang == "en" else "", t.group(1) if t else (h.group(1) if h else sid)))
        notes = {}
        for lang in ("zh", "en"):
            blk = re.search(rf'<aside class="notes">.*?<div lang="{lang}">(.*?)</div>', body, flags=re.S)
            notes[lang] = {int(a): strip(b) for a, b in re.findall(r'<p data-s="(\d+)">(.*?)</p>', blk.group(1), flags=re.S)} if blk else {}
        steps = sorted(set(notes["zh"]) | set(notes["en"]))
        if not steps:
            continue
        out = backup if is_backup else main
        if is_backup:
            out.append(f"### 备用页 · {head['zh']}\n\n*Backup · {head['en']}*\n")
        else:
            n += 1
            z = sum(zh_len(v) for v in notes["zh"].values()); e = sum(len(v.split()) for v in notes["en"].values())
            tz += z; te += e
            out.append(f"### {n}. {head['zh']}\n\n*{head['en']}*\n\n中文约 {z / 270 * 60:.0f} 秒 · English about {e / 150 * 60:.0f} s\n")
        out += ["| 点击 | 中文 | English |", "|:-:|---|---|"]
        out += [f"| {k} | {notes['zh'].get(k, '')} | {notes['en'].get(k, '')} |" for k in steps]
        out.append("")
    top = ["# 讲稿（中英对照）", "", "由 `slides/deck/slides.html` 的备注生成，勿手改；修改讲稿请改幻灯片备注后运行 `python scripts/deck/build_deck.py`。", "",
           f"正文 {n} 页。按每分钟 270 个音节估算，中文 {tz / 270:.1f} 分钟；按每分钟 150 词估算，英文 {te / 150:.1f} 分钟。"
           "“点击”一列是该段对应的动画步数（0 是翻到这一页时）。数字以幻灯片上显示的为准。", "", "## 正文", ""]
    return "\n".join(top + main + ["## 备用页（问答时使用）", ""] + backup)


def with_logo(slides_html: str, css: str) -> tuple[str, str]:
    """Put a logo box at the start of every slide and the logo itself, as a data URI, into the CSS."""
    path = os.path.join(SRC, "cityu_logo.svg")
    if not os.path.exists(path):
        return slides_html, css
    uri = "data:image/svg+xml;base64," + base64.b64encode(open(path, "rb").read()).decode()
    def box(m):
        where = "on-title" if "s-title" in m.group(1) else "on-slide"
        return m.group(0) + f'\n    <div class="brand {where}" role="img" aria-label="City University of Hong Kong"></div>'
    return re.sub(r'<section class="slide([^"]*)"[^>]*>', box, slides_html), css.replace("__CITYU_LOGO__", uri)


def main():
    page = read("template.html")
    slides = read("slides.html")
    js = "\n".join(read(f) for f in ("engine.js", "viz_a.js", "viz_b.js"))
    slides_logo, css = with_logo(slides, read("deck.css"))
    page = page.replace("/*__CSS__*/", css).replace("<!--__SLIDES__-->", slides_logo)
    page = page.replace("/*__DATA__*/", read("data.json")).replace("/*__JS__*/", js)
    out = os.path.join(ROOT, "slides", "deck.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(page)
    print("wrote", out, f"{os.path.getsize(out) / 1e3:.0f} kB")
    # fragment for a claude.ai artifact: same deck without the document skeleton (the host supplies it)
    head, body = page.split("</head>", 1)
    frag = "<title>深度对冲汇报</title>\n" + head[head.index('<link rel="preconnect"'):] + body.replace("<body>", "").replace("</body>", "").replace("</html>", "")
    with open(os.path.join(ROOT, "slides", "deck", "deck_artifact.html"), "w", encoding="utf-8") as f:
        f.write(frag)
    note = "数字以幻灯片上显示的为准。按 N 可以在演示里直接看到当前这一步对应的讲稿。正文 11 页按 7 分钟准备。"
    with open(os.path.join(ROOT, "slides", "讲稿.md"), "w", encoding="utf-8") as f:
        f.write(export_notes(slides, note))
    with open(os.path.join(ROOT, "slides", "讲稿_中英对照.md"), "w", encoding="utf-8") as f:
        f.write(export_bilingual(slides))


if __name__ == "__main__":
    main()
