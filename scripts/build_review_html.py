"""Render review copies as self-contained HTML (images embedded), so nobody needs Word.

    python scripts/build_review_html.py --md report/report_zh.md --out report/report_zh.html
    python scripts/build_review_html.py --slides slides/content_zh.yaml --out slides/content_zh.html
"""
import argparse
import base64
import mimetypes
import re
from pathlib import Path

import markdown
import yaml

CSS = """
body{max-width:900px;margin:40px auto;padding:0 20px;font-family:-apple-system,"PingFang SC","Microsoft YaHei",Helvetica,sans-serif;
     line-height:1.65;color:#1f2328;background:#fff}
h1{font-size:1.7em;border-bottom:2px solid #ddd;padding-bottom:.3em}
h2{font-size:1.35em;margin-top:2em;border-bottom:1px solid #eee;padding-bottom:.2em}
h3{font-size:1.1em;margin-top:1.6em}
table{border-collapse:collapse;margin:1em 0;font-size:.92em;width:100%}
th,td{border:1px solid #d0d7de;padding:5px 9px;text-align:left;vertical-align:top}
th{background:#f6f8fa}
img{max-width:100%;display:block;margin:1em auto}
code{background:#f6f8fa;padding:1px 4px;border-radius:3px;font-size:.9em}
.slide{border:1px solid #d0d7de;border-radius:8px;padding:18px 24px;margin:26px 0;background:#fafbfc}
.slide h2{margin-top:0;border:none}
.slide .num{color:#888;font-size:.85em}
.notes{color:#57606a;font-size:.9em;border-top:1px dashed #ccc;margin-top:12px;padding-top:8px}
"""


def embed_images(html: str, base: Path) -> str:
    def repl(m):
        src = m.group(1)
        p = (base / src).resolve()
        if not p.exists():
            return m.group(0)
        mime = mimetypes.guess_type(p.name)[0] or "image/png"
        data = base64.b64encode(p.read_bytes()).decode()
        return f'src="data:{mime};base64,{data}"'
    return re.sub(r'src="([^"]+)"', repl, html)


def md_to_html(md_path: Path) -> str:
    text = md_path.read_text(encoding="utf-8")
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    body = markdown.markdown(text, extensions=["tables", "fenced_code"])
    return embed_images(body, md_path.parent)


def slides_to_html(spec_path: Path) -> str:
    spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    root = spec_path.parent.parent
    parts = [f"<h1>{spec['title']}</h1><p>{spec.get('subtitle', '')}</p><p>{' · '.join(spec.get('authors', []))}</p>"]
    for i, s in enumerate(spec["slides"], start=2):
        md = [f"## {s['title']}"]
        for b in s.get("bullets", []):
            md.append(f"- {b}")
        if s.get("table"):
            rows = s["table"]
            md.append("")
            md.append("| " + " | ".join(rows[0]) + " |")
            md.append("|" + "---|" * len(rows[0]))
            for r in rows[1:]:
                md.append("| " + " | ".join(r) + " |")
        if s.get("image"):
            md.append(f"\n![]({s['image']})")
        body = markdown.markdown("\n".join(md), extensions=["tables"])
        body = embed_images(body, root)
        notes = f'<div class="notes">备注：{s["notes"]}</div>' if s.get("notes") else ""
        parts.append(f'<div class="slide"><div class="num">第 {i} 页</div>{body}{notes}</div>')
    return "\n".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--md")
    ap.add_argument("--slides")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.md:
        title = Path(a.md).stem
        body = md_to_html(Path(a.md))
    else:
        title = Path(a.slides).stem
        body = slides_to_html(Path(a.slides))
    html = f'<!doctype html><html lang="zh"><head><meta charset="utf-8"><title>{title}</title><style>{CSS}</style></head><body>{body}</body></html>'
    Path(a.out).write_text(html, encoding="utf-8")
    print("wrote", a.out, f"{len(html)/1e6:.1f} MB")


if __name__ == "__main__":
    main()
