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


ARTIFACT_CSS = """
/* layout: one reading column, 68ch, generous margins; tables scroll in place */
:root{--bg:#fbfaf7;--fg:#1d2126;--muted:#5d6670;--line:#d9d6ce;--head:#f1efe8;--accent:#1f5f8b;--card:#f5f3ed;
      --serif:"Songti SC","Noto Serif CJK SC","Source Han Serif SC",Georgia,serif;
      --sans:-apple-system,"PingFang SC","Hiragino Sans GB","Microsoft YaHei",Helvetica,sans-serif}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#15181c;--fg:#e4e2dc;--muted:#a0a6ad;--line:#343a41;--head:#1f2429;--accent:#7fb3dc;--card:#1b1f24;color-scheme:dark}}
:root[data-theme="dark"]{--bg:#15181c;--fg:#e4e2dc;--muted:#a0a6ad;--line:#343a41;--head:#1f2429;--accent:#7fb3dc;--card:#1b1f24;color-scheme:dark}
body{background:var(--bg);color:var(--fg);font-family:var(--sans);font-size:16px;line-height:1.75;margin:0;
     padding-block:32px 64px;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px))}
main{max-width:68ch;margin:0 auto;min-width:0}
h1{font-family:var(--serif);font-size:1.8em;line-height:1.3;text-wrap:balance;margin:0 0 .6em}
h2{font-family:var(--serif);font-size:1.35em;margin:2.2em 0 .6em;padding-bottom:.25em;border-bottom:1px solid var(--line);text-wrap:balance}
h3{font-size:1.08em;margin:1.6em 0 .5em}
p{margin:.8em 0}
a{color:var(--accent)}
.tbl{overflow-x:auto;margin:1em 0}
table{border-collapse:collapse;font-size:.88em;min-width:100%;font-variant-numeric:tabular-nums}
th,td{border:1px solid var(--line);padding:5px 9px;text-align:left;vertical-align:top;white-space:nowrap}
td:first-child,th:first-child{white-space:normal;min-width:12em}
th{background:var(--head)}
img{max-width:100%;height:auto;display:block;margin:1.2em auto;border-radius:4px}
code{background:var(--head);padding:1px 5px;border-radius:3px;font-size:.88em}
em{color:var(--muted);font-style:normal;font-weight:600}
.slide{border:1px solid var(--line);border-radius:8px;padding:16px 20px;margin:24px 0;background:var(--card);min-width:0}
.slide h2{margin-top:0;border:none;font-family:var(--sans);font-size:1.15em}
.slide .num{color:var(--muted);font-size:.8em;letter-spacing:.06em;text-transform:uppercase}
.notes{color:var(--muted);font-size:.9em;border-top:1px dashed var(--line);margin-top:12px;padding-top:8px}
"""


# speaker script with Chinese and English side by side: prose wraps, the click column stays narrow,
# and below 640px each row stacks (click number, Chinese, English) instead of squeezing two columns
BILINGUAL_CSS = """
body,main{max-width:1080px;margin-left:auto;margin-right:auto}
table{table-layout:fixed;width:100%;min-width:0;font-size:.95em}
th,td{white-space:normal;line-height:1.7;padding:9px 12px}
td:first-child,th:first-child{width:3.2em;min-width:0;text-align:center;white-space:nowrap;color:var(--muted,#777)}
td:nth-child(3){font-family:Georgia,"Times New Roman",serif}
h3{margin-top:2.2em}
@media (max-width:640px){
  table,tbody,tr,td{display:block;width:auto}
  thead{display:none}
  tr{border:1px solid var(--line,#d0d7de);border-radius:6px;margin:10px 0;padding:4px 0}
  td{border:none;padding:6px 12px}
  td:first-child{width:auto;text-align:left;font-size:.8em}
  td:first-child::before{content:"点击 "}
}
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
    body = body.replace("<table>", '<div class="tbl"><table>').replace("</table>", "</table></div>")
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
        body = body.replace("<table>", '<div class="tbl"><table>').replace("</table>", "</table></div>")
        body = embed_images(body, root)
        notes = f'<div class="notes">备注：{s["notes"]}</div>' if s.get("notes") else ""
        parts.append(f'<div class="slide"><div class="num">第 {i} 页</div>{body}{notes}</div>')
    return "\n".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--md")
    ap.add_argument("--slides")
    ap.add_argument("--out", required=True)
    ap.add_argument("--artifact", action="store_true", help="emit a fragment for claude.ai artifacts (title + style + body, theme tokens)")
    ap.add_argument("--title", default=None)
    ap.add_argument("--bilingual", action="store_true", help="tables hold prose in two languages: a narrow first column and two equal text columns that wrap")
    a = ap.parse_args()
    if a.md:
        title = Path(a.md).stem
        body = md_to_html(Path(a.md))
    else:
        title = Path(a.slides).stem
        body = slides_to_html(Path(a.slides))
    title = a.title or title
    extra = BILINGUAL_CSS if a.bilingual else ""
    if a.artifact:
        html = (f'<title>{title}</title><meta name="claude:viewport-fit-sides" content="cover">'
                f'<style>{ARTIFACT_CSS}{extra}</style><main>{body}</main>')
    else:
        html = (f'<!doctype html><html lang="zh"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>{title}</title>'
                f'<style>{CSS}{extra}</style></head><body>{body}</body></html>')
    Path(a.out).write_text(html, encoding="utf-8")
    print("wrote", a.out, f"{len(html)/1e6:.1f} MB")


if __name__ == "__main__":
    main()
