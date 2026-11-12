"""Assemble docs/study_guide/ch*.md into one self-contained HTML handbook (artifact fragment).

    python scripts/build_study_guide.py --out /path/to/study_guide.html
    python scripts/build_study_guide.py --out report/study_guide_zh.html --standalone
"""
import argparse
import base64
import html as html_mod
import mimetypes
import re
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs" / "study_guide"
COMPRESS = False
MAX_WIDTH, QUALITY = 1100, 68

CSS = """
/* layout: sidebar chapter list on wide screens, stacked on phones; one reading column */
:root{--bg:#fbfaf7;--fg:#1d2126;--muted:#5d6670;--line:#d9d6ce;--head:#f1efe8;--accent:#1f5f8b;--card:#f5f3ed;--mark:#fff3c4;
      --serif:"Songti SC","Noto Serif CJK SC","Source Han Serif SC",Georgia,serif;
      --sans:-apple-system,"PingFang SC","Hiragino Sans GB","Microsoft YaHei",Helvetica,sans-serif;
      --mono:"SF Mono",Menlo,Consolas,monospace}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#15181c;--fg:#e4e2dc;--muted:#a0a6ad;--line:#343a41;--head:#1f2429;--accent:#7fb3dc;--card:#1b1f24;--mark:#4a3f12;color-scheme:dark}}
:root[data-theme="dark"]{--bg:#15181c;--fg:#e4e2dc;--muted:#a0a6ad;--line:#343a41;--head:#1f2429;--accent:#7fb3dc;--card:#1b1f24;--mark:#4a3f12;color-scheme:dark}
body{background:var(--bg);color:var(--fg);font-family:var(--sans);font-size:16px;line-height:1.8;margin:0;
     padding-block:24px 64px;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px))}
.wrap{display:flex;gap:40px;max-width:1180px;margin:0 auto;align-items:flex-start}
nav.toc{flex:0 0 240px;position:sticky;top:12px;max-height:calc(100vh - 24px);overflow-y:auto;font-size:.9em;border-right:1px solid var(--line);padding-right:12px}
nav.toc h2{font-size:1em;margin:.2em 0 .6em;font-family:var(--serif)}
nav.toc ol{list-style:none;padding:0;margin:0}
nav.toc li{margin:0 0 .35em}
nav.toc a{color:var(--fg);text-decoration:none;display:block;padding:3px 6px;border-radius:4px}
nav.toc a:hover,nav.toc a.current{background:var(--head);color:var(--accent)}
nav.toc .n{color:var(--muted);font-variant-numeric:tabular-nums;margin-right:.4em}
main{flex:1 1 auto;min-width:0;max-width:70ch}
@media (max-width:860px){.wrap{display:block}nav.toc{position:static;max-height:none;border-right:none;border-bottom:1px solid var(--line);padding:0 0 12px;margin-bottom:24px}main{max-width:none}}
h1{font-family:var(--serif);font-size:1.9em;line-height:1.3;text-wrap:balance;margin:0 0 .3em}
.sub{color:var(--muted);margin:0 0 2em}
section.ch{padding-top:8px;margin-bottom:56px;border-top:3px solid var(--accent)}
section.ch>h1{font-size:1.55em;margin:.6em 0 .4em}
h2{font-family:var(--serif);font-size:1.3em;margin:2em 0 .6em;padding-bottom:.2em;border-bottom:1px solid var(--line);text-wrap:balance}
h3{font-size:1.08em;margin:1.6em 0 .5em}
p{margin:.8em 0}
a{color:var(--accent)}
.tbl{overflow-x:auto;margin:1em 0}
table{border-collapse:collapse;font-size:.88em;min-width:100%;font-variant-numeric:tabular-nums}
th,td{border:1px solid var(--line);padding:5px 9px;text-align:left;vertical-align:top}
th{background:var(--head)}
img{max-width:100%;height:auto;display:block;margin:1.2em auto;border-radius:4px}
code{font-family:var(--mono);background:var(--head);padding:1px 5px;border-radius:3px;font-size:.86em}
pre{background:var(--head);padding:12px 14px;border-radius:6px;overflow-x:auto;font-size:.84em;line-height:1.5}
pre code{background:none;padding:0}
blockquote{border-left:3px solid var(--accent);margin:1em 0;padding:.2em 1em;color:var(--muted)}
strong{font-weight:650}
details{border:1px solid var(--line);border-radius:6px;padding:6px 12px;margin:.6em 0;background:var(--card)}
summary{cursor:pointer;color:var(--accent);font-weight:600}
.chnav{display:flex;justify-content:space-between;gap:12px;margin-top:32px;font-size:.92em}
.chnav a{text-decoration:none}
mark{background:var(--mark);color:inherit;padding:0 2px}
"""

JS = """
(function(){
  var links=[].slice.call(document.querySelectorAll('nav.toc a'));
  var secs=links.map(function(a){return document.getElementById(a.getAttribute('href').slice(1));});
  function update(){
    var y=window.scrollY+120, cur=0;
    secs.forEach(function(s,i){ if(s && s.offsetTop<=y) cur=i; });
    links.forEach(function(a,i){ a.classList.toggle('current', i===cur); });
  }
  window.addEventListener('scroll', update, {passive:true}); update();
  if(location.hash){ var el=document.getElementById(location.hash.slice(1)); if(el){ setTimeout(function(){ el.scrollIntoView(); }, 50); } }
})();
"""


def embed_images(body: str, base: Path) -> str:
    def repl(m):
        src = m.group(1)
        p = (base / src).resolve()
        if not p.exists():
            return m.group(0)
        mime = mimetypes.guess_type(p.name)[0] or "image/png"
        data = p.read_bytes()
        if COMPRESS and len(data) > 40_000:           # large figures: JPEG at 1100 px keeps the page small enough to upload
            try:
                import io
                from PIL import Image
                im = Image.open(io.BytesIO(data)).convert("RGBA")
                bg = Image.new("RGB", im.size, "white"); bg.paste(im, mask=im.split()[3])
                if bg.width > MAX_WIDTH:
                    bg = bg.resize((MAX_WIDTH, round(bg.height * MAX_WIDTH / bg.width)), Image.LANCZOS)
                buf = io.BytesIO(); bg.save(buf, "JPEG", quality=QUALITY, optimize=True)
                data, mime = buf.getvalue(), "image/jpeg"
            except Exception:
                pass
        return f'src="data:{mime};base64,{base64.b64encode(data).decode()}"'
    return re.sub(r'src="([^"]+)"', repl, body)


def render_chapter(path: Path, idx: int, n: int, titles: list) -> tuple[str, str]:
    text = path.read_text(encoding="utf-8")
    m = re.search(r"^#\s+(.+)$", text, flags=re.M)
    title = m.group(1).strip() if m else path.stem
    text = text[m.end():] if m else text
    body = markdown.markdown(text, extensions=["tables", "fenced_code", "toc"], extension_configs={"toc": {"toc_depth": "2-3"}})
    body = body.replace("<table>", '<div class="tbl"><table>').replace("</table>", "</table></div>")
    body = embed_images(body, path.parent)
    cid = path.stem.split("_")[0]
    prev_link = f'<a href="#{titles[idx-1][0]}">← {titles[idx-1][1]}</a>' if idx > 0 else "<span></span>"
    next_link = f'<a href="#{titles[idx+1][0]}">{titles[idx+1][1]} →</a>' if idx < n - 1 else "<span></span>"
    sec = f'<section class="ch" id="{cid}"><h1>{html_mod.escape(title)}</h1>{body}<div class="chnav">{prev_link}{next_link}</div></section>'
    return title, sec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--standalone", action="store_true", help="full HTML document instead of an artifact fragment")
    ap.add_argument("--title", default="深度对冲学习手册")
    ap.add_argument("--compress", action="store_true", help="re-encode large figures as JPEG (smaller page)")
    ap.add_argument("--max_width", type=int, default=1100, help="with --compress: maximum figure width in pixels")
    ap.add_argument("--quality", type=int, default=68, help="with --compress: JPEG quality")
    a = ap.parse_args()
    global COMPRESS, MAX_WIDTH, QUALITY
    COMPRESS = a.compress; MAX_WIDTH = a.max_width; QUALITY = a.quality
    files = sorted(GUIDE.glob("ch*.md"))
    if not files:
        raise SystemExit("no chapters found")
    titles = []
    for f in files:
        m = re.search(r"^#\s+(.+)$", f.read_text(encoding="utf-8"), flags=re.M)
        titles.append((f.stem.split("_")[0], (m.group(1).strip() if m else f.stem)))
    sections = []
    for i, f in enumerate(files):
        _, sec = render_chapter(f, i, len(files), titles)
        sections.append(sec)
    toc = "".join(f'<li><a href="#{cid}">{html_mod.escape(t)}</a></li>' for cid, t in titles)
    body = (f'<div class="wrap"><nav class="toc"><h2>目录</h2><ol>{toc}</ol></nav>'
            f'<main><h1>{html_mod.escape(a.title)}</h1><p class="sub">给组员的完整理解版：先讲透，再提炼。数字与结论以正式报告为准。</p>'
            + "".join(sections) + "</main></div>")
    frag = (f'<title>{html_mod.escape(a.title)}</title><meta name="claude:viewport-fit-sides" content="cover">'
            f"<style>{CSS}</style>{body}<script>{JS}</script>")
    html = frag
    if a.standalone:
        html = (f'<!doctype html><html lang="zh"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
                f'<title>{html_mod.escape(a.title)}</title><style>{CSS}</style></head><body>{body}<script>{JS}</script></body></html>')
    Path(a.out).write_text(html, encoding="utf-8")
    print("wrote", a.out, f"{len(html)/1e6:.2f} MB", "chapters:", len(files))


if __name__ == "__main__":
    main()
