"""Тезисы речи в HTML (docs/speech.md → docs/speech.html): у каждого блока тезисы и пояснение под ними.

    uv run python scripts/speech_html.py
"""

from __future__ import annotations

import base64
import html
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC, OUT = ROOT / "docs/speech.md", ROOT / "docs/speech.html"
ASSETS = ROOT / "src/flow/assets"


def inline(text: str) -> str:
    t = html.escape(text, quote=False)
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"`(.+?)`", r"<code>\1</code>", t)
    return re.sub(r"\[(.+?)\]\((.+?)\)", r'<a href="\2">\1</a>', t)


def bullets(lines: list[str]) -> str:
    """Список с вложенностью по отступу (2 пробела)."""
    out, depth = [], -1
    for line in lines:
        level = (len(line) - len(line.lstrip(" "))) // 2
        while depth < level:
            out.append("<ul>")
            depth += 1
        while depth > level:
            out.append("</ul>")
            depth -= 1
        out.append(f"<li>{inline(line.strip()[2:])}</li>")
    out += ["</ul>"] * (depth + 1)
    return "".join(out)


def blocks(part: str) -> dict[int, tuple[str, list[str]]]:
    """«**N. Заголовок**» и строки до следующего такого заголовка."""
    res, cur = {}, None
    for line in part.splitlines():
        m = re.match(r"^\*\*(\d+)\.\s*(.+?)\*\*\s*(.*)$", line)
        if m:
            cur = int(m.group(1))
            res[cur] = (m.group(2).rstrip("."), [m.group(3)] if m.group(3) else [])
        elif cur is not None and line.strip():
            res[cur][1].append(line)
    return res


def main() -> None:
    md = SRC.read_text(encoding="utf-8")
    theses = blocks(md.split("## Тезисы", 1)[1].split("## Пояснения", 1)[0])
    notes = blocks(md.split("## Пояснения", 1)[1])
    sub = md.splitlines()[2] if len(md.splitlines()) > 2 else ""
    cards = []
    for n, (title, lines) in theses.items():
        note = notes.get(n, ("", []))[1]
        note_html = ""
        if note:
            paras, items = [], []
            for line in note:
                if line.lstrip().startswith("- "):
                    items.append(line)
                else:
                    if items:
                        paras.append(bullets(items))
                        items = []
                    paras.append(f"<p>{inline(line)}</p>")
            if items:
                paras.append(bullets(items))
            note_html = f'<div class="note">{"".join(paras)}</div>'
        cards.append(f'<section><div class="n">{n}</div><div class="body"><h2>{inline(title)}</h2>'
                     f'<div class="th">{bullets([x for x in lines if x.lstrip().startswith("- ")])}</div>{note_html}</div></section>')
    font = {k: base64.b64encode((ASSETS / f"manrope-{k}.woff2").read_bytes()).decode() for k in ("latin", "cyrillic")}
    page = f"""<!doctype html><html lang="ru"><head><meta charset="utf-8"><title>Flow — тезисы речи</title><style>
@font-face{{font-family:Manrope;font-weight:200 800;src:url(data:font/woff2;base64,{font["latin"]}) format("woff2");unicode-range:U+0000-00FF,U+2000-206F,U+2190-21FF}}
@font-face{{font-family:Manrope;font-weight:200 800;src:url(data:font/woff2;base64,{font["cyrillic"]}) format("woff2");unicode-range:U+0400-045F}}
*{{box-sizing:border-box;margin:0;padding:0;border:0;border-radius:0}}
body{{background:#09090b;color:#fafafa;font-family:Manrope,system-ui,sans-serif;font-size:15px;padding:24px;max-width:1100px;margin:0 auto}}
h1{{font-size:24px;font-weight:800}}.sub{{color:#a1a1aa;margin:6px 0 18px;font-size:13px}}
section{{background:#18181b;margin-bottom:2px;display:grid;grid-template-columns:44px 1fr;gap:14px;padding:16px 18px}}
.n{{font-size:26px;font-weight:800;color:#52525b;line-height:1}}
h2{{font-size:18px;font-weight:800;margin-bottom:8px}}
.th ul{{list-style:none}}.th li{{padding:3px 0 3px 14px;position:relative;line-height:1.45}}
.th li::before{{content:"";position:absolute;left:0;top:11px;width:6px;height:2px;background:#facc15}}
.th ul ul{{margin-left:14px}}.th ul ul li::before{{background:#71717a}}
.note{{background:#27272a;color:#d4d4d8;font-size:13.5px;line-height:1.55;padding:10px 12px;margin-top:10px}}
.note p+p,.note ul+p,.note p+ul{{margin-top:6px}}.note ul{{margin-left:16px}}.note li{{margin:2px 0}}
code{{background:#3f3f46;padding:0 4px;font-size:12.5px}}a{{color:#fafafa}}b{{font-weight:800}}
@media print{{body{{background:#fff;color:#000}}section{{background:#f4f4f5}}.note{{background:#e4e4e7;color:#18181b}}.n{{color:#a1a1aa}}}}
</style></head><body><h1>Flow — тезисы речи для экспертов</h1><div class="sub">{inline(sub)}</div>
{"".join(cards)}</body></html>"""
    OUT.write_text(page, encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()
