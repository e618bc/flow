"""Страница с роликами для показа (runs/showcase/index.html): видео с распознаванием, подписи по-русски.

Ролики (flow render — по готовым прогонам, без детектора, ~1 мин счёта на минуту видео):

    uv run flow render runs/kabukicho2_sample/20261204_1200 --out runs/showcase/kabukicho_1200.mp4 --start 60 --duration 120 --camera configs/cameras/kabukicho2
    uv run flow render runs/kabukicho2_sample/20261204_0800 --out runs/showcase/kabukicho_0800.mp4 --start 60 --duration 90 --camera configs/cameras/kabukicho2
    uv run flow render runs/kabukicho2_sample/20261204_1800 --out runs/showcase/kabukicho_1800.mp4 --start 60 --duration 90 --camera configs/cameras/kabukicho2
    uv run flow render runs/m20 --out runs/showcase/bucharest_1511.mp4 --start 660 --duration 90 --camera configs/cameras/bucharest_victoriei
    uv run flow render runs/day_sample/20261204_1800 --out runs/showcase/bucharest_1801.mp4 --start 60 --duration 60 --camera configs/cameras/bucharest_victoriei
    uv run python scripts/showcase_page.py
"""

from __future__ import annotations

import base64
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "showcase"
ASSETS = ROOT / "src" / "flow" / "assets"
CLIPS = [
    ("kabukicho_1200.mp4", "Токио, Кабукитё, 12:01–12:03", "Обед: плотный поток, разгрузка грузовиков. Водитель в кабине не считается пешеходом."),
    ("kabukicho_0800.mp4", "Токио, Кабукитё, 08:01–08:02", "Утро: на этом отрезке человек вручную считал пересечения — полнота 80%, точность 97%."),
    ("kabukicho_1800.mp4", "Токио, Кабукитё, 18:01–18:02", "Вечер, искусственный свет."),
    ("bucharest_1511.mp4", "Бухарест, Calea Victoriei, 15:11–15:12", "Сложный случай: деревья и столбики закрывают людей, треки рвутся и сшиваются (+N у номера)."),
    ("bucharest_1801.mp4", "Бухарест, Calea Victoriei, 18:01", "Темно, пробка: водители и пассажиры за стеклом не попадают в пешеходов."),
]

font = {k: base64.b64encode((ASSETS / f"manrope-{k}.woff2").read_bytes()).decode() for k in ("latin", "cyrillic")}
items = "".join(
    f'<div class="clip"><video src="{f}" controls muted loop preload="metadata"></video>'
    f'<div class="cap"><b>{title}</b><span>{note}</span></div></div>'
    for f, title, note in CLIPS if (OUT / f).exists())
html = f"""<!doctype html><html lang="ru"><head><meta charset="utf-8"><title>Flow — видео с распознаванием</title><style>
@font-face{{font-family:Manrope;font-weight:200 800;src:url(data:font/woff2;base64,{font["latin"]}) format("woff2");unicode-range:U+0000-00FF,U+2000-206F}}
@font-face{{font-family:Manrope;font-weight:200 800;src:url(data:font/woff2;base64,{font["cyrillic"]}) format("woff2");unicode-range:U+0400-045F}}
*{{box-sizing:border-box;margin:0;padding:0;border:0;border-radius:0}}
body{{background:#09090b;color:#fafafa;font-family:Manrope,system-ui,sans-serif;font-size:13px;padding:16px 20px}}
h1{{font-size:18px;font-weight:800;margin-bottom:4px}}.muted{{color:#a1a1aa;margin-bottom:12px;max-width:1100px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(620px,1fr));gap:2px}}
.clip{{background:#18181b}}.clip video{{width:100%;display:block;background:#000}}
.cap{{padding:8px 10px;display:flex;flex-direction:column;gap:2px}}.cap span{{color:#a1a1aa}}
</style></head><body><h1>Flow — видео с распознаванием</h1>
<div class="muted">Рамка и номер — трек человека; «+N» — трек сшит после обрыва N раз; хвост — путь за 3 с; зелёная точка — человек появился, красная — исчез; подписи у рамки — что при нём (bag — рюкзак, hbag — сумка, case — чемодан, bike — велосипед, moto — мотоцикл, dog — собака). Светлые области с буквами — зоны входа и выхода камеры. Головы пикселизованы, лиц нет.</div>
<div class="grid">{items}</div></body></html>"""
(OUT / "index.html").write_text(html, encoding="utf-8")
print(OUT / "index.html")
