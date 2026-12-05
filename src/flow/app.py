"""Приложение статистики для сотрудника службы: `flow app` → http://localhost:8000.

- `/` — список камер карточками: место, период, сколько людей в час, час пик, профиль по часам;
- `/camera/<камера>` — страница камеры (flow.report): карта, потоки, профиль, коляски, качество;
- `/api/cameras`, `/api/cameras/<камера>/stats.json` — то же числами, для выгрузки и интеграции.

Данные — только из папки данных (data/cameras/*/stats.json, см. flow.camera). Приложение ничего не считает:
агрегаты готовит `flow analyze` / `flow stats`. Сервер — стандартная библиотека Python, без зависимостей.
"""

from __future__ import annotations

import base64
import html
import json
import threading
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

from flow.camera import Camera, list_cameras, load

ASSETS = Path(__file__).parent / "assets"
MONTHS = ["января", "февраля", "марта", "апреля", "мая", "июня", "июля", "августа", "сентября", "октября",
          "ноября", "декабря"]


def num(v: float) -> str:
    return f"{round(v):,}".replace(",", " ")


def pct(share: float) -> str:
    return f"{share * 100:.1f}".replace(".", ",") + "%"


def duration(seconds: float) -> str:
    h, m = divmod(round(seconds / 60), 60)
    return f"{h} ч {m:02d} мин" if h else f"{m} мин"


def card_data(cam: Camera) -> dict | None:
    """Главное о месте для карточки — из stats.json камеры."""
    s = cam.read("stats.json")
    if s is None:
        return None
    hours: dict[int, list[float]] = {}
    for b in s["bins"]:
        v = b["per_hour"].get("walking")
        if v is not None and b["observed_s"] >= 60:
            hours.setdefault(datetime.fromisoformat(b["start"]).hour, []).append(v)
    profile = {h: sum(v) / len(v) for h, v in hours.items()}
    p = s["period"]
    t0, t1 = datetime.fromisoformat(p["start"]), datetime.fromisoformat(p["end"])
    total = sum(s["totals"].get(m, 0) for m in s["modes"])
    peak = max(profile, key=profile.get) if profile else None
    return {
        "name": cam.name,
        "title": cam.title,
        "date": f"{t0.day} {MONTHS[t0.month - 1]} {t0.year}" if s.get("has_wall_time") else "время записи не указано",
        "span": f"{t0:%H:%M}–{t1:%H:%M}" if s.get("has_wall_time") else "",
        "observed": duration(p["observed_s"]),
        "pieces": p["runs"],
        "per_hour": s["totals"]["walking"] / max(p["observed_s"], 1) * 3600,
        "peak_hour": peak,
        "peak_value": profile.get(peak) if peak is not None else None,
        "profile": profile,
        "riders_share": (s["totals"].get("bicycle", 0) + s["totals"].get("motorcycle", 0)) / total if total else 0,
        "strollers": s["totals"]["tags"].get("stroller", 0),
        "wheelchairs": s["totals"]["tags"].get("wheelchair", 0),
        "has_bg": cam.file("background.jpg").exists(),
    }


def sparkline(profile: dict[int, float], w: int = 480, h: int = 64) -> str:
    top = max(profile.values(), default=0) or 1
    bw = w / 24
    bars = []
    for hour in range(24):
        x = hour * bw + 1
        if hour in profile:
            bh = max(2.0, profile[hour] / top * (h - 4))
            bars.append(f'<rect x="{x:.1f}" y="{h - bh:.1f}" width="{bw - 2:.1f}" height="{bh:.1f}" fill="#fafafa"/>')
        else:
            bars.append(f'<rect x="{x:.1f}" y="{h - 2}" width="{bw - 2:.1f}" height="2" fill="#3f3f46"/>')
    ticks = "".join(f'<span style="left:{hh / 24 * 100:.2f}%">{hh}</span>' for hh in (0, 6, 12, 18))
    return (f'<svg viewBox="0 0 {w} {h}" preserveAspectRatio="none" class="spark">{"".join(bars)}</svg>'
            f'<div class="ticks">{ticks}<span style="right:0">24</span></div>')


def cards_page(data: Path) -> str:
    cams = [(c, card_data(c)) for c in list_cameras(data)]
    cams = [(c, d) for c, d in cams if d is not None]
    cards = []
    for cam, d in cams:
        img = f'<img src="/camera/{cam.name}/background.jpg" alt="">' if d["has_bg"] else '<div class="noimg"></div>'
        peak = (f'<div class="kv"><b>{d["peak_hour"]:02d}:00</b><span>час пик, {num(d["peak_value"])} в час</span></div>'
                if d["peak_hour"] is not None else "")
        extra = []
        if d["riders_share"]:
            extra.append(f'<div class="kv"><b>{pct(d["riders_share"])}</b><span>на велосипедах и мотоциклах</span></div>')
        if d["strollers"] or d["wheelchairs"]:
            extra.append(f'<div class="kv"><b>{d["strollers"]} / {d["wheelchairs"]}</b><span>детских колясок / кресел-колясок</span></div>')
        cards.append(f'''<a class="card" href="/camera/{cam.name}">{img}
<div class="body"><h2>{html.escape(d["title"])}</h2>
<div class="meta">{d["date"]}{", " + d["span"] if d["span"] else ""}. Наблюдали {d["observed"]} ({d["pieces"]} отрезков)</div>
<div class="kvs"><div class="kv"><b>{num(d["per_hour"])}</b><span>пешеходов в час в среднем</span></div>{peak}{"".join(extra)}</div>
<div class="label">Пешеходов в час по времени суток</div>{sparkline(d["profile"])}</div></a>''')
    empty = ('<div class="empty">Камер пока нет. Посчитайте видео: <code>uv run flow analyze ВИДЕО</code></div>'
             if not cards else "")
    return shell("Flow — камеры", f'''<header><div class="brand">Flow</div>
<div class="lead">Пешеходные потоки по камерам города. Выберите место.</div></header>
<main class="grid">{"".join(cards)}</main>{empty}''')


def shell(title: str, body: str) -> str:
    fonts = {k: base64.b64encode((ASSETS / f"manrope-{k}.woff2").read_bytes()).decode() for k in ("latin", "cyrillic")}
    return f"""<!doctype html><html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title><style>
@font-face{{font-family:Manrope;font-weight:200 800;src:url(data:font/woff2;base64,{fonts["latin"]}) format("woff2");unicode-range:U+0000-00FF,U+2000-206F}}
@font-face{{font-family:Manrope;font-weight:200 800;src:url(data:font/woff2;base64,{fonts["cyrillic"]}) format("woff2");unicode-range:U+0400-045F}}
*{{box-sizing:border-box;margin:0;padding:0;border:0;border-radius:0}}
body{{background:#09090b;color:#fafafa;font-family:Manrope,system-ui,sans-serif;font-size:14px;padding:20px 24px;max-width:1440px;margin:0 auto}}
header{{display:flex;align-items:baseline;gap:16px;margin-bottom:16px}}
.brand{{font-size:22px;font-weight:800}}.lead{{color:#a1a1aa}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(420px,1fr));gap:2px}}
.card{{background:#18181b;color:inherit;text-decoration:none;display:block}}
.card:hover{{background:#27272a}}
.card img,.noimg{{width:100%;aspect-ratio:16/9;object-fit:cover;display:block;background:#27272a}}
.body{{padding:14px 16px 16px}}h2{{font-size:18px;font-weight:800}}
.meta{{color:#a1a1aa;font-size:12.5px;margin:4px 0 12px}}
.kvs{{display:grid;grid-template-columns:repeat(2,1fr);gap:2px;margin-bottom:14px}}
.kv{{background:#09090b;padding:8px 10px}}.kv b{{display:block;font-size:20px;font-weight:800}}
.kv span{{color:#a1a1aa;font-size:12px}}
.label{{color:#a1a1aa;font-size:12px;margin-bottom:6px}}
.spark{{width:100%;height:64px;display:block}}
.ticks{{position:relative;height:16px;color:#71717a;font-size:11px}}.ticks span{{position:absolute;top:2px}}
.empty{{background:#18181b;padding:24px;color:#a1a1aa}}code{{background:#27272a;padding:1px 5px;color:#fafafa}}
</style></head><body>{body}</body></html>"""


class App:
    def __init__(self, data: Path):
        self.data = data
        self._cache: dict[str, tuple[float, str]] = {}
        self._lock = threading.Lock()

    def camera(self, name: str) -> Camera | None:
        d = self.data / "cameras" / name
        return load(d) if (d / "camera.json").exists() and name and "/" not in name and ".." not in name else None

    def camera_page(self, cam: Camera) -> str | None:
        stats_path = cam.file("stats.json")
        if not stats_path.exists():
            return None
        mtime = stats_path.stat().st_mtime
        with self._lock:
            hit = self._cache.get(cam.name)
            if hit and hit[0] == mtime:
                return hit[1]
        from flow.report import page

        html_page = page(json.loads(stats_path.read_text(encoding="utf-8")), cam.dir).replace(
            '<div class="brand">Flow</div>',
            '<a class="brand" href="/" style="color:inherit;text-decoration:none">Flow</a>'
            '<a href="/" style="color:#a1a1aa;text-decoration:none;margin-left:12px">Все камеры</a>', 1)
        with self._lock:
            self._cache[cam.name] = (mtime, html_page)
        return html_page


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # тихо: только ошибки
            pass

        def send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            parts = [unquote(p) for p in self.path.split("?")[0].strip("/").split("/") if p]
            try:
                if not parts:
                    return self.send(200, cards_page(app.data).encode(), "text/html; charset=utf-8")
                if parts[0] == "camera" and len(parts) >= 2 and (cam := app.camera(parts[1])):
                    if len(parts) == 2:
                        page = app.camera_page(cam)
                        if page is None:
                            return self.send(404, "Для камеры ещё нет статистики: flow stats".encode(), "text/plain; charset=utf-8")
                        return self.send(200, page.encode(), "text/html; charset=utf-8")
                    if parts[2:] == ["background.jpg"] and cam.file("background.jpg").exists():
                        return self.send(200, cam.file("background.jpg").read_bytes(), "image/jpeg")
                if parts[:2] == ["api", "cameras"]:
                    if len(parts) == 2:
                        items = [card_data(c) for c in list_cameras(app.data)]
                        return self.send(200, json.dumps([c for c in items if c], ensure_ascii=False).encode(),
                                         "application/json; charset=utf-8")
                    if len(parts) == 4 and parts[3] == "stats.json" and (cam := app.camera(parts[2])) \
                            and cam.file("stats.json").exists():
                        return self.send(200, cam.file("stats.json").read_bytes(), "application/json; charset=utf-8")
                self.send(404, "Не найдено".encode(), "text/plain; charset=utf-8")
            except (BrokenPipeError, ConnectionResetError):
                pass

    return Handler


def serve(data: Path, port: int = 8000, open_browser: bool = True) -> None:
    app = App(data)
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(app))
    url = f"http://localhost:{port}"
    cams = [c for c in list_cameras(data) if c.file("stats.json").exists()]
    print(f"Flow: {url}  (камер со статистикой: {len(cams)}, папка данных: {data.resolve()})", flush=True)
    print("Остановить: Ctrl+C", flush=True)
    if open_browser:
        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
