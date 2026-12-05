"""Приложение статистики для сотрудника службы: `flow app` → http://localhost:8000.

- `/` — список камер: фото и название, поиск и сортировка (пешеходов в час, час пик, велосипеды, коляски);
- `/camera/<камера>` — страница камеры (flow.report, assets/camera.html): время, маршруты, слои на фото, люди;
- `/api/cameras`, `/api/cameras/<камера>/stats.json` — то же числами, для выгрузки и интеграции.

Данные — только из папки данных (data/cameras/*/stats.json, см. flow.camera). Приложение ничего не считает:
агрегаты готовит `flow analyze` / `flow stats`. Сервер — стандартная библиотека Python, без зависимостей.
"""

from __future__ import annotations

import base64
import hmac
import json
import socket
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


def card_data(cam: Camera) -> dict | None:
    """Главное о месте — из stats.json камеры: для сортировки списка и для /api/cameras."""
    s = cam.read("stats.json")
    if s is None:
        return None
    hours: dict[int, list[float]] = {}
    for b in s["bins"]:
        v = b["per_hour"].get("walking")
        if v is not None and b["observed_s"] >= 60:
            hours.setdefault(datetime.fromisoformat(b["start"]).hour, []).append(v)
    profile = {h: sum(v) / len(v) for h, v in hours.items()}
    p, t = s["period"], s["totals"]
    t0 = datetime.fromisoformat(p["start"])
    total = sum(t.get(m, 0) for m in s["modes"])
    obs_h = max(p["observed_s"], 1) / 3600
    peak = max(profile, key=profile.get) if profile else None
    return {
        "name": cam.name,
        "title": cam.title,
        "date": f"{t0.day} {MONTHS[t0.month - 1]} {t0.year}" if s.get("has_wall_time") else "",
        "observed_h": round(obs_h, 2),
        "per_hour": round(t["walking"] / obs_h),
        "peak_hour": peak,
        "bicycle_share": round(t.get("bicycle", 0) / total, 4) if total else 0,
        "strollers_per_1000": round(t["tags"].get("stroller", 0) / max(t["walking"], 1) * 1000, 2),
        "wheelchairs_per_1000": round(t["tags"].get("wheelchair", 0) / max(t["walking"], 1) * 1000, 2),
        "has_bg": cam.file("background.jpg").exists(),
    }


def cards_page(data: Path) -> str:
    """Список камер: фото и название; поиск и сортировка — в браузере."""
    items = [d for d in (card_data(c) for c in list_cameras(data)) if d is not None]
    return shell("Система анализа общественного трафика — камеры", CARDS_BODY.replace("__CARDS__", json.dumps(items, ensure_ascii=False)))


CARDS_BODY = """<div class="wrap"><header><h1>Система анализа общественного трафика</h1></header>
<div class="bar"><input id="q" placeholder="Поиск по названию" autocomplete="off">
<select id="sort"><option value="title">По названию</option><option value="per_hour">Больше пешеходов в час</option>
<option value="peak_hour">По часу пик</option><option value="bicycle_share">Больше велосипедов</option>
<option value="strollers_per_1000">Больше детских колясок</option><option value="wheelchairs_per_1000">Больше кресел-колясок</option></select></div>
<main class="grid" id="grid"></main></div>
<script>
const C = __CARDS__;
const fmt = n => Math.round(n).toLocaleString("ru-RU"), dec = x => String(Math.round(x * 10) / 10).replace(".", ",");
const VAL = { per_hour: c => fmt(c.per_hour) + " пешеходов в час", peak_hour: c => c.peak_hour == null ? "" : `пик в ${String(c.peak_hour).padStart(2, "0")}:00`,
  bicycle_share: c => dec(c.bicycle_share * 100) + "% на велосипедах", strollers_per_1000: c => dec(c.strollers_per_1000) + " детских колясок на 1000",
  wheelchairs_per_1000: c => dec(c.wheelchairs_per_1000) + " кресел-колясок на 1000" };
const esc = s => s.replace(/[&<>"]/g, ch => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[ch]);
const q = document.getElementById("q"), sort = document.getElementById("sort"), grid = document.getElementById("grid");
function render() {
  const k = sort.value, words = q.value.toLowerCase().split(/\\s+/).filter(Boolean);
  const list = C.filter(c => words.every(w => c.title.toLowerCase().includes(w)))
    .sort((a, b) => k === "title" ? a.title.localeCompare(b.title, "ru") : k === "peak_hour" ? (a.peak_hour ?? 99) - (b.peak_hour ?? 99) : b[k] - a[k]);
  grid.innerHTML = list.map(c => `<a class="card" href="/camera/${encodeURIComponent(c.name)}">${c.has_bg ? `<img src="/camera/${encodeURIComponent(c.name)}/background.jpg" alt="">` : '<div class="noimg"></div>'}
    <div class="body"><h2>${esc(c.title)}</h2>${VAL[k] ? `<div class="val">${VAL[k](c)}</div>` : ""}</div></a>`).join("")
    || (C.length ? '<div class="empty">Ничего не найдено</div>' : '<div class="empty">Камер пока нет. Посчитайте видео: <code>uv run flow analyze ВИДЕО</code></div>');
  localStorage.setItem("flow_sort", k);
}
sort.value = localStorage.getItem("flow_sort") || "title"; q.oninput = sort.onchange = render; render();
</script>"""


def shell(title: str, body: str) -> str:
    fonts = {k: base64.b64encode((ASSETS / f"inter-{k}.woff2").read_bytes()).decode() for k in ("latin", "cyrillic")}
    return f"""<!doctype html><html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title><style>
@font-face{{font-family:Inter;font-weight:100 900;src:url(data:font/woff2;base64,{fonts["latin"]}) format("woff2");unicode-range:U+0000-00FF,U+2000-206F}}
@font-face{{font-family:Inter;font-weight:100 900;src:url(data:font/woff2;base64,{fonts["cyrillic"]}) format("woff2");unicode-range:U+0400-045F}}
:root{{--page:#f4f4f5;--card:#fff;--p1:#f4f4f5;--p2:#e4e4e7;--p3:#d4d4d8;--fg:#09090b;--mut:#52525b;--r:3px}}
*{{box-sizing:border-box;margin:0;padding:0;border:0;border-radius:0}}
body{{background:var(--page);color:var(--fg);font-family:Inter,system-ui,sans-serif;font-size:13.5px}}
.wrap{{max-width:1600px;margin:0 auto;padding:14px 20px 24px}}
header{{display:flex;align-items:center;gap:14px}}h1{{font-size:18px;font-weight:700}}.sub{{color:var(--mut)}}
input,select{{font:inherit;color:inherit;background:var(--card);padding:6px 10px;box-shadow:0 0 0 1px var(--p2);border-radius:var(--r);outline:none}}
input:focus,select:focus{{box-shadow:0 0 0 1px var(--p3)}}
.bar{{display:flex;gap:8px;margin:12px 0 10px}}input{{flex:1;max-width:420px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:10px}}
.card{{background:var(--card);box-shadow:0 0 0 1px var(--p2);border-radius:var(--r);overflow:hidden;color:inherit;text-decoration:none;display:block}}
.card:hover{{box-shadow:0 0 0 1px var(--p3)}}
.card img,.noimg{{width:100%;aspect-ratio:16/9;object-fit:cover;display:block;background:var(--p2)}}
.body{{padding:8px 10px 10px}}h2{{font-size:14px;font-weight:600}}.val{{color:var(--mut);font-size:12px;margin-top:2px}}
.empty{{background:var(--card);padding:20px;color:var(--mut)}}code{{background:var(--p1);padding:1px 5px}}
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
        key = cam.name
        mtime = max(stats_path.stat().st_mtime, (ASSETS / "camera.html").stat().st_mtime)  # правка шаблона — без перезапуска
        with self._lock:
            hit = self._cache.get(key)
            if hit and hit[0] == mtime:
                return hit[1]
        from flow.report import page

        html_page = page(json.loads(stats_path.read_text(encoding="utf-8")), cam.dir)
        with self._lock:
            self._cache[key] = (mtime, html_page)
        return html_page


def password_ok(header: str | None, password: str | None) -> bool:
    """HTTP Basic: имя любое, пароль — заданный. Без пароля доступ открыт (только для 127.0.0.1)."""
    if not password:
        return True
    if not header or not header.startswith("Basic "):
        return False
    try:
        given = base64.b64decode(header[6:]).decode("utf-8").split(":", 1)[1]
    except (ValueError, IndexError, UnicodeDecodeError):
        return False
    return hmac.compare_digest(given.encode(), password.encode())


def lan_addresses() -> list[str]:
    """Адреса этого компьютера в локальной сети — чтобы подсказать ссылку для других устройств."""
    found = set()
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 9))  # пакет не уходит: так ОС лишь выбирает сетевой интерфейс
            found.add(s.getsockname()[0])
    except OSError:
        pass
    try:
        found.update(a[4][0] for a in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET))
    except OSError:
        pass
    return sorted(a for a in found if not a.startswith("127."))


def make_handler(app: App, password: str | None = None):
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
            if not password_ok(self.headers.get("Authorization"), password):
                self.send_response(401)
                self.send_header("WWW-Authenticate", 'Basic realm="traffic", charset="UTF-8"')
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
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


def serve(data: Path, port: int = 8000, open_browser: bool = True, host: str = "127.0.0.1",
          password: str | None = None) -> None:
    """host 0.0.0.0 — открыть в локальную сеть; тогда пароль обязателен (HTTP Basic, имя любое)."""
    local = host in ("127.0.0.1", "localhost", "::1")
    if not local and not password:
        raise SystemExit("В сеть — только с паролем: flow app --host 0.0.0.0 --password ПАРОЛЬ "
                         "(или переменная окружения FLOW_APP_PASSWORD)")
    app = App(data)
    server = ThreadingHTTPServer((host, port), make_handler(app, password))
    url = f"http://localhost:{port}"
    cams = [c for c in list_cameras(data) if c.file("stats.json").exists()]
    print(f"Система анализа общественного трафика: {url}  (камер со статистикой: {len(cams)}, папка данных: {data.resolve()})", flush=True)
    if not local:
        for a in lan_addresses():
            print(f"В локальной сети: http://{a}:{port}  (имя — любое, пароль — заданный)", flush=True)
    print("Остановить: Ctrl+C", flush=True)
    if open_browser:
        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
