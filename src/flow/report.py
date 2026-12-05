"""Страница камеры для сотрудника службы: агрегаты по прогонам камеры, фон без людей, шрифт Manrope.

Внутри — только агрегаты (числа по времени и месту, обезличенные пути). Фильтры по времени и виду движения
пересчитываются в браузере. `compute` считает агрегаты (stats.json), `page` собирает страницу,
`build` — страница одним файлом.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import cv2
import numpy as np

from flow.aggregate import SCENE_CLASSES, aggregate, load_runs
from flow.sources import read_frames

ASSETS = Path(__file__).parent / "assets"
SCENE_COLORS = {  # RGBA для слоя «карта сцены»
    "road": (168, 85, 247, 90), "walkable": (250, 204, 21, 70), "building": (244, 63, 94, 45),
    "vegetation": (34, 197, 94, 60), "door": (56, 189, 248, 120), "vehicle": (0, 0, 0, 0), "other": (0, 0, 0, 0),
}


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


def background(run_dirs: list[Path], samples: int = 11, width: int = 1600) -> np.ndarray | None:
    """Медианный кадр без людей: несколько кадров прогона с наибольшим числом треков."""
    runs = load_runs(run_dirs)
    if not runs:
        return None
    run = max(runs, key=lambda r: len(r.tracks))
    summary = json.loads((run.dir / "summary.json").read_text(encoding="utf-8"))
    start, dur = summary.get("start_s", 0.0), summary["video_seconds"]
    frames = []
    for k in range(samples):
        at = start + dur * (k + 0.5) / samples
        try:
            f = next(read_frames(summary["uri"], 1.0, at, 1.5), None)
        except Exception:  # видео недоступно (отчёт собирают на другой машине) — без фона
            return None
        if f is not None:
            frames.append(f.image)
    if not frames:
        return None
    med = np.median(np.stack(frames), axis=0).astype(np.uint8)
    h, w = med.shape[:2]
    return cv2.resize(med, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)


def scene_overlay(scene_path: Path) -> str | None:
    scene = cv2.imread(str(scene_path), cv2.IMREAD_UNCHANGED)
    if scene is None:
        return None
    rgba = np.zeros((*scene.shape, 4), np.uint8)
    for i, name in enumerate(SCENE_CLASSES):
        rgba[scene == i] = SCENE_COLORS.get(name, (0, 0, 0, 0))
    _, buf = cv2.imencode(".png", cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
    return _b64(buf.tobytes())


def compute(run_dirs: list[Path], camera_dir: Path | None = None) -> dict:
    """Агрегаты по прогонам камеры + настройки камеры, калибровка, погода, как посчитано."""
    camera = {}
    if camera_dir is not None and (camera_dir / "camera.json").exists():
        camera = json.loads((camera_dir / "camera.json").read_text(encoding="utf-8"))
    scene = camera_dir / "scene.png" if camera_dir is not None else None
    calib = camera_dir / "calibration.json" if camera_dir is not None else None
    calibration = json.loads(calib.read_text(encoding="utf-8")) if calib is not None and calib.exists() else None
    agg = aggregate(run_dirs, camera.get("name", ""), scene, camera.get("zones"), calibration)
    agg["calibration"] = calibration
    agg["camera"].update({k: v for k, v in camera.items() if k != "videos"})
    weather = camera_dir / "weather.json" if camera_dir is not None else None
    agg["weather"] = json.loads(weather.read_text(encoding="utf-8")) if weather is not None and weather.exists() else None
    summaries = [json.loads((d / "summary.json").read_text(encoding="utf-8")) for d in run_dirs if (d / "summary.json").exists()]
    agg["method"] = {"detector": summaries[0].get("detector"), "device": summaries[0].get("device"),
                     "fps": summaries[0].get("fps"), "stitched": sum(s.get("stitched", 0) for s in summaries),
                     "raw_tracks": sum(s.get("raw_tracks", 0) for s in summaries)}
    agg["runs"] = [d.name for d in run_dirs]
    agg["has_wall_time"] = any(s.get("start_wall") for s in summaries)
    return agg


def ensure_background(run_dirs: list[Path], camera_dir: Path) -> Path | None:
    """Кадр без людей для камеры: если его нет — медиана кадров самого людного прогона."""
    own = camera_dir / "background.jpg"
    if not own.exists():
        bg = background(run_dirs)
        if bg is None:
            return None
        cv2.imwrite(str(own), bg, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return own


def page(stats: dict, camera_dir: Path | None = None) -> str:
    """Страница камеры: шаблон + агрегаты + фон + карта сцены. Работает без сервера и без интернета."""
    bg_path = camera_dir / "background.jpg" if camera_dir is not None else None
    bg_b64 = _b64(bg_path.read_bytes()) if bg_path is not None and bg_path.exists() else ""
    scene = camera_dir / "scene.png" if camera_dir is not None else None
    overlay = scene_overlay(scene) if scene is not None and scene.exists() else None
    fonts = {k: _b64((ASSETS / f"manrope-{k}.woff2").read_bytes()) for k in ("latin", "cyrillic")}
    return (TEMPLATE.replace("__DATA__", json.dumps(stats, ensure_ascii=False))
            .replace("__BG__", bg_b64).replace("__SCENE__", overlay or "")
            .replace("__FONT_LATIN__", fonts["latin"]).replace("__FONT_CYRILLIC__", fonts["cyrillic"]))


def build(run_dirs: list[Path], out: Path, camera_dir: Path | None = None) -> Path:
    """Страница камеры одним файлом — чтобы отправить без приложения."""
    if camera_dir is not None:
        ensure_background(run_dirs, camera_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page(compute(run_dirs, camera_dir), camera_dir), encoding="utf-8")
    return out


TEMPLATE = r"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Flow</title>
<style>
@font-face{font-family:Manrope;font-weight:200 800;font-display:block;src:url(data:font/woff2;base64,__FONT_LATIN__) format("woff2");unicode-range:U+0000-00FF,U+0131,U+0152-0153,U+02BB-02BC,U+02C6,U+02DA,U+02DC,U+2000-206F,U+2074,U+20AC,U+2122,U+2191,U+2193,U+2212,U+2215,U+FEFF,U+FFFD}
@font-face{font-family:Manrope;font-weight:200 800;font-display:block;src:url(data:font/woff2;base64,__FONT_CYRILLIC__) format("woff2");unicode-range:U+0301,U+0400-045F,U+0490-0491,U+04B0-04B1,U+2116}
:root{--z950:#09090b;--z900:#18181b;--z850:#1f1f23;--z800:#27272a;--z700:#3f3f46;--z600:#52525b;--z500:#71717a;--z400:#a1a1aa;--z300:#d4d4d8;--z200:#e4e4e7;--z50:#fafafa;
--walk:#fafafa;--bike:#38bdf8;--moto:#fbbf24;--in:#4ade80;--out:#f87171;--flow:#fbbf24}
*{box-sizing:border-box;margin:0;padding:0;border:0;border-radius:0}
html,body{background:var(--z950);color:var(--z50);font-family:Manrope,system-ui,sans-serif;font-size:13px;line-height:1.4;-webkit-font-smoothing:antialiased}
.wrap{max-width:1880px;margin:0 auto;padding:16px 20px 28px}
header{display:flex;align-items:baseline;gap:20px;padding:4px 0 14px}
.brand{font-weight:800;font-size:20px;letter-spacing:-.02em}
.cam{font-size:15px;font-weight:600}.sub{color:var(--z400)}
header .right{margin-left:auto;color:var(--z500);font-size:12px}
.kpis{display:grid;grid-template-columns:repeat(7,1fr);gap:2px;margin-bottom:2px}
.kpi{background:var(--z900);padding:12px 14px}
.kpi .v{font-size:26px;font-weight:700;letter-spacing:-.02em;font-variant-numeric:tabular-nums}
.kpi .l{color:var(--z400);font-size:12px;margin-top:2px}
.kpi .n{color:var(--z500);font-size:11px}
.main{display:grid;grid-template-columns:minmax(0,1fr) 460px;gap:2px}
.panel{background:var(--z900);padding:12px 14px}
.panel h3{font-size:12px;font-weight:600;color:var(--z300);margin-bottom:8px;text-transform:uppercase;letter-spacing:.06em}
.panel .hint{color:var(--z500);font-size:11px;margin-top:6px}
.side,.left{display:grid;gap:2px;align-content:start}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:2px}
.bar{display:flex;gap:2px;flex-wrap:wrap;margin-bottom:8px}
.bar .sep{width:12px}
button{font:inherit;font-size:12px;font-weight:600;background:var(--z800);color:var(--z300);padding:6px 10px;cursor:pointer}
button:hover{background:var(--z700)}
button.on{background:var(--z50);color:var(--z950)}
#mapbox{position:relative;background:var(--z950)}
canvas{display:block;width:100%}
.legend{display:flex;gap:16px;color:var(--z400);font-size:11px;margin-top:8px;flex-wrap:wrap}
.sw{display:inline-block;width:10px;height:10px;margin-right:6px;vertical-align:-1px}
svg text{fill:var(--z500);font-size:10px;font-family:Manrope,system-ui}
.rows div{display:grid;grid-template-columns:150px 1fr 64px;align-items:center;gap:8px;padding:3px 0}
.rows .k{color:var(--z300);font-weight:600}.rows .num{text-align:right;font-variant-numeric:tabular-nums;color:var(--z200)}
.track{height:8px;background:var(--z800)}.fill{height:8px;background:var(--z50)}
.split{display:flex;height:22px;margin:4px 0 6px}.split div{display:flex;align-items:center;padding:0 8px;font-weight:700;font-size:12px;white-space:nowrap;overflow:hidden}
.services{display:grid;grid-template-columns:repeat(6,1fr);gap:2px;margin-top:2px}
.svc{background:var(--z900);padding:12px 14px}
.svc b{display:block;font-size:13px;margin-bottom:4px}.svc p{color:var(--z400);font-size:12px}
footer{color:var(--z500);font-size:11px;margin-top:12px;display:flex;gap:24px;flex-wrap:wrap}
</style></head><body><div class="wrap">
<header><div class="brand">Flow</div><div class="cam" id="camName"></div><div class="sub" id="period"></div>
<div class="right">Анонимно: без лиц, номеров и сопоставления между камерами. Наружу уходят только агрегаты.</div></header>
<section class="kpis" id="kpis"></section>
<div class="main">
 <div class="left">
  <div class="panel">
   <div class="bar" id="layers"></div>
   <div class="bar" id="modes"></div>
   <div id="mapbox"><canvas id="map"></canvas></div>
   <div class="legend" id="legend"></div>
  </div>
  <div class="pair">
   <div class="panel"><h3>С кем, что при себе и на чём</h3><div class="rows" id="tags"></div></div>
   <div class="panel"><h3>Качество данных</h3><div class="rows" id="quality"></div></div>
  </div>
 </div>
 <div class="side">
  <div class="panel"><h3>Интенсивность, человек в час</h3><svg id="timeline" width="100%" height="150"></svg>
   <div class="bar" style="margin:6px 0 0"><button id="allTime" class="on">Весь период</button><span class="hint" id="selInfo" style="margin:6px 0 0 8px"></span></div></div>
  <div class="panel"><h3>Направления</h3><div class="split" id="dirSplit"></div><svg id="dirChart" width="100%" height="90"></svg>
   <div class="hint">Выше оси — к камере, ниже — от камеры. Утром и вечером направления меняются местами — так видно, куда идут на работу и обратно.</div></div>
  <div class="panel"><h3>Откуда и куда, между зонами</h3><div class="rows" id="od"></div><div class="hint" id="odHint"></div></div>
  <div class="panel" id="doorsPanel"><h3>Входы в здания</h3><div class="rows" id="doors"></div><div class="hint">Зашли — трек кончился у входа, вышли — начался у входа, прошли мимо — были рядом, но не зашли. Доля зашедших — оценка привлекательности места для торговли и аренды.</div></div>
 </div>
</div>
<section class="services" id="services"></section>
<footer id="method"></footer>
</div>
<script>
const D = __DATA__;
const BG = "__BG__", SCENE = "__SCENE__";
const MODE_NAMES = {walking:"Пешеходы", bicycle:"Велосипеды", motorcycle:"Мотоциклы"};
const MODE_COLORS = ["#fafafa","#38bdf8","#fbbf24"];
const TAG_NAMES = {dog:"с собакой", umbrella:"с зонтом", suitcase:"с чемоданом", backpack:"с рюкзаком", handbag:"с сумкой",
  stroller:"с детской коляской", wheelchair:"на кресле-коляске", scooter:"на самокате"};
const SECOND_STAGE = new Set(["stroller", "wheelchair", "scooter"]);  // есть, только если прогоны прошли flow classify
const LAYERS = [["heat","Тепловая карта"],["paths","Пути"],["flows","Потоки между зонами"],["in","Входы"],["out","Выходы"],["breaks","Обрывы треков"],["stops","Остановки"],["crossings","Переходы дороги"],["scene","Карта сцены"]];
const ZID = i => D.zones[i] ? D.zones[i].id : "?";
const st = {layers:new Set(["heat","flows"]), modes:new Set([0]), bins:new Set()};
const fmt = n => n == null ? "–" : (n >= 100 ? Math.round(n).toLocaleString("ru-RU") : (+n.toFixed(1)).toLocaleString("ru-RU"));
const pct = (a, b) => b ? Math.round(100 * a / b) + "%" : "–";
const binOn = i => st.bins.size === 0 || st.bins.has(i);
const sel = () => D.tracks.filter(t => binOn(t[0]) && st.modes.has(t[1]));
const obsH = () => D.bins.reduce((s, b, i) => s + (binOn(i) ? b.observed_s : 0), 0) / 3600;
const median = a => { if (!a.length) return null; const s = [...a].sort((x, y) => x - y); return s[Math.floor(s.length / 2)]; };

function header() {
  const c = D.camera, p = D.period;
  document.getElementById("camName").textContent = c.title || c.name;
  const s = new Date(p.start), e = new Date(p.end);
  const d = s.toLocaleDateString("ru-RU", {day:"numeric", month:"long", year:"numeric"});
  const tm = x => x.toLocaleTimeString("ru-RU", {hour:"2-digit", minute:"2-digit"});
  const h = p.observed_s / 3600;
  let w = "";
  if (D.weather) {
    const hrs = D.weather.hourly.filter(x => x.time >= p.start.slice(0, 13) && x.time <= p.end.slice(0, 16));
    if (hrs.length) {
      const t = hrs.map(x => x.temp), pr = hrs.reduce((a, x) => a + x.precip, 0), day = D.weather.daily.find(x => x.date === p.start.slice(0, 10));
      const deg = v => (v > 0 ? "+" : "") + Math.round(v) + " °C";
      w = ` · ${pr > 0.1 ? "осадки " + pr.toFixed(1) + " мм" : "без осадков"}, ${Math.min(...t) === Math.max(...t) ? deg(t[0]) : deg(Math.min(...t)) + "…" + deg(Math.max(...t))}` +
          (day ? `, восход ${day.sunrise.slice(11)}, закат ${day.sunset.slice(11)}` : "");
    }
  }
  document.getElementById("period").textContent = `${d}, ${tm(s)}–${tm(e)} · наблюдали ${h >= 1 ? fmt(h) + " ч" : Math.round(p.observed_s / 60) + " мин"}${w}`;
}
// интервал полный, если наблюдали не меньше половины обычного: при выборке «10 минут в час» обычное — 10 минут
const TYPICAL_OBS = Math.max(...D.bins.map(b => b.observed_s), 1), isFull = b => b.observed_s >= 0.5 * TYPICAL_OBS;
const WX = b => D.weather ? D.weather.hourly.find(x => x.time === b.start.slice(0, 13) + ":00") : null;

function kpis() {
  const all = D.tracks.filter(t => binOn(t[0]));
  const walk = all.filter(t => t[1] === 0), h = obsH();
  const full = b => isFull(b);  // неполные интервалы дают шумную интенсивность
  const peak = D.bins.reduce((m, b) => full(b) && (b.per_hour.walking ?? -1) > (m ? m.v : -1) ? {v:b.per_hour.walking, l:b.label} : m, null);
  const stops = D.stops.filter(s => binOn(s[3])).length;
  const road = walk.filter(t => t[7] != null && t[7] >= 0.3).length;
  const items = [
    [fmt(walk.length / Math.max(h, 1e-9)), "пешеходов в час", `${fmt(walk.length)} за ${fmt(h * 60)} мин наблюдения`],
    [peak ? fmt(peak.v) : "–", "пик, человек в час", peak ? "в " + peak.l : ""],
    [fmt(median(walk.map(t => t[6]))) + " с", "в кадре, медиана", "сколько человек виден камере"],
    [pct(all.filter(t => t[1] === 1).length, all.length), "велосипеды", `${all.filter(t => t[1] === 1).length} из ${all.length}`],
    [pct(all.filter(t => t[1] === 2).length, all.length), "мотоциклы, курьеры", `${all.filter(t => t[1] === 2).length} из ${all.length}`],
    [fmt(stops), "остановок от 5 с", `${pct(stops, walk.length)} от числа пешеходов`],
    [D.scene ? pct(road, walk.length) : "–", "по проезжей части", D.scene ? `из них переходили дорогу: ${walk.filter(t => t[14] === 1).length} (слой «Переходы дороги»)` : "нет карты сцены"],
  ];
  const sp = walk.map(t => t[12]).filter(v => v != null);
  if (D.calibration) items.splice(3, 0, [sp.length ? median(sp).toFixed(2).replace(".", ",") + " м/с" : "–", "скорость ходьбы, медиана",
    sp.length ? `медленнее 1 м/с: ${pct(sp.filter(v => v < 1).length, sp.length)} · оценка по росту людей` : ""]);
  document.getElementById("kpis").style.gridTemplateColumns = `repeat(${items.length},1fr)`;
  document.getElementById("kpis").innerHTML = items.map(([v, l, n]) => `<div class="kpi"><div class="v">${v}</div><div class="l">${l}</div><div class="n">${n}</div></div>`).join("");
}

function buttons() {
  const L = document.getElementById("layers");
  L.innerHTML = LAYERS.filter(([k]) => (k !== "scene" || SCENE) && (k !== "crossings" || D.scene)).map(([k, n]) => `<button data-k="${k}" class="${st.layers.has(k) ? "on" : ""}">${n}</button>`).join("");
  L.querySelectorAll("button").forEach(b => b.onclick = () => { st.layers.has(b.dataset.k) ? st.layers.delete(b.dataset.k) : st.layers.add(b.dataset.k); render(); });
  const M = document.getElementById("modes");
  M.innerHTML = D.modes.map((m, i) => `<button data-i="${i}" class="${st.modes.has(i) ? "on" : ""}">${MODE_NAMES[m]}</button>`).join("");
  M.querySelectorAll("button").forEach(b => b.onclick = () => { const i = +b.dataset.i; st.modes.has(i) && st.modes.size > 1 ? st.modes.delete(i) : st.modes.add(i); render(); });
}

const bgImg = new Image(), sceneImg = new Image();
if (BG) bgImg.src = "data:image/jpeg;base64," + BG;
if (SCENE) sceneImg.src = "data:image/png;base64," + SCENE;
bgImg.onload = () => drawMap(); sceneImg.onload = () => drawMap();

function heatColor(v) {  // 0..1 -> тёмно-фиолетовый, янтарный, почти белый
  const stops = [[0, [24, 24, 27, 0]], [0.12, [24, 24, 27, 0]], [0.3, [124, 58, 237, 110]], [0.6, [245, 158, 11, 175]], [0.85, [254, 240, 138, 215]], [1, [255, 255, 255, 235]]];
  for (let i = 1; i < stops.length; i++) if (v <= stops[i][0]) {
    const [a, ca] = stops[i - 1], [b, cb] = stops[i], k = (v - a) / (b - a);
    return ca.map((x, j) => Math.round(x + k * (cb[j] - x)));
  }
  return stops[stops.length - 1][1];
}

function drawMap() {
  const cv = document.getElementById("map"), box = document.getElementById("mapbox");
  const [fw, fh] = D.camera.frame_size, W = box.clientWidth, H = Math.round(W * fh / fw), dpr = window.devicePixelRatio || 1;
  cv.width = W * dpr; cv.height = H * dpr; cv.style.height = H + "px";
  const g = cv.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.fillStyle = "#09090b"; g.fillRect(0, 0, W, H);
  if (BG && bgImg.complete) { g.drawImage(bgImg, 0, 0, W, H); g.fillStyle = "rgba(9,9,11,0.42)"; g.fillRect(0, 0, W, H); }
  if (st.layers.has("scene") && SCENE && sceneImg.complete) g.drawImage(sceneImg, 0, 0, W, H);
  if (st.layers.has("heat")) {
    const [gx, gy] = D.grid, acc = new Float32Array(gx * gy);
    D.heat.forEach((cells, i) => { if (binOn(i)) cells.forEach(([m, c, s]) => { if (st.modes.has(m)) acc[c] += s; }); });
    const sorted = [...acc].filter(v => v > 0).sort((a, b) => a - b), top = sorted[Math.floor(sorted.length * 0.98)] || 1;
    const off = document.createElement("canvas"); off.width = gx; off.height = gy;
    const og = off.getContext("2d"), im = og.createImageData(gx, gy);
    acc.forEach((v, i) => { const c = heatColor(Math.min(1, Math.log1p(9 * v / top) / Math.log(10))); im.data.set(c, i * 4); });
    og.putImageData(im, 0, 0);
    g.imageSmoothingEnabled = true; g.imageSmoothingQuality = "high";
    g.filter = `blur(${Math.round(W / 220)}px)`; g.drawImage(off, 0, 0, W, H); g.filter = "none";
  }
  if (st.layers.has("paths")) {
    g.lineWidth = 1.1; g.lineJoin = "round";
    D.paths.forEach((ps, i) => { if (!binOn(i)) return; ps.forEach(([m, c]) => {
      if (!st.modes.has(m) || c.length < 4) return;
      g.strokeStyle = m === 0 ? "rgba(250,250,250,0.22)" : (m === 1 ? "rgba(56,189,248,0.6)" : "rgba(251,191,36,0.6)");
      g.beginPath(); g.moveTo(c[0] * W, c[1] * H); for (let k = 2; k < c.length; k += 2) g.lineTo(c[k] * W, c[k + 1] * H); g.stroke(); }); });
  }
  const tr = sel();
  if (st.layers.has("in")) { g.fillStyle = "rgba(74,222,128,0.8)"; tr.forEach(t => { if (t[9] >= 0) g.fillRect(t[2] * W - 2, t[3] * H - 2, 4, 4); }); }
  if (st.layers.has("out")) { g.fillStyle = "rgba(248,113,113,0.8)"; tr.forEach(t => { if (t[10] >= 0) g.fillRect(t[4] * W - 2, t[5] * H - 2, 4, 4); }); }
  if (st.layers.has("breaks")) { g.fillStyle = "rgba(161,161,170,0.85)";
    tr.forEach(t => { if (t[9] < 0) g.fillRect(t[2] * W - 2, t[3] * H - 2, 4, 4); if (t[10] < 0) g.fillRect(t[4] * W - 2, t[5] * H - 2, 4, 4); }); }
  if (st.layers.has("stops") && st.modes.has(0)) {
    D.stops.forEach(([x, y, d, b]) => { if (!binOn(b)) return;
      g.fillStyle = "rgba(56,189,248,0.35)"; g.strokeStyle = "rgba(56,189,248,0.9)"; g.lineWidth = 1;
      g.beginPath(); g.arc(x * W, y * H, 2 + Math.sqrt(d) * 1.6, 0, 2 * Math.PI); g.fill(); g.stroke(); });
  }
  if (st.layers.has("crossings") && st.modes.has(0)) {
    g.fillStyle = "rgba(244,63,94,0.85)";
    D.road_crossings.forEach(([x, y, b]) => { if (!binOn(b)) return; g.beginPath(); g.arc(x * W, y * H, 4, 0, 2 * Math.PI); g.fill(); });
  }
  if (st.layers.has("flows") && D.zones.length) {
    D.zones.forEach(z => { if (!z.polygon) return;
      g.fillStyle = "rgba(250,250,250,0.07)"; g.strokeStyle = "rgba(250,250,250,0.55)"; g.lineWidth = 1; g.setLineDash([4, 3]);
      g.beginPath(); z.polygon.forEach(([x, y], k) => k ? g.lineTo(x * W, y * H) : g.moveTo(x * W, y * H)); g.closePath(); g.fill(); g.stroke(); g.setLineDash([]); });
    const od = odPairs(tr).filter(p => p.a !== p.b).slice(0, 8), mx = od.length ? od[0].n : 1;
    od.forEach(p => {
      const A = D.zones[p.a], B = D.zones[p.b], ax = A.x * W, ay = A.y * H, bx = B.x * W, by = B.y * H;
      const mxp = (ax + bx) / 2, myp = (ay + by) / 2, dx = bx - ax, dy = by - ay, len = Math.hypot(dx, dy) || 1;
      const cx = mxp - dy / len * len * 0.18, cy = myp + dx / len * len * 0.18;
      g.strokeStyle = "rgba(251,191,36,0.85)"; g.lineWidth = 1.5 + 9 * p.n / mx;
      g.beginPath(); g.moveTo(ax, ay); g.quadraticCurveTo(cx, cy, bx, by); g.stroke();
      const tx = bx - cx, ty = by - cy, tl = Math.hypot(tx, ty) || 1, ux = tx / tl, uy = ty / tl, s = 8 + 6 * p.n / mx;
      g.fillStyle = "rgba(251,191,36,0.95)"; g.beginPath(); g.moveTo(bx, by);
      g.lineTo(bx - ux * s * 1.6 - uy * s, by - uy * s * 1.6 + ux * s); g.lineTo(bx - ux * s * 1.6 + uy * s, by - uy * s * 1.6 - ux * s); g.fill();
    });
    D.zones.forEach((q, i) => { if (!q.appear && !q.disappear) return; const x = q.x * W, y = q.y * H; g.fillStyle = "#fafafa"; g.fillRect(x - 10, y - 10, 20, 20);
      g.fillStyle = "#09090b"; g.font = "700 12px Manrope, system-ui"; g.textAlign = "center"; g.textBaseline = "middle"; g.fillText(ZID(i), x, y + 1); });
  }
  legend();
}

function legend() {
  const items = [];
  const sw = c => `<span class="sw" style="background:${c}"></span>`;
  if (st.layers.has("heat")) items.push(`${sw("linear-gradient(90deg,#7c3aed,#f59e0b,#fef08a)")}где люди проводят больше времени`);
  if (st.layers.has("paths")) items.push(`${sw("#fafafa")}пути пешеходов ${sw("#38bdf8")}велосипедов ${sw("#fbbf24")}мотоциклов`);
  if (st.layers.has("in")) items.push(`${sw("#4ade80")}где человек вошёл в кадр (в зоне входа)`);
  if (st.layers.has("out")) items.push(`${sw("#f87171")}где вышел`);
  if (st.layers.has("breaks")) items.push(`${sw("#a1a1aa")}трек оборвался посреди кадра: заслонило дерево, столб или другой человек`);
  if (st.layers.has("stops")) items.push(`${sw("#38bdf8")}остановки от 5 с, размер — длительность`);
  if (st.layers.has("crossings")) items.push(`${sw("#f43f5e")}где пешеходы переходят проезжую часть (середина перехода)`);
  if (st.layers.has("flows")) items.push(`${sw("#fbbf24")}главные потоки между зонами входа и выхода, толщина — число людей`);
  if (st.layers.has("scene")) items.push(`${sw("#a855f7")}проезжая часть ${sw("#facc15")}тротуар ${sw("#f43f5e")}здания ${sw("#22c55e")}зелень`);
  document.getElementById("legend").innerHTML = items.map(x => `<span>${x}</span>`).join("");
}

function odPairs(tr) {
  const m = new Map();
  tr.forEach(t => { if (t[9] < 0 || t[10] < 0) return; const k = t[9] * 100 + t[10]; m.set(k, (m.get(k) || 0) + 1); });
  return [...m.entries()].map(([k, n]) => ({a:Math.floor(k / 100), b:k % 100, n})).sort((x, y) => y.n - x.n);
}

function timeline() {
  const svg = document.getElementById("timeline"), W = svg.clientWidth, H = 150, pad = 18, n = D.bins.length;
  const bw = (W - 4) / n, vals = D.bins.map(b => isFull(b) ? (b.counts.walking + b.counts.bicycle + b.counts.motorcycle) * 3600 / b.observed_s : 0);
  const mx = Math.max(...vals, 1);
  let out = "";
  D.bins.forEach((b, i) => {  // ночь (по Open-Meteo) — тёмная подложка
    const wx = WX(b);
    if (wx && !wx.is_day) out += `<rect x="${2 + i * bw}" y="0" width="${bw}" height="${H - pad}" fill="#000" opacity="0.35"/>`;
    if (wx && wx.precip > 0) out += `<rect x="${2 + i * bw}" y="0" width="${bw}" height="3" fill="#38bdf8"/>`;
  });
  D.bins.forEach((b, i) => {
    const part = !isFull(b), x = 2 + i * bw, on = binOn(i), a = (on ? 1 : 0.28) * (part ? 0.35 : 1), k = b.observed_s ? 3600 / b.observed_s : 0;
    let y = H - pad;
    if (part) { out += `<rect x="${x + 1}" y="${H - pad - 2}" width="${Math.max(bw - 2, 1)}" height="2" fill="#3f3f46"/>`; }
    else [["walking", "#fafafa"], ["bicycle", "#38bdf8"], ["motorcycle", "#fbbf24"]].forEach(([m, c]) => {
      const h = (b.counts[m] * k) / mx * (H - pad - 8); y -= h;
      out += `<rect x="${x + 1}" y="${y}" width="${Math.max(bw - 2, 1)}" height="${h}" fill="${c}" opacity="${a}"/>`;
    });
    if (!b.observed_s) out += `<rect x="${x + 1}" y="${H - pad - 2}" width="${Math.max(bw - 2, 1)}" height="2" fill="#3f3f46"/>`;
    out += `<rect x="${x}" y="0" width="${bw}" height="${H}" fill="transparent" data-i="${i}" style="cursor:pointer"><title>${b.label}: ${fmt(b.per_hour.walking)} пешеходов в час, наблюдали ${Math.round(b.observed_s / 60)} мин</title></rect>`;
  });
  const every = Math.ceil(n / 8);
  D.bins.forEach((b, i) => { if (i % every !== 0) return;
    const wx = D.period.bin_s >= 3600 ? WX(b) : null, t = wx ? ` ${wx.temp > 0 ? "+" : ""}${Math.round(wx.temp)}°` : "";
    out += `<text x="${2 + i * bw + 1}" y="${H - 4}">${b.label}<tspan style="fill:#71717a">${t}</tspan></text>`; });
  out += `<text x="${W - 2}" y="10" text-anchor="end">${fmt(mx)}</text>`;
  svg.innerHTML = out;
  svg.querySelectorAll("rect[data-i]").forEach(r => r.onclick = ev => {
    const i = +r.dataset.i;
    if (ev.shiftKey && st.bins.size) { const lo = Math.min(...st.bins, i), hi = Math.max(...st.bins, i); for (let j = lo; j <= hi; j++) st.bins.add(j); }
    else if (st.bins.has(i) && st.bins.size === 1) st.bins.clear(); else { st.bins.clear(); st.bins.add(i); }
    render();
  });
  document.getElementById("allTime").className = st.bins.size ? "" : "on";
  document.getElementById("selInfo").textContent = st.bins.size ? "выбрано: " + [...st.bins].sort((a, b) => a - b).map(i => D.bins[i].label).join(", ") : "клик по столбцу — выбрать интервал, с Shift — диапазон";
}

function directions() {
  const tr = sel().filter(t => t[1] === 0), down = tr.filter(t => t[5] > t[3]).length, up = tr.length - down;
  const s = document.getElementById("dirSplit");
  s.innerHTML = tr.length ? `<div style="width:${100 * down / tr.length}%;background:#fafafa;color:#09090b">к камере ${pct(down, tr.length)}</div><div style="width:${100 * up / tr.length}%;background:#52525b">от камеры ${pct(up, tr.length)}</div>` : "";
  const svg = document.getElementById("dirChart"), W = svg.clientWidth, H = 90, mid = H / 2, n = D.bins.length, bw = (W - 4) / n;
  const per = D.bins.map((b, i) => { if (!isFull(b)) return [0, 0]; const t = D.tracks.filter(x => x[0] === i && x[1] === 0); const d = t.filter(x => x[5] > x[3]).length; const k = 3600 / b.observed_s; return [d * k, (t.length - d) * k]; });
  const mx = Math.max(1, ...per.flat());
  let out = `<rect x="0" y="${mid}" width="${W}" height="1" fill="#3f3f46"/>`;
  per.forEach(([d, u], i) => { const x = 2 + i * bw, a = binOn(i) ? 1 : 0.28;
    out += `<rect x="${x + 1}" y="${mid - d / mx * (mid - 4)}" width="${Math.max(bw - 2, 1)}" height="${d / mx * (mid - 4)}" fill="#fafafa" opacity="${a}"/>`;
    out += `<rect x="${x + 1}" y="${mid + 1}" width="${Math.max(bw - 2, 1)}" height="${u / mx * (mid - 4)}" fill="#71717a" opacity="${a}"/>`; });
  svg.innerHTML = out;
}

function od() {
  const tr = sel(), pairs = odPairs(tr), moving = pairs.filter(p => p.a !== p.b), same = pairs.filter(p => p.a === p.b).reduce((s, p) => s + p.n, 0);
  const full = pairs.reduce((s, p) => s + p.n, 0), mx = moving.length ? moving[0].n : 1;
  document.getElementById("od").innerHTML = moving.slice(0, 7).map(p => `<div><span class="k">из ${ZID(p.a)} в ${ZID(p.b)}</span><div class="track"><div class="fill" style="width:${100 * p.n / mx}%;background:#fbbf24"></div></div><span class="num">${p.n} · ${pct(p.n, full)}</span></div>`).join("");
  const names = D.zones.filter(z => z.appear || z.disappear).map(z => `${z.id} — ${z.name}`).join(", ");
  document.getElementById("odHint").textContent = `${names}. ${D.zones_drawn ? "Зоны размечены для камеры один раз" : "Зоны предложены автоматически по местам, где люди входят в кадр и уходят вдаль"}. Маршрут целиком (вход и выход в зонах) — у ${full} из ${tr.length} (${pct(full, tr.length)}); остальные треки оборвались посреди кадра. Вошли и вышли в одной зоне: ${same}.`;
}

function doors() {
  const tr = sel().filter(t => t[1] === 0), ids = D.zones.map((z, i) => i).filter(i => D.zones[i].kind === "door");
  const P = document.getElementById("doorsPanel");
  if (!ids.length) { P.style.display = "none"; return; }
  document.getElementById("doors").innerHTML = ids.map(i => {
    const z = D.zones[i], inn = tr.filter(t => t[10] === i).length, out = tr.filter(t => t[9] === i).length;
    const past = tr.filter(t => (t[11] & (1 << i)) && t[9] !== i && t[10] !== i).length, share = inn / Math.max(inn + past, 1);
    return `<div style="grid-template-columns:1fr repeat(4,58px)"><span class="k">${z.id} — ${z.name}</span><span class="num">${inn}</span><span class="num">${out}</span><span class="num">${past}</span><span class="num" style="color:#fbbf24">${Math.round(100 * share)}%</span></div>`;
  }).join("");
  document.getElementById("doors").insertAdjacentHTML("afterbegin", `<div style="grid-template-columns:1fr repeat(4,58px);color:#71717a;font-size:11px"><span></span><span class="num" style="color:#71717a">зашли</span><span class="num" style="color:#71717a">вышли</span><span class="num" style="color:#71717a">мимо</span><span class="num" style="color:#71717a">зашёл</span></div>`);
}

function tags() {
  const all = D.tracks.filter(t => binOn(t[0])), walk = all.filter(t => t[1] === 0);
  const rows = D.tags_order.map((tag, k) => [TAG_NAMES[tag], walk.filter(t => t[8] & (1 << k)).length, walk.length, tag])
    .filter(r => !SECOND_STAGE.has(r[3]) || D.classified_runs > 0);
  rows.push(["на велосипеде", all.filter(t => t[1] === 1).length, all.length], ["на мотоцикле", all.filter(t => t[1] === 2).length, all.length]);
  if (walk.some(t => t[13] != null))  // группы — по трекам в метрах (эксперимент 011), идут рядом не меньше 4 с
    rows.unshift(["идут одни", walk.filter(t => t[13] === 1).length, walk.length], ["вдвоём", walk.filter(t => t[13] === 2).length, walk.length],
                 ["втроём и больше", walk.filter(t => t[13] >= 3).length, walk.length]);
  const mx = Math.max(1, ...rows.map(r => r[1]));
  document.getElementById("tags").innerHTML = rows.map(([n, v, of]) => `<div><span class="k" style="font-weight:500">${n}</span><div class="track"><div class="fill" style="width:${100 * v / mx}%"></div></div><span class="num">${v}</span></div>`).join("") ;
}

function quality() {
  const t = D.totals, counted = t.walking + t.bicycle + t.motorcycle, m = D.method;
  const rows = [["учтено треков", fmt(counted)], ["маршрут целиком: вход и выход в зонах", pct(t.complete, counted)],
    ["треков начались посреди кадра (обрыв)", fmt(t.appear)], ["треков кончились посреди кадра (обрыв)", fmt(t.disappear)],
    [`обрывков вдали (рост < ${Math.round(D.far_h * 100)}% кадра), не учтены`, fmt(t.far_fragments)],
    ["сшито разрывов треков", fmt(m.stitched)], ["детектор", m.detector || "–"], ["кадров в секунду", fmt(m.fps)]];
  document.getElementById("quality").innerHTML = rows.map(([k, v]) => `<div style="grid-template-columns:1fr auto"><span style="color:#a1a1aa">${k}</span><span class="num">${v}</span></div>`).join("");
}

function services() {
  const S = [
    ["Благоустройство", "Тепловая карта и остановки: где поставить скамейки, где расширить тротуар, где люди срезают путь."],
    ["Транспорт", "Поток по часам и направления: где нужна остановка, когда пик, куда идут утром и откуда вечером."],
    ["ГИБДД", "Где пешеходы переходят проезжую часть (слой «Переходы дороги») и сколько их по часам: где нужен переход, светофор или ограждение."],
    ["ЖКХ и уборка", "Часы пик и места скоплений: когда и где убирать, где чаще нужны урны."],
    ["Торговля и аренда", "Сколько проходит мимо входа и сколько заходит, где задерживаются, компаниями или поодиночке: оценка мест для торговли."],
    ["Доступная среда", "Детские коляски, кресла-коляски, чемоданы на колёсах и медленные пешеходы (меньше 1 м/с): где нужны съезды, пандусы и длиннее зелёный сигнал."],
  ];
  document.getElementById("services").innerHTML = S.map(([t, p]) => `<div class="svc"><b>${t}</b><p>${p}</p></div>`).join("");
  const m = D.method;
  document.getElementById("method").innerHTML = `<span>Детектор ${m.detector || ""} на ${m.device === "cuda" ? "видеокарте" : "процессоре"}, ${fmt(m.fps)} кадров/с, трекинг со сшиванием разрывов по времени, месту и движению</span><span>Интенсивность — на час наблюдения: выборки и сплошная запись сравнимы</span><span>Flow · КАНТКОД 2026</span>`;
}

function render() { buttons(); kpis(); timeline(); directions(); od(); doors(); tags(); quality(); drawMap(); }
document.getElementById("allTime").onclick = () => { st.bins.clear(); render(); };
window.addEventListener("resize", () => { timeline(); directions(); drawMap(); });
header(); services(); render();
</script></body></html>
"""
