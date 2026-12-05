"""Эксперимент 005: ручной подсчёт людей для проверки точности.

Человек смотрит кусок видео с линией поперёк тротуара и отмечает каждого, кто пересёк линию
(в одну или другую сторону). Потом `compare.py` сравнивает отметки с пересечениями наших треков.

    uv run python experiments/005_count_check/make_page.py \
        --video /data/datasets/videos/bucharest_2026-12-04/clips/victoriei_1500_20min.mp4 \
        --start 273 --duration 180 --out runs/count_check
Открыть runs/count_check/index.html.

Кабукитё (главная камера), 08:01–08:04 — вертикальная линия поперёк улицы у кинотеатра TOHO:

    uv run python experiments/005_count_check/make_page.py \
        --video /data/datasets/videos/kabukicho_2026-12-04/kabukicho2_2026-12-04_0600jst.mp4 \
        --start 7260 --duration 180 --out runs/count_check_kab --line 0.30,0.47,0.30,0.98 \
        --across "поперёк улицы у кинотеатра TOHO" --right "к столбу посередине и правому краю кадра" \
        --left "к суши-ресторану, к левому краю кадра"
    uv run python experiments/005_count_check/compare.py answers.json runs/kabukicho2_sample/20261204_0800
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import cv2

from flow.render import VideoWriter
from flow.sources import read_frames

# линия поперёк широкого тротуара Бухареста: от ограды веранды до бордюра, правее дерева (доли кадра)
LINE = (0.700, 0.585, 0.655, 0.860)
ASSETS = Path(__file__).resolve().parents[2] / "src" / "flow" / "assets"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--start", type=float, default=273.0, help="с какой секунды файла")
    ap.add_argument("--duration", type=float, default=180.0)
    ap.add_argument("--out", type=Path, default=Path("runs/count_check"))
    ap.add_argument("--line", default=",".join(map(str, LINE)), help="x1,y1,x2,y2 — доли кадра")
    ap.add_argument("--right", default="в сторону камеры, к нижнему правому углу", help="куда «вправо» на этой камере")
    ap.add_argument("--left", default="от камеры, к дальнему концу улицы", help="куда «влево»")
    ap.add_argument("--across", default="поперёк тротуара", help="где проходит линия")
    args = ap.parse_args()
    line = tuple(float(v) for v in args.line.split(","))
    args.out.mkdir(parents=True, exist_ok=True)

    writer = None
    for f in read_frames(args.video, 15.0, args.start, args.duration):
        img = cv2.resize(f.image, (1280, 720), interpolation=cv2.INTER_AREA)
        x1, y1, x2, y2 = line
        cv2.line(img, (int(x1 * 1280), int(y1 * 720)), (int(x2 * 1280), int(y2 * 720)), (0, 230, 255), 2, cv2.LINE_AA)
        if writer is None:
            writer = VideoWriter(args.out / "clip.mp4", 15.0)
        writer.write(img)
    assert writer is not None, "в куске нет кадров"
    writer.close()

    font = {k: base64.b64encode((ASSETS / f"manrope-{k}.woff2").read_bytes()).decode() for k in ("latin", "cyrillic")}
    meta = {"video": args.video, "start_s": args.start, "duration_s": args.duration, "line": line}
    (args.out / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    html = (PAGE.replace("__META__", json.dumps(meta)).replace("__FL__", font["latin"]).replace("__FC__", font["cyrillic"])
            .replace("__RIGHT__", args.right).replace("__LEFT__", args.left).replace("__ACROSS__", args.across))
    (args.out / "index.html").write_text(html, encoding="utf-8")
    print(args.out / "index.html")


PAGE = r"""<!doctype html><html lang="ru"><head><meta charset="utf-8"><title>Ручной подсчёт</title>
<style>
@font-face{font-family:Manrope;font-weight:200 800;src:url(data:font/woff2;base64,__FL__) format("woff2");unicode-range:U+0000-00FF,U+2000-206F}
@font-face{font-family:Manrope;font-weight:200 800;src:url(data:font/woff2;base64,__FC__) format("woff2");unicode-range:U+0400-045F}
*{box-sizing:border-box;margin:0;padding:0;border:0;border-radius:0}
body{background:#09090b;color:#fafafa;font-family:Manrope,system-ui,sans-serif;font-size:14px}
.wrap{max-width:1320px;margin:0 auto;padding:16px 20px}
h1{font-size:18px;font-weight:800;margin-bottom:6px}.muted{color:#a1a1aa}
.panel{background:#18181b;padding:12px 14px;margin-top:2px}
video{width:100%;display:block;background:#000}
.row{display:flex;gap:2px;margin-top:2px}
button{font:inherit;font-weight:700;background:#27272a;color:#e4e4e7;padding:14px 18px;cursor:pointer}
button:hover{background:#3f3f46}button.big{flex:1;font-size:16px;background:#fafafa;color:#09090b}
.num{font-size:28px;font-weight:800;font-variant-numeric:tabular-nums}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:2px;margin-top:2px}.stats div{background:#18181b;padding:10px 14px}
kbd{background:#27272a;padding:1px 6px;font-family:inherit;font-weight:700}
#log{color:#71717a;font-size:12px;margin-top:6px;max-height:60px;overflow:auto}
</style></head><body><div class="wrap">
<h1>Ручной подсчёт: сколько людей пересекло жёлтую линию</h1>
<div class="panel muted">Жёлтая линия идёт __ACROSS__. Каждый раз, когда человек пешком пересекает её, нажми кнопку его направления:
<b style="color:#fafafa">вправо</b> (__RIGHT__) — клавиша <kbd>→</kbd>,
<b style="color:#fafafa">влево</b> (__LEFT__) — клавиша <kbd>←</kbd>.
Велосипедистов и самокатчиков не считай. Ошибся — <kbd>Backspace</kbd> отменяет последнюю отметку. <kbd>Пробел</kbd> — пауза.
Если людей много — поставь скорость 0,5. Отметки сохраняются в браузере; в конце нажми «скопировать результат» и вставь в чат.</div>
<div class="panel" style="padding:0"><video id="v" src="clip.mp4" controls preload="auto" muted></video></div>
<div class="row"><button class="big" id="bl">Влево</button><button class="big" id="br">Вправо</button></div>
<div class="row"><button id="undo">Отменить последнюю</button><button id="slow">Скорость 0,5</button><button id="norm">Скорость 1</button>
<button id="copy">Скопировать результат</button><button id="reset">Начать заново</button></div>
<div class="stats"><div><div class="num" id="nl">0</div><div class="muted">влево</div></div><div><div class="num" id="nr">0</div><div class="muted">вправо</div></div>
<div><div class="num" id="nt">0</div><div class="muted">всего</div></div><div><div class="num" id="pos">0 с</div><div class="muted">просмотрено</div></div></div>
<div id="log"></div>
</div><script>
const META = __META__, KEY = "count-" + META.start_s + "-" + META.duration_s, v = document.getElementById("v");
let marks = JSON.parse(localStorage.getItem(KEY) || "[]"), watched = +(localStorage.getItem(KEY + "-w") || 0);
function save() { localStorage.setItem(KEY, JSON.stringify(marks)); localStorage.setItem(KEY + "-w", watched); show(); }
function show() {
  const l = marks.filter(m => m.d === "left").length, r = marks.length - l;
  nl.textContent = l; nr.textContent = r; nt.textContent = marks.length; pos.textContent = Math.round(watched) + " с";
  log.textContent = marks.slice(-12).map(m => (m.d === "left" ? "влево " : "вправо ") + m.t.toFixed(1) + " с").join(" · ");
}
function mark(d) { marks.push({t: v.currentTime, d}); save(); }
bl.onclick = () => mark("left"); br.onclick = () => mark("right");
undo.onclick = () => { marks.pop(); save(); };
slow.onclick = () => v.playbackRate = 0.5; norm.onclick = () => v.playbackRate = 1;
reset.onclick = () => { if (confirm("Стереть все отметки?")) { marks = []; watched = 0; v.currentTime = 0; save(); } };
copy.onclick = () => { navigator.clipboard.writeText(JSON.stringify({check: "count_line", meta: META, watched_s: watched, marks})); alert("Скопировано — вставь в чат"); };
v.addEventListener("timeupdate", () => { if (v.currentTime > watched) { watched = v.currentTime; save(); } });
document.addEventListener("keydown", e => {
  if (e.key === "ArrowLeft") { e.preventDefault(); mark("left"); }
  else if (e.key === "ArrowRight") { e.preventDefault(); mark("right"); }
  else if (e.key === "Backspace") { e.preventDefault(); marks.pop(); save(); }
  else if (e.key === " ") { e.preventDefault(); v.paused ? v.play() : v.pause(); }
  else return;
  e.stopPropagation();
}, true);  // перехватываем до видео: иначе стрелки перематывают ролик
show();
</script></body></html>"""

if __name__ == "__main__":
    main()
