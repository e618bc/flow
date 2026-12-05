"""Страница проверки прогона человеком: карта появлений и исчезновений, выборка треков с вырезками.

По каждому треку человек отмечает: «один человек, всё верно», «склеены разные люди», «не человек»,
«непонятно». Ответы хранятся в браузере, кнопка копирует их текстом. Из ответов считаем точность
треков и сшивания.
"""

from __future__ import annotations

import base64
import json
import random
from pathlib import Path

import cv2
import numpy as np

from flow.sources import read_frames

CROPS_PER_TRACK = 6
CROP_H = 140


def _jpeg(img: np.ndarray, quality: int = 75) -> str:
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf.tobytes()).decode()


def _crop(frame: np.ndarray, x: float, y: float, h: float) -> np.ndarray:
    """Вырезка вокруг человека по ступням (x, y) и высоте h — всё в долях кадра."""
    H, W = frame.shape[:2]
    ph = max(h * H, 12)
    cx, cy = x * W, y * H - ph / 2
    half_h, half_w = ph * 0.75, ph * 0.45
    x1, x2 = int(max(cx - half_w, 0)), int(min(cx + half_w, W))
    y1, y2 = int(max(cy - half_h, 0)), int(min(cy + half_h, H))
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return np.zeros((CROP_H, CROP_H // 2, 3), np.uint8)
    scale = CROP_H / crop.shape[0]
    return cv2.resize(crop, (max(int(crop.shape[1] * scale), 1), CROP_H))


def _pick_points(path: list[list[float]], n: int) -> list[list[float]]:
    idx = np.linspace(0, len(path) - 1, min(n, len(path))).round().astype(int)
    return [path[i] for i in sorted(set(idx))]


def build(run_dir: Path, sample: int = 60, seed: int = 0) -> Path:
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    tracks = [json.loads(line) for line in (run_dir / "tracks.jsonl").read_text(encoding="utf-8").splitlines()]
    rng = random.Random(seed)
    stitched = [t for t in tracks if t["stitches"]]
    plain = [t for t in tracks if not t["stitches"]]
    chosen = rng.sample(stitched, min(len(stitched), sample // 2))
    chosen += rng.sample(plain, min(len(plain), sample - len(chosen)))
    chosen.sort(key=lambda t: t["t_start"])

    # какие моменты видео нужны: точки выбранных треков + кадр для карты
    wanted: dict[float, list[tuple[int, list[float]]]] = {}
    for k, t in enumerate(chosen):
        for p in _pick_points(t["path"], CROPS_PER_TRACK):
            wanted.setdefault(round(p[0], 2), []).append((k, p))
    crops: dict[int, list[tuple[float, np.ndarray]]] = {k: [] for k in range(len(chosen))}
    background = None
    end_t = max(wanted) if wanted else 0
    for frame in read_frames(summary["uri"], summary["fps"], summary.get("start_s", 0.0), end_t - summary.get("start_s", 0.0) + 1):
        if background is None:
            background = frame.image.copy()
        for k, p in wanted.get(round(frame.t, 2), []):
            crops[k].append((p[0], _crop(frame.image, p[1], p[2], p[3] if len(p) > 3 else 0.1)))

    # карта: все появления зелёным, исчезновения красным; у края кадра — кружок, внутри — точка с обводкой
    canvas = background if background is not None else np.zeros((1080, 1920, 3), np.uint8)
    H, W = canvas.shape[:2]
    overlay = canvas.copy()
    for t in tracks:
        for key, color in (("appear", (60, 200, 60)), ("disappear", (40, 40, 230))):
            pt = t[key]
            c = (int(pt["x"] * W), int(pt["y"] * H))
            cv2.circle(overlay, c, 7, color, -1)
            cv2.circle(overlay, c, 8, (0, 0, 0), 1)
    canvas = cv2.addWeighted(overlay, 0.8, canvas, 0.2, 0)
    map_img = _jpeg(cv2.resize(canvas, (1280, int(1280 * H / W))), 80)

    cards = []
    for k, t in enumerate(chosen):
        strip = "".join(f'<img src="data:image/jpeg;base64,{_jpeg(c)}" title="{ts:.1f} с">' for ts, c in crops[k])
        gaps = ", ".join(f"{g} с" for g in t["stitch_gaps_s"])
        stitched_note = f" · <b>сшит {t['stitches']} раз</b> (разрывы: {gaps})" if t["stitches"] else ""
        ru = {"bicycle": "велосипед", "motorcycle": "мотоцикл", "dog": "собака", "umbrella": "зонт",
              "suitcase": "чемодан", "backpack": "рюкзак", "handbag": "сумка"}
        mode = t.get("mode", "walking")
        others = [ru.get(x, x) for x in t.get("tags", []) if x != mode]
        attrs_note = (f" · <b>едет: {ru.get(mode, mode)}</b>" if mode != "walking" else " · пешком") + (
            f" · с собой: {', '.join(others)}" if others else "")
        where = lambda p: "у края кадра" if p["at_edge"] else "внутри кадра"  # noqa: E731
        tid = t["track_id"]
        options = "".join(
            f'<label><input type="radio" name="t{tid}" value="{v}"> {label}</label>'
            for v, label in (("ok", "один человек, всё верно"), ("merged", "склеены разные люди"),
                             ("not_person", "не человек"), ("wrong_attrs", "человек верно, признаки неверно"),
                             ("unclear", "непонятно"))
        )
        cards.append(
            f'<div class="card" data-id="{tid}"><div class="meta">трек {tid} · {t["t_start"]:.1f}–{t["t_end"]:.1f} с · '
            f'{t["duration_s"]} с · появился {where(t["appear"])}, исчез {where(t["disappear"])}{stitched_note}{attrs_note}</div>'
            f'<div class="strip">{strip}</div><div class="opts">{options}</div></div>'
        )

    html = f"""<!doctype html><meta charset="utf-8"><title>Проверка прогона {run_dir.name}</title>
<style>
body{{font-family:sans-serif;margin:20px;max-width:1400px}} .card{{border:1px solid #ddd;padding:8px;margin:8px 0;border-radius:6px}}
.card.done{{background:#f3faf3}} .strip img{{height:{CROP_H}px;margin-right:4px;border:1px solid #ccc}} .meta{{font-size:14px;margin-bottom:4px}}
.opts label{{margin-right:14px}} #bar{{position:sticky;top:0;background:#fff;padding:8px 0;border-bottom:1px solid #ddd}}
</style>
<h1>Проверка прогона {run_dir.name}</h1>
<p>Видео: {Path(summary['uri']).name}, {summary['video_seconds']} с, детектор {summary['detector']}, {summary['fps']} кадров/с.
Треков: {len(tracks)}, из них сшитых: {len(stitched)}. Ниже — {len(chosen)} треков: половина сшитых, остальные случайные.</p>
<h2>Где люди появляются и исчезают</h2>
<p>Зелёные — появились, красные — исчезли. Скопления точек посреди кадра — двери, машины или места, где трекер теряет людей.</p>
<img src="data:image/jpeg;base64,{map_img}" style="width:100%;max-width:1280px">
<h2>Треки</h2>
<p>Вырезки идут от появления к исчезновению. Отметь каждый трек. Ответы сохраняются в браузере.</p>
<div id="bar"><span id="count"></span> <button onclick="copyResults()">скопировать результаты</button></div>
{''.join(cards)}
<script>
const KEY = "review-{run_dir.name}";
const saved = JSON.parse(localStorage.getItem(KEY) || "{{}}");
function refresh() {{
  const n = Object.keys(saved).length, total = document.querySelectorAll('.card').length;
  document.getElementById('count').textContent = `отмечено ${{n}} из ${{total}}`;
  document.querySelectorAll('.card').forEach(c => c.classList.toggle('done', saved[c.dataset.id] !== undefined));
}}
document.querySelectorAll('.card').forEach(card => {{
  const id = card.dataset.id;
  card.querySelectorAll('input').forEach(inp => {{
    if (saved[id] === inp.value) inp.checked = true;
    inp.addEventListener('change', () => {{ saved[id] = inp.value; localStorage.setItem(KEY, JSON.stringify(saved)); refresh(); }});
  }});
}});
function copyResults() {{
  navigator.clipboard.writeText(JSON.stringify({{run: "{run_dir.name}", answers: saved}}));
  alert('Скопировано — вставь в чат');
}}
refresh();
</script>"""
    out = run_dir / "review.html"
    out.write_text(html, encoding="utf-8")
    return out


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Страница проверки треков прогона человеком: uv run python -m flow.validation.review ПРОГОН")
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--sample", type=int, default=60, help="сколько треков показать")
    a = ap.parse_args()
    print(build(a.run_dir, sample=a.sample))
