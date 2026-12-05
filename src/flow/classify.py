"""Второй этап по трекам: что у человека с собой — детская коляска, кресло-коляска, самокат.

Открытый словарь (YOLOE, ultralytics; AGPL) на целом кадре медленный и мелкое пропускает, поэтому
смотрим только увеличенные вырезки вокруг людей: по 2 вырезки на учтённый пешеходный трек, там,
где человек крупнее всего. Объекты редкие (единицы в сутки), поэтому точность проверяет человек
на странице `classify.html` по всем срабатываниям; порог по классу — по его ответам (эксперимент 009).

    uv run flow classify runs/kabukicho2_sample/20261204_1600

Результат в папке прогона: `classify.jsonl` (номер трека → наибольшая уверенность по классам),
`crops/` — вырезки только для проверки человеком (на страницу для города не попадают).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2

from flow.sources import read_frames

# цели + «отвлекающие» классы: у каждого объекта остаётся один лучший класс (NMS без учёта класса),
# поэтому велосипед, мопед или сумка-тележка не засчитываются как самокат или кресло-коляска
PROMPTS = ["person", "stroller", "wheelchair", "kick scooter", "shopping cart", "suitcase", "bicycle", "motorcycle", "dog"]
TARGETS = ("stroller", "wheelchair", "kick scooter")  # что ищем; остальные классы — чтобы не путать с ними
TARGET_NAMES = {"stroller": "детская коляска", "wheelchair": "кресло-коляска", "kick scooter": "самокат"}
WEIGHTS = Path("weights/yoloe-26s-seg.pt")
BAKED = Path("weights/yoloe-26s-flow2.pt")  # словарь запечён: CLIP при работе не нужен
CROPS_PER_TRACK = 2
MIN_H = 0.07  # вырезки только для людей не мельче этой доли кадра — мельче объект не разглядеть
CROP_SIDE = 640
LOW_CONF = 0.03  # всё, что выше, сохраняем для проверки человеком; порог для статистики — по проверке


def load_model():
    from ultralytics import YOLOE

    if BAKED.exists():
        return YOLOE(str(BAKED))
    model = YOLOE(str(WEIGHTS))
    model.set_classes(PROMPTS)
    try:
        model.save(str(BAKED))
    except Exception:  # noqa: BLE001 — не получилось сохранить: работаем без запекания
        pass
    return model


def pick_points(path: list[list[float]], n: int = CROPS_PER_TRACK, min_dt: float = 1.0) -> list[list[float]]:
    """Точки трека с самым крупным человеком, разнесённые по времени, не у края кадра."""
    inner = [p for p in path if p[3] >= MIN_H and 0.03 < p[1] < 0.97 and p[2] < 0.99 and p[2] - p[3] > 0.01]
    chosen: list[list[float]] = []
    for p in sorted(inner, key=lambda p: -p[3]):
        if all(abs(p[0] - q[0]) >= min_dt for q in chosen):
            chosen.append(p)
        if len(chosen) == n:
            break
    return chosen


def crop_box(p: list[float], W: int, H: int) -> tuple[int, int, int, int]:
    """Квадрат вокруг человека с запасом вбок и вниз: коляску толкают перед собой, самокат — под ногами."""
    _, x, y, h = p
    side = 1.5 * h * H
    cx, cy = x * W, y * H - 0.45 * h * H
    x1, y1 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    x2, y2 = int(min(W, cx + side / 2)), int(min(H, cy + side / 2))
    return x1, y1, x2, y2


def score_boxes(boxes: list[list]) -> dict[str, float]:
    """Уверенность по целевым классам на одной вырезке. Объект засчитывается, если стоит на земле у ног
    человека в центре вырезки: низ рамки ниже 60% вырезки, рамка заходит в среднюю полосу 30–70% по ширине.
    Человек в вырезке занимает строки 13–80% (см. crop_box)."""
    out: dict[str, float] = {}
    for name, conf, x1, _, x2, y2 in boxes:
        if name in TARGETS and y2 >= 0.6 and x2 >= 0.3 and x1 <= 0.7 and conf > out.get(name, 0.0):
            out[name] = conf
    return out


def classify_run(run_dir: Path, model=None, far_h: float = 0.06) -> dict:
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    W, H = summary["frame_size"]
    tracks = [json.loads(line) for line in (run_dir / "tracks.jsonl").read_text(encoding="utf-8").splitlines() if line]
    tracks = [t for t in tracks if t.get("mode", "walking") == "walking" and max(p[3] for p in t["path"]) >= far_h]
    wanted: dict[float, list[tuple[int, int, list[float]]]] = {}
    for tr in tracks:
        for k, p in enumerate(pick_points(tr["path"])):
            wanted.setdefault(round(p[0], 2), []).append((tr["track_id"], k, p))
    model = model or load_model()
    crops_dir = run_dir / "crops"
    crops_dir.mkdir(exist_ok=True)
    scores: dict[int, dict[str, float]] = {}
    raw: dict[int, list[dict]] = {}  # все рамки по вырезкам: фильтры можно менять без нейросети
    best_crop: dict[int, dict[str, str]] = {}
    t0, n = time.time(), 0
    start, dur = summary.get("start_s", 0.0), summary["video_seconds"]
    for frame in read_frames(summary["uri"], summary["fps"], start, dur):
        items = wanted.pop(round(frame.t, 2), None)
        if not items:
            if not wanted:
                break
            continue
        for tid, k, p in items:
            x1, y1, x2, y2 = crop_box(p, W, H)
            crop = frame.image[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            big = cv2.resize(crop, (CROP_SIDE, CROP_SIDE), interpolation=cv2.INTER_CUBIC)
            r = list(model.predict(big, imgsz=CROP_SIDE, conf=LOW_CONF, agnostic_nms=True, verbose=False))[0]
            n += 1
            boxes = [[r.names[int(c)], round(float(cf), 3), *[round(v / CROP_SIDE, 3) for v in b]]
                     for b, cf, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist())
                     if r.names[int(c)] != "person"]
            fname = f"{tid}_{k}.jpg"
            raw.setdefault(tid, []).append({"k": k, "t": p[0], "crop": fname, "boxes": boxes})
            if any(b[0] in TARGETS for b in boxes):  # вырезка нужна только для проверки человеком
                cv2.imwrite(str(crops_dir / fname), cv2.resize(crop, (256, 256)), [cv2.IMWRITE_JPEG_QUALITY, 80])
    for tid, crops in raw.items():
        s: dict[str, float] = {}
        for c in crops:
            for name, conf in score_boxes(c["boxes"]).items():
                if conf > s.get(name, 0.0):
                    s[name] = conf
                    best_crop.setdefault(tid, {})[name] = c["crop"]
        scores[tid] = s
    with open(run_dir / "classify.jsonl", "w", encoding="utf-8") as f:
        for tid, s in scores.items():
            f.write(json.dumps({"track_id": tid, "scores": s, "crops": best_crop.get(tid, {}), "raw": raw.get(tid, [])},
                               ensure_ascii=False) + "\n")
    found = {c: sum(1 for s in scores.values() if s.get(c, 0) >= 0.1) for c in TARGETS}
    return {"run": str(run_dir), "tracks": len(tracks), "crops": n, "seconds": round(time.time() - t0, 1),
            "found_at_0.1": found}


def review_page(run_dirs: list[Path], out: Path) -> Path:
    """Страница проверки: по классам все срабатывания, по убыванию уверенности, кнопки «да / нет»."""
    import base64

    items = []
    for d in run_dirs:
        f = d / "classify.jsonl"
        if not f.exists():
            continue
        for line in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            for cls, conf in r["scores"].items():
                name = r["crops"].get(cls, "")
                crop = d / "crops" / name
                if not crop.is_file():
                    continue
                box = next((b[2:] for c in r.get("raw", []) if c["crop"] == name for b in c["boxes"]
                            if b[0] == cls and b[1] == conf), None)
                items.append({"key": f"{d.name}:{r['track_id']}:{cls}", "cls": cls, "conf": conf, "box": box,
                              "img": base64.b64encode(crop.read_bytes()).decode()})
    items.sort(key=lambda i: (TARGETS.index(i["cls"]), -i["conf"]))
    html = REVIEW.replace("__ITEMS__", json.dumps(items)).replace("__NAMES__", json.dumps(TARGET_NAMES, ensure_ascii=False))
    out.write_text(html, encoding="utf-8")
    return out


REVIEW = r"""<!doctype html><html lang="ru"><head><meta charset="utf-8"><title>Проверка: коляски, кресла, самокаты</title>
<style>
*{box-sizing:border-box;margin:0;padding:0;border:0;border-radius:0}
body{background:#09090b;color:#fafafa;font-family:Manrope,system-ui,sans-serif;font-size:13px;padding:16px 20px}
h1{font-size:18px;font-weight:800;margin-bottom:4px}h2{font-size:13px;font-weight:700;color:#d4d4d8;margin:16px 0 6px;text-transform:uppercase;letter-spacing:.06em}
.muted{color:#a1a1aa;margin-bottom:10px}.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(180px,1fr));gap:2px}
.card{background:#18181b;padding:6px}.card img{width:100%;display:block}.pic{position:relative}
.pic div{position:absolute;outline:2px solid #fbbf24}.row{display:flex;gap:2px;margin-top:4px}
.card .c{color:#a1a1aa;font-size:11px;margin-top:4px}
button{flex:1;font:inherit;font-weight:700;background:#27272a;color:#e4e4e7;padding:6px;cursor:pointer}
button.yes.on{background:#4ade80;color:#09090b}button.no.on{background:#f87171;color:#09090b}
.bar{position:sticky;top:0;background:#09090b;padding:8px 0;display:flex;gap:12px;align-items:center;z-index:2}
.bar button{flex:0 0 auto;padding:8px 14px;background:#fafafa;color:#09090b}
</style></head><body>
<h1>Проверка второго этапа: коляски, кресла-коляски, самокаты</h1>
<div class="muted">Жёлтая рамка — что нашла модель. Для каждой вырезки: есть ли у человека в центре этот объект? «Да» — есть, «нет» — нет (или объект у соседа). Сортировка — по уверенности модели, сверху самые уверенные. Отметки сохраняются в браузере; в конце — «скопировать результат» и вставить в чат.</div>
<div class="bar"><button id="copy">Скопировать результат</button><span id="stat" class="muted" style="margin:0"></span></div>
<div id="root"></div>
<script>
const ITEMS = __ITEMS__, NAMES = __NAMES__, KEY = "classify-review";
let ans = JSON.parse(localStorage.getItem(KEY) || "{}");
function render() {
  const root = document.getElementById("root"); root.innerHTML = "";
  Object.keys(NAMES).forEach(cls => {
    const its = ITEMS.filter(i => i.cls === cls); if (!its.length) return;
    root.insertAdjacentHTML("beforeend", `<h2>${NAMES[cls]} — ${its.length}</h2><div class="grid" id="g_${cls.replace(" ", "_")}"></div>`);
    const g = root.lastElementChild;
    its.forEach(i => g.insertAdjacentHTML("beforeend", `<div class="card"><div class="pic"><img src="data:image/jpeg;base64,${i.img}">${i.box ? `<div style="left:${100 * i.box[0]}%;top:${100 * i.box[1]}%;width:${100 * (i.box[2] - i.box[0])}%;height:${100 * (i.box[3] - i.box[1])}%"></div>` : ""}</div><div class="c">уверенность ${i.conf.toFixed(2)}</div><div class="row"><button class="yes ${ans[i.key] === 1 ? "on" : ""}" data-k="${i.key}" data-v="1">да</button><button class="no ${ans[i.key] === 0 ? "on" : ""}" data-k="${i.key}" data-v="0">нет</button></div></div>`));
  });
  root.querySelectorAll("button[data-k]").forEach(b => b.onclick = () => { ans[b.dataset.k] = +b.dataset.v; localStorage.setItem(KEY, JSON.stringify(ans)); render(); });
  const done = Object.keys(ans).length; document.getElementById("stat").textContent = `отмечено ${done} из ${ITEMS.length}`;
}
document.getElementById("copy").onclick = () => { navigator.clipboard.writeText(JSON.stringify({check: "classify", answers: ans, conf: Object.fromEntries(ITEMS.map(i => [i.key, i.conf]))})); alert("Скопировано — вставь в чат"); };
render();
</script></body></html>"""
