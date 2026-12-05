"""Эксперимент 011: страница проверки пар человеком — «вместе / не вместе».

Для каждой камеры: найденные правилом пары и пары «почти» (были близко не меньше 3 с, но правило не прошли).
По каждой паре — три кадра: начало, середина и конец времени, когда они близко; обе рамки подсвечены.
Ответы человека → точность и полнота правила (compare.py).

    uv run python experiments/011_groups/make_page.py --out runs/groups_check
"""

from __future__ import annotations

import argparse
import base64
import json
import random
from pathlib import Path

import cv2
import numpy as np

from flow.calibration import Calibration
from flow.groups import GroupConfig, pair_stats
from flow.sources import read_frames

RUNS = [("runs/m20", "bucharest_victoriei"), ("runs/kabukicho2_sample/20261204_1200", "kabukicho2")]
PER_KIND = 15  # найденных и «почти» на камеру
COLORS = [(36, 191, 251), (250, 165, 96)]  # BGR: жёлтый и голубой


def box_at(tr: dict, t: float) -> list[float] | None:
    p = min(tr["path"], key=lambda q: abs(q[0] - t))
    return p if abs(p[0] - t) <= 0.3 else None


def pick(run: str, cam: str, rng: random.Random) -> tuple[list[dict], dict]:
    c = json.loads(Path(f"configs/cameras/{cam}/calibration.json").read_text(encoding="utf-8"))["calibration"]
    cal = Calibration(c["aspect"], c["F"], c["theta"], c["C"], c["person_m"])
    tracks = [json.loads(x) for x in Path(run, "tracks.jsonl").read_text(encoding="utf-8").splitlines() if x]
    tracks = [t for t in tracks if t.get("mode", "walking") == "walking" and max(p[3] for p in t["path"]) >= 0.06]
    by_id = {t["track_id"]: t for t in tracks}
    cfg = GroupConfig()
    stats = pair_stats(tracks, cal, cfg)
    found = [k for k, (tog, near) in stats.items() if tog >= cfg.min_s and tog / max(near, 1e-9) >= cfg.min_frac]
    almost = [k for k, (tog, near) in stats.items() if k not in set(found) and near >= 3.0]
    out = []
    for kind, keys in (("found", found), ("almost", almost)):
        for a, b in rng.sample(keys, min(PER_KIND, len(keys))):
            ta, tb = by_id[a], by_id[b]
            t0 = max(ta["path"][0][0], tb["path"][0][0])
            t1 = min(ta["path"][-1][0], tb["path"][-1][0])
            # на сетку кадров анализа: время ближайшей точки трека a
            times = [round(min(ta["path"], key=lambda q: abs(q[0] - (t0 + (t1 - t0) * f)))[0], 1) for f in (0.1, 0.5, 0.9)]
            out.append({"run": run, "cam": cam, "kind": kind, "a": a, "b": b, "times": times,
                        "together_s": round(stats[(a, b)][0], 1), "near_s": round(stats[(a, b)][1], 1)})
    return out, by_id


def render(run: str, items: list[dict], by_id: dict) -> None:
    summary = json.loads(Path(run, "summary.json").read_text(encoding="utf-8"))
    W, H = summary["frame_size"]
    need: dict[float, list[tuple[dict, int]]] = {}
    for it in items:
        it["frames"] = [None] * 3
        for k, t in enumerate(it["times"]):
            need.setdefault(round(t, 1), []).append((it, k))
    for frame in read_frames(summary["uri"], summary["fps"], summary.get("start_s", 0.0), summary["video_seconds"]):
        hits = need.pop(round(frame.t, 1), None)
        if not hits:
            if not need:
                break
            continue
        for it, k in hits:
            boxes = [box_at(by_id[it["a"]], frame.t), box_at(by_id[it["b"]], frame.t)]
            pts = [b for b in boxes if b is not None]
            if not pts:
                continue
            hm = max(p[3] for p in pts) * H
            cx = np.mean([p[1] for p in pts]) * W
            cy = np.mean([p[2] for p in pts]) * H - hm / 2
            side = max(2.2 * hm, max(abs(p[1] * W - cx) for p in pts) * 2 + hm)
            x1, y1 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
            x2, y2 = int(min(W, cx + side / 2)), int(min(H, cy + side / 2))
            img = frame.image.copy()
            for col, p in zip(COLORS, boxes):
                if p is None:
                    continue
                h = p[3] * H
                bx, by = p[1] * W, p[2] * H
                cv2.rectangle(img, (int(bx - 0.22 * h), int(by - h)), (int(bx + 0.22 * h), int(by)), col, 3)
            crop = cv2.resize(img[y1:y2, x1:x2], (300, 300))
            it["frames"][k] = base64.b64encode(cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 80])[1]).decode()


PAGE = r"""<!doctype html><html lang="ru"><head><meta charset="utf-8"><title>Проверка: группы</title>
<style>
*{box-sizing:border-box;margin:0;padding:0;border:0;border-radius:0}
body{background:#09090b;color:#fafafa;font-family:Manrope,system-ui,sans-serif;font-size:13px;padding:16px 20px}
h1{font-size:18px;font-weight:800;margin-bottom:4px}.muted{color:#a1a1aa;margin-bottom:10px;max-width:900px}
.pair{background:#18181b;padding:8px;margin-bottom:2px;display:flex;gap:10px;align-items:center}
.pair img{width:200px;height:200px;display:block}.btns{display:flex;flex-direction:column;gap:2px;width:150px}
button{font:inherit;font-weight:700;background:#27272a;color:#e4e4e7;padding:8px;cursor:pointer}
button.on[data-v="1"]{background:#4ade80;color:#09090b}button.on[data-v="0"]{background:#f87171;color:#09090b}button.on[data-v="2"]{background:#a1a1aa;color:#09090b}
.bar{position:sticky;top:0;background:#09090b;padding:8px 0;display:flex;gap:12px;align-items:center;z-index:2}
.bar button{padding:8px 14px;background:#fafafa;color:#09090b}
</style></head><body>
<h1>Группы: эти двое идут вместе?</h1>
<div class="muted">Жёлтая и голубая рамки — два человека, три кадра — начало, середина и конец времени, когда они рядом. «Вместе» — идут компанией (рядом, в одном темпе, общаются или держатся рядом). «Не вместе» — случайно оказались рядом, обгоняют, расходятся. Если рамки не на тех людях — «непонятно». Порядок пар перемешан. В конце — «скопировать результат» и вставить в чат.</div>
<div class="bar"><button id="copy">Скопировать результат</button><span id="stat" class="muted" style="margin:0"></span></div>
<div id="root"></div>
<script>
const ITEMS = __ITEMS__, KEY = "groups-review";
let ans = JSON.parse(localStorage.getItem(KEY) || "{}");
function render() {
  document.getElementById("root").innerHTML = ITEMS.map((it, i) => `<div class="pair">${it.frames.map(f => f ? `<img src="data:image/jpeg;base64,${f}">` : `<div style="width:200px;height:200px;background:#27272a"></div>`).join("")}
    <div class="btns">${[["1", "вместе"], ["0", "не вместе"], ["2", "непонятно"]].map(([v, l]) => `<button data-k="${it.key}" data-v="${v}" class="${ans[it.key] === +v ? "on" : ""}">${l}</button>`).join("")}<span class="muted" style="margin:4px 0 0">пара ${i + 1} из ${ITEMS.length}</span></div></div>`).join("");
  document.querySelectorAll("button[data-k]").forEach(b => b.onclick = () => { ans[b.dataset.k] = +b.dataset.v; localStorage.setItem(KEY, JSON.stringify(ans)); render(); });
  document.getElementById("stat").textContent = `отмечено ${Object.keys(ans).length} из ${ITEMS.length}`;
}
document.getElementById("copy").onclick = () => { navigator.clipboard.writeText(JSON.stringify({check: "groups", answers: ans})); alert("Скопировано — вставь в чат"); };
render();
</script></body></html>"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("runs/groups_check"))
    args = ap.parse_args()
    rng = random.Random(11)
    everything = []
    for run, cam in RUNS:
        items, by_id = pick(run, cam, rng)
        render(run, items, by_id)
        everything += items
    for it in everything:
        it["key"] = f"{it['cam']}:{it['a']}:{it['b']}"
    rng.shuffle(everything)
    args.out.mkdir(parents=True, exist_ok=True)
    meta = [{k: v for k, v in it.items() if k != "frames"} for it in everything]
    (args.out / "pairs.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    shown = [{"key": it["key"], "frames": it["frames"]} for it in everything]  # что правило решило — не показываем
    (args.out / "index.html").write_text(PAGE.replace("__ITEMS__", json.dumps(shown)), encoding="utf-8")
    print(args.out / "index.html", len(everything))


if __name__ == "__main__":
    main()
