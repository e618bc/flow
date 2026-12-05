"""Эксперимент 013: водители и пассажиры за стеклом не должны считаться пешеходами.

Человек на странице сравнения детекторов (007): «каждый из них видит в машине человека и его считает тоже».
Правило `people_in_vehicles` (src/flow/detection.py): рамка человека ≥ 80% внутри рамки машины/автобуса/грузовика
и низ рамки выше низа машины — ступней не видно, сидит. Для каждого прогона — трекинг по сохранённым детекциям
без правила и с ним: сколько детекций отсеяно, сколько пешеходов учтено, ручной подсчёт (005) до и после.
Страница `runs/vehicles_check/index.html` — отсеянные детекции глазами: жёлтая рамка — человек, голубая — машина.

    uv run python experiments/013_people_in_vehicles/run.py
"""

from __future__ import annotations

import base64
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

from flow.aggregate import FAR_H
from flow.attributes import associate
from flow.detection import PERSON, VEHICLES, pedestrians, people_in_vehicles
from flow.pipeline import MIN_TRACK_POINTS, track_record
from flow.replay import load_frames
from flow.tracking import PersonTracker, StitchConfig, TrackerConfig

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "005_count_check"))
from compare import crossings, match  # noqa: E402

RUNS = [("runs/m20", "answers_bucharest_0273.json"),
        ("runs/kabukicho2_sample/20261204_0800", "answers_kabukicho_0800.json"),
        ("runs/kabukicho2_sample/20261204_1200", None),
        ("runs/day_sample/20261204_1800", None)]
PER_RUN = 16


def tracks(frames, w, h, fps, drop):
    st = StitchConfig()
    pt = PersonTracker(w, h, TrackerConfig(fps=fps), st)
    done = []
    for t, d in frames:
        done += pt.update(t, pedestrians(d, drop))
        visible = {tid: tr.last for tid, tr in pt.active.items() if tr.last.t == t}
        for tid, labels in associate(visible, d).items():
            pt.active[tid].objects.update(labels)
    done += pt.flush()
    return [track_record(tr, w, h, st.edge_margin) for tr in done if len(tr.points) >= MIN_TRACK_POINTS]


def counted(recs):
    return [r for r in recs if r.get("mode", "walking") == "walking" and max(p[3] for p in r["path"]) >= FAR_H]


def manual(recs, answers):
    if answers is None:
        return None
    a = json.loads((HERE.parent / "005_count_check" / answers).read_text(encoding="utf-8"))
    m = a["meta"]
    human = sorted((x["t"], x["d"]) for x in a["marks"])
    ours = crossings(recs, tuple(m["line"]), m["start_s"], m["start_s"] + m["duration_s"])
    return f"{match(human, ours)}/{len(ours)} из {len(human)}"


def samples(run_dir, frames, rng):
    """Случайные отсеянные детекции (уверенность ≥ 0,25), не чаще одной в 2 с."""
    picked, last = [], -9.0
    cand = []
    for t, d in frames:
        m = people_in_vehicles(d) & (d.conf >= 0.25)
        for i in np.flatnonzero(m):
            P = d.xyxy[i]
            V = d.xyxy[np.isin(d.cls, VEHICLES)]
            inter = [max(0.0, min(P[2], v[2]) - max(P[0], v[0])) * max(0.0, min(P[3], v[3]) - max(P[1], v[1])) for v in V]
            cand.append((t, P.tolist(), V[int(np.argmax(inter))].tolist(), float(d.conf[i])))
    rng.shuffle(cand)
    for c in sorted(cand[: PER_RUN * 4], key=lambda c: c[0]):
        if c[0] - last >= 2.0:
            picked.append(c)
            last = c[0]
    picked = picked[:PER_RUN]
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    cap = cv2.VideoCapture(summary["uri"])
    out = []
    for t, P, V, conf in picked:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, img = cap.read()
        if not ok:
            continue
        x1, y1, x2, y2 = V
        pad = 0.3 * max(x2 - x1, y2 - y1)
        X1, Y1 = int(max(0, x1 - pad)), int(max(0, y1 - pad))
        X2, Y2 = int(min(img.shape[1], x2 + pad)), int(min(img.shape[0], y2 + pad))
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (250, 165, 96), 2)
        cv2.rectangle(img, (int(P[0]), int(P[1])), (int(P[2]), int(P[3])), (36, 191, 251), 2)
        crop = img[Y1:Y2, X1:X2]
        s = 260 / max(crop.shape[:2])
        crop = cv2.resize(crop, None, fx=s, fy=s)
        out.append({"key": f"{run_dir.name}:{t:.1f}", "conf": round(conf, 2),
                    "img": base64.b64encode(cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 82])[1]).decode()})
    return out, len(cand)


PAGE = r"""<!doctype html><html lang="ru"><head><meta charset="utf-8"><title>Проверка: люди в машинах</title>
<style>*{box-sizing:border-box;margin:0;padding:0;border:0;border-radius:0}
body{background:#09090b;color:#fafafa;font-family:Manrope,system-ui,sans-serif;font-size:13px;padding:16px 20px}
h1{font-size:18px;font-weight:800;margin-bottom:4px}.muted{color:#a1a1aa;margin-bottom:10px;max-width:900px}
.grid{display:flex;flex-wrap:wrap;gap:2px}.it{background:#18181b;padding:6px;width:272px}
.it img{display:block;margin:0 auto 6px}.btns{display:flex;gap:2px}
button{font:inherit;font-weight:700;background:#27272a;color:#e4e4e7;padding:6px;cursor:pointer;flex:1}
button.on[data-v="1"]{background:#4ade80;color:#09090b}button.on[data-v="0"]{background:#f87171;color:#09090b}
.bar{position:sticky;top:0;background:#09090b;padding:8px 0;display:flex;gap:12px;align-items:center;z-index:2}
.bar button{flex:none;padding:8px 14px;background:#fafafa;color:#09090b}</style></head><body>
<h1>Отсеянные «люди»: они правда в машине?</h1>
<div class="muted">Жёлтая рамка — человек, которого правило убрало из пешеходов; голубая — машина, внутри которой он оказался. «В машине» — водитель, пассажир или ложное срабатывание на машине. «Пешеход» — настоящий пешеход за или перед машиной, правило ошиблось. В конце — «скопировать результат» и вставить в чат.</div>
<div class="bar"><button id="copy">Скопировать результат</button><span id="stat" class="muted" style="margin:0"></span></div>
<div class="grid" id="root"></div>
<script>
const ITEMS = __ITEMS__, KEY = "vehicles-review";
let ans = JSON.parse(localStorage.getItem(KEY) || "{}");
function render() {
  root.innerHTML = ITEMS.map(it => `<div class="it"><img src="data:image/jpeg;base64,${it.img}"><div class="btns">${[["1","в машине"],["0","пешеход"]].map(([v,l]) => `<button data-k="${it.key}" data-v="${v}" class="${ans[it.key] === +v ? "on" : ""}">${l}</button>`).join("")}</div></div>`).join("");
  document.querySelectorAll("button[data-k]").forEach(b => b.onclick = () => { ans[b.dataset.k] = +b.dataset.v; localStorage.setItem(KEY, JSON.stringify(ans)); render(); });
  stat.textContent = `отмечено ${Object.keys(ans).length} из ${ITEMS.length}`;
}
copy.onclick = () => { navigator.clipboard.writeText(JSON.stringify({check: "vehicles", answers: ans})); alert("Скопировано — вставь в чат"); };
render();
</script></body></html>"""


def main() -> None:
    rng = random.Random(13)
    items = []
    for run, answers in RUNS:
        run_dir = Path(run)
        if not (run_dir / "summary.json").exists():
            continue
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        frames, (w, h) = load_frames(run_dir)
        n_person = sum(int(((d.cls == PERSON) & (d.conf >= 0.25)).sum()) for _, d in frames)
        n_drop = sum(int((people_in_vehicles(d) & (d.conf >= 0.25)).sum()) for _, d in frames)
        row = {"run": run, "minutes": round(summary["video_seconds"] / 60, 1),
               "person_dets": n_person, "dropped_dets": n_drop}
        for name, drop in (("before", False), ("after", True)):
            recs = tracks(frames, w, h, summary["fps"], drop)
            row[name] = {"tracks": len(recs), "counted": len(counted(recs)), "manual": manual(recs, answers)}
        print(json.dumps(row, ensure_ascii=False), flush=True)
        got, _ = samples(run_dir, frames, rng)
        items += got
    rng.shuffle(items)
    out = Path("runs/vehicles_check")
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.html").write_text(PAGE.replace("__ITEMS__", json.dumps(items)), encoding="utf-8")
    print(out / "index.html", len(items))


if __name__ == "__main__":
    main()
