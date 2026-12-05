"""Эксперимент 012: стоявшего человека, которого детектор потерял, находим на том же месте (разрыв до 10–15 с).

Наблюдение на Кабукитё: многие обрывы — стоящие люди, которых детектор теряет на 6–12 с и находит ровно
там же; сшивание (до 6 с) их не соединяет, из-за этого занижено время задержки и люди «появляются» посреди улицы.
Правило: если последние 2 с трек стоял, ждём его до stand_max_gap_s и принимаем новый кусок только почти
в той же точке (≤ 0,4 роста) и того же размера.

Метрики по вариантам на Бухаресте (m20) и Кабукитё (12:00): треков, учтено, маршрут целиком, сшиваний и из них
длинных (> 6 с), остановок ≥ 5 с и их суммарная длительность; на Бухаресте — отметки человека (эксперимент 003):
распались ли 3 склейки разных людей и целы ли 55 верных треков.

    uv run python experiments/012_standing/run.py
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

from flow.aggregate import FAR_H, Zones, find_stops
from flow.replay import load_person_frames, retrack
from flow.tracking import StitchConfig, TrackerConfig, at_edge

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "003_stitching"))
from tune import pieces  # noqa: E402

RUNS = [("runs/m20", "bucharest_victoriei"), ("runs/kabukicho2_sample/20261204_1200", "kabukicho2")]
V1 = StitchConfig()
VARIANTS = {"v1 — сейчас": V1, "стоявший до 10 с": replace(V1, stand_max_gap_s=10.0),
            "стоявший до 15 с": replace(V1, stand_max_gap_s=15.0)}


def record(tr, W: int, H: int) -> dict:
    def end(p):
        return {"x": p.foot[0] / W, "y": p.foot[1] / H, "h": p.h / H, "at_edge": at_edge(p, W, H, 0.01)}
    return {"appear": end(tr.first), "disappear": end(tr.last),
            "path": [[p.t, p.foot[0] / W, p.foot[1] / H, p.h / H] for p in tr.points]}


def human_labels(run_dir: Path, out: list, W: int, H: int) -> dict | None:
    review = HERE.parent / "003_stitching" / "review_m20.json"
    orig_file = run_dir / "tracks_run.jsonl"
    if run_dir.name != "m20" or not orig_file.exists():
        return None
    answers = json.loads(review.read_text(encoding="utf-8"))["answers"]
    orig = {str(t["track_id"]): t for t in map(json.loads, orig_file.open(encoding="utf-8"))}
    index = defaultdict(list)
    for tr in out:
        for p in tr.points:
            index[round(p.t, 2)].append((p.foot, tr.track_id))
    res = {"merged_split": 0, "merged_total": 0, "ok_whole": 0, "ok_total": 0}
    for tid, verdict in answers.items():
        ids, _ = pieces(orig[tid], index, W, H)
        if verdict == "merged":
            res["merged_total"] += 1
            res["merged_split"] += len(ids) >= 2
        elif verdict == "ok":
            res["ok_total"] += 1
            res["ok_whole"] += len(ids) == 1
    return res


def main() -> None:
    for run, cam in RUNS:
        run_dir = Path(run)
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        frames, (W, H) = load_person_frames(run_dir)
        zones = Zones(json.loads(Path(f"configs/cameras/{cam}/camera.json").read_text(encoding="utf-8"))["zones"], [])
        for name, st in VARIANTS.items():
            out = [t for t in retrack(frames, (W, H), TrackerConfig(fps=summary["fps"]), st) if len(t.points) >= 3]
            recs = [record(t, W, H) for t in out]
            counted = [r for r in recs if max(p[3] for p in r["path"]) >= FAR_H]
            complete = sum(zones.classify(r["appear"]) >= 0 and zones.classify(r["disappear"]) >= 0 for r in counted)
            gaps = [g for t in out for g in t.stitch_gaps]
            stops = [s for r in counted for s in find_stops(r["path"], W / H)]
            row = {"camera": cam, "variant": name, "tracks": len(out), "counted": len(counted),
                   "complete": round(complete / max(len(counted), 1), 3), "stitches": len(gaps),
                   "long_stitches": sum(g > V1.max_gap_s for g in gaps), "stops": len(stops),
                   "stop_minutes": round(sum(s[3] for s in stops) / 60, 1),
                   "human": human_labels(run_dir, out, W, H)}
            print(json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
