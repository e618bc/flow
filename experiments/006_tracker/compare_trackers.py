"""Эксперимент 006: какой трекер и с какими порогами меньше рвёт треки и реже склеивает разных людей.

Детекции прогона сохранены, поэтому каждый вариант трекера пересчитывается без видео. Сшиватель
одинаковый во всех вариантах (текущие настройки). Метрики:
1. полные треки — доля учтённых треков (рост ≥ 6% кадра), которые начинаются и кончаются на краю
   кадра или вдали (рост < 7%), а не посреди кадра; без разметки;
2. отметки человека (`experiments/003_stitching/review_m20.json`): склейки разных людей должны распасться,
   верные треки — остаться целыми и не удлиниться за счёт чужих;
3. искусственные разрывы 1–5 с на чистых треках: восстановлен / пришит чужой / не восстановлен.

Запуск: uv run python experiments/006_tracker/compare_trackers.py runs/m20
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np

from flow.replay import load_person_frames, retrack
from flow.tracking import StitchConfig, TrackerConfig, at_edge

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "003_stitching"))
from run import artificial_gaps, clean_tracks  # noqa: E402
from tune import pieces  # noqa: E402

GAPS_S = [1.0, 2.0, 3.0, 4.0, 5.0]
FAR_H, BOUNDARY_H, MIN_POINTS = 0.06, 0.07, 3

VARIANTS = {
    "ByteTrack, буфер 0,33 с (было, ошибка единиц)": TrackerConfig(lost_s=1 / 3),
    "ByteTrack 2 с, IoU 0,1": TrackerConfig(lost_s=2.0, min_iou=0.1),
    "ByteTrack 2 с, IoU 0,2": TrackerConfig(lost_s=2.0, min_iou=0.2),
    "ByteTrack 2 с, IoU 0,3": TrackerConfig(lost_s=2.0, min_iou=0.3),
    "ByteTrack 1 с, IoU 0,2": TrackerConfig(lost_s=1.0, min_iou=0.2),
    "ByteTrack+BIoU 2 с, IoU 0,3": TrackerConfig(lost_s=2.0, min_iou=0.3, kind="bytetrack_biou"),
    "C-BIoU 2 с": TrackerConfig(lost_s=2.0, kind="cbiou"),
    "BoT-SORT без CMC 2 с": TrackerConfig(lost_s=2.0, kind="botsort"),
    "OC-SORT 2 с, IoU 0,2": TrackerConfig(lost_s=2.0, min_iou=0.2, kind="ocsort"),
}


def completeness(tracks, W: int, H: int) -> dict:
    counted = [t for t in tracks if len(t.points) >= MIN_POINTS and max(p.h for p in t.points) >= FAR_H * H]

    def boundary(p) -> bool:
        return at_edge(p, W, H, 0.01) or p.h < BOUNDARY_H * H

    both = sum(boundary(t.first) and boundary(t.last) for t in counted)
    none = sum(not boundary(t.first) and not boundary(t.last) for t in counted)
    return {"counted": len(counted), "complete": round(both / max(len(counted), 1), 3),
            "both_mid": round(none / max(len(counted), 1), 3)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--review", type=Path, default=HERE.parent / "003_stitching" / "review_m20.json")
    ap.add_argument("--only", default="", help="подстрока имени варианта")
    args = ap.parse_args()

    summary = json.loads((args.run_dir / "summary.json").read_text(encoding="utf-8"))
    fps = summary["fps"]
    frames, size = load_person_frames(args.run_dir)
    W, H = size
    answers = json.loads(args.review.read_text(encoding="utf-8"))["answers"]
    orig_file = args.run_dir / "tracks_run.jsonl"
    orig_file = orig_file if orig_file.exists() else args.run_dir / "tracks.jsonl"
    orig = {str(t["track_id"]): t for t in map(json.loads, orig_file.open(encoding="utf-8"))}
    st = StitchConfig()
    # эталонные чистые треки для искусственных разрывов — одни и те же для всех вариантов
    chosen = clean_tracks(retrack(frames, size, TrackerConfig(fps=fps, lost_s=1 / 3), StitchConfig()), 8.0, 40)

    rows = []
    for name, tcfg in VARIANTS.items():
        if args.only and args.only not in name:
            continue
        tcfg.fps = fps
        t0 = time.time()
        out = [t for t in retrack(frames, size, tcfg, st) if len(t.points) >= MIN_POINTS]
        sec = time.time() - t0
        index, span = defaultdict(list), {}
        for tr in out:
            span[tr.track_id] = (tr.first.t, tr.last.t)
            for p in tr.points:
                index[round(p.t, 2)].append((p.foot, tr.track_id))
        human = {"merged_split": 0, "merged_total": 0, "ok_whole": 0, "ok_total": 0, "ok_extended": 0}
        for tid, verdict in answers.items():
            ids, _ = pieces(orig[tid], index, W, H)
            if verdict == "merged":
                human["merged_total"] += 1
                human["merged_split"] += len(ids) >= 2
            elif verdict == "ok":
                human["ok_total"] += 1
                human["ok_whole"] += len(ids) == 1
                if len(ids) == 1:
                    a, b = span[next(iter(ids))]
                    human["ok_extended"] += a < orig[tid]["t_start"] - 0.5 or b > orig[tid]["t_end"] + 0.5
        gaps, tested = artificial_gaps(frames, size, tcfg, chosen, st, GAPS_S)
        row = {"variant": name, "tracks": len(out), "stitched_tracks": sum(1 for t in out if t.stitch_gaps),
               "stitches": sum(len(t.stitch_gaps) for t in out), **completeness(out, W, H),
               "retrack_s": round(sec, 1), "human": human, "artificial": gaps, "tested": tested,
               "tracker": asdict(tcfg)}
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    (args.run_dir / "exp006_trackers.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\nВариант | треков | учтено | полных | оба конца посреди | сшиваний | склейки распались | верные целы | "
          "верные удлинились | " + " | ".join(f"{g:.0f} с восст./чужой" for g in GAPS_S) + " | с")
    for r in rows:
        h = r["human"]
        cells = " | ".join(f"{r['artificial'][f'{g:.0f} с']['recovered']:.0%}/{r['artificial'][f'{g:.0f} с']['wrong']:.0%}"
                           for g in GAPS_S)
        print(f"{r['variant']} | {r['tracks']} | {r['counted']} | {r['complete']:.0%} | {r['both_mid']:.0%} | {r['stitches']} | "
              f"{h['merged_split']}/{h['merged_total']} | {h['ok_whole']}/{h['ok_total']} | {h['ok_extended']} | {cells} | {r['retrack_s']}")


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
