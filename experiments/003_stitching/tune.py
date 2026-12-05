"""Эксперимент 003, подбор: какие настройки сшивания лучше — по отметкам человека и искусственным разрывам.

Детекции прогона сохранены, поэтому трекинг со сшиванием пересчитываем за секунды для каждого
варианта настроек и сверяем:
1. с отметками человека (`review_m20.json`): треки, отмеченные «склеены разные люди», должны
   распасться на куски; верные треки — остаться целыми;
2. с искусственными разрывами 1–5 с на чистых треках (как в run.py).

Запуск: uv run python experiments/003_stitching/tune.py runs/m20
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np

from flow.replay import load_person_frames, retrack
from flow.tracking import StitchConfig, TrackerConfig

from run import artificial_gaps, clean_tracks  # noqa: E402 — соседний скрипт эксперимента

HERE = Path(__file__).parent
GAPS_S = [1.0, 2.0, 3.0, 4.0, 5.0]
MIN_TRACK_POINTS = 3

VARIANTS = {
    "4s (было)": StitchConfig(max_gap_s=4.0),
    "6s": StitchConfig(max_gap_s=6.0),
    "6s, мелкие<8% до 2 с": StitchConfig(max_gap_s=6.0, small_h=0.08, small_max_gap_s=2.0),
    "6s, мелкие<8% до 3 с": StitchConfig(max_gap_s=6.0, small_h=0.08, small_max_gap_s=3.0),
    "6s, мелкие<10% до 2 с": StitchConfig(max_gap_s=6.0, small_h=0.10, small_max_gap_s=2.0),
    "4s, мелкие<8% до 2 с": StitchConfig(max_gap_s=4.0, small_h=0.08, small_max_gap_s=2.0),
}


def pieces(orig: dict, index: dict, W: int, H: int) -> tuple[set[int], bool]:
    """На какие выходные треки легли точки исходного трека; и вышел ли выходной трек за его время."""
    ids = set()
    for t, x, y, h in orig["path"]:
        tol = 0.15 * h * H
        for (fx, fy), tid in index.get(round(t, 2), []):
            if abs(fx - x * W) < tol and abs(fy - y * H) < tol:
                ids.add(tid)
                break
    return ids, False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--review", type=Path, default=HERE / "review_m20.json")
    args = ap.parse_args()

    summary = json.loads((args.run_dir / "summary.json").read_text(encoding="utf-8"))
    tcfg = TrackerConfig(fps=summary["fps"])
    frames, size = load_person_frames(args.run_dir)
    W, H = size
    answers = json.loads(args.review.read_text(encoding="utf-8"))["answers"]
    # отметки человека ставились на треки исходного прогона; после `flow retrack` они в tracks_run.jsonl
    orig_file = args.run_dir / "tracks_run.jsonl"
    orig_file = orig_file if orig_file.exists() else args.run_dir / "tracks.jsonl"
    orig = {str(t["track_id"]): t for t in map(json.loads, orig_file.open(encoding="utf-8"))}
    chosen = clean_tracks(retrack(frames, size, tcfg, StitchConfig()), 8.0, 40)

    rows = []
    for name, st in VARIANTS.items():
        out = [t for t in retrack(frames, size, tcfg, st) if len(t.points) >= MIN_TRACK_POINTS]
        index = defaultdict(list)
        span = {}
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
                if len(ids) == 1:  # трек цел, но не пришили ли к нему ещё кого-то
                    a, b = span[next(iter(ids))]
                    human["ok_extended"] += a < orig[tid]["t_start"] - 0.5 or b > orig[tid]["t_end"] + 0.5
        gaps, tested = artificial_gaps(frames, size, tcfg, chosen, st, GAPS_S)
        row = {"variant": name, "tracks": len(out), "stitched_tracks": sum(1 for t in out if t.stitch_gaps),
               "human": human, "artificial": gaps, "tested": tested, "config": asdict(st)}
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    (args.run_dir / "exp003_tune.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\nВариант | треков | склейки человека распались | верные целы | верные удлинились | "
          + " | ".join(f"{g:.0f} с: восст./чужой" for g in GAPS_S))
    for r in rows:
        h = r["human"]
        cells = " | ".join(f"{r['artificial'][f'{g:.0f} с']['recovered']:.0%}/{r['artificial'][f'{g:.0f} с']['wrong']:.0%}"
                           for g in GAPS_S)
        print(f"{r['variant']} | {r['tracks']} | {h['merged_split']}/{h['merged_total']} | {h['ok_whole']}/{h['ok_total']} | "
              f"{h['ok_extended']} | {cells}")


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
