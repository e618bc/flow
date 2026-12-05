"""Эксперимент 006, сравнение глазами: старый трекер (буфер 0,33 с из-за ошибки единиц) против нового.

    uv run python experiments/006_tracker/visual.py --video …/victoriei_1500_20min.mp4 --run runs/m20 \
        --start-wall 2026-12-04T15:00:27 --out runs/compare_tracker
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from flow.validation.compare import Clip, Comparison, Variant, build
from flow.tracking import TrackerConfig

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "004_visual_compare"))
from run import CLIP_S, pick_clips  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--start-wall", default=None)
    ap.add_argument("--out", type=Path, default=Path("runs/compare_tracker"))
    args = ap.parse_args()
    tracks = [json.loads(line) for line in (args.run / "tracks.jsonl").read_text(encoding="utf-8").splitlines()]
    summary = json.loads((args.run / "summary.json").read_text(encoding="utf-8"))
    clips = pick_clips(tracks, summary["start_s"] + summary["video_seconds"])
    # кусок, где ручной подсчёт (эксперимент 005) поймал обмен номерами: двое идут навстречу у линии
    passing = Clip("passing_0270", 270.0, CLIP_S, "двое расходятся вплотную: ручной подсчёт нашёл тут обмен номерами")
    clips = sorted([c for c in clips if abs(c.start_s - passing.start_s) >= CLIP_S] + [passing], key=lambda c: c.start_s)
    big = dict(weights="weights/yolo26s.pt", imgsz=(736, 1280))
    cmp = Comparison(
        "tracker", "Трекер: сколько держать потерянного человека",
        "Слева — как было: из-за ошибки в единицах трекер забывал человека через 0,33 с, и всё восстанавливал сшиватель "
        "(номер с «+N» — сшит N раз). Справа — исправлено: трекер сам держит человека 2 с. "
        "Смотри: один человек — один номер? Не меняются ли номерами двое, идущие рядом или навстречу?",
        [Variant("old", "было: буфер 0,33 с, IoU 0,1", tracker=TrackerConfig(lost_s=1 / 3, min_iou=0.1), **big),
         Variant("new", "стало: буфер 2 с, IoU 0,2", tracker=TrackerConfig(lost_s=2.0, min_iou=0.2), **big)],
        clips)
    start_wall = datetime.fromisoformat(args.start_wall) if args.start_wall else None
    print(build(args.video, [cmp], args.out, fps=summary["fps"], start_wall=start_wall))


if __name__ == "__main__":
    main()
