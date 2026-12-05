"""Эксперимент 007, сравнение глазами: видят ли модели крупнее людей за тонкими препятствиями (стволы, ветки).

Человек на странице сравнения 006 отметил: «дерево съедает людей, хотя я спокойно вижу сквозь дерево».
Детекции и так сохраняются от уверенности 0,1 и подхватываются трекером, значит, порог тут не поможет:
нужна модель, устойчивее к частичному заслону. Трекер и сшиватель у всех вариантов одинаковые.

    uv run python experiments/007_occlusion/visual.py --video …/victoriei_1500_20min.mp4 \
        --start-wall 2026-12-04T15:00:27 --out runs/compare_occlusion
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from flow.validation.compare import Clip, Comparison, Variant, build

CLIPS = [  # куски, где на странице 006 человек отметил «все плохо»
    Clip("passing_0270", 270.0, 20.0, "двое расходятся вплотную, деревья посреди тротуара"),
    Clip("busy_0695", 695.0, 20.0, "больше всего людей одновременно"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--start-wall", default=None)
    ap.add_argument("--out", type=Path, default=Path("runs/compare_occlusion"))
    args = ap.parse_args()
    cmp = Comparison(
        "occlusion", "Детектор за тонкими препятствиями",
        "Слева — текущий детектор, дальше — модели крупнее. Смотри на людей за стволами и ветками и в толпе: "
        "у кого рамка держится, пока человек виден глазу, и меньше обрывов номеров? "
        "Скорость на процессоре без видеокарты указана в подписи (замер или оценка); на видеокарте все быстрые.",
        [Variant("y26s_1280", "YOLO26s, 1280 — сейчас (~165 мс/кадр, замер)", weights="weights/yolo26s.pt", imgsz=(736, 1280)),
         Variant("y26m_1280", "YOLO26m, 1280 — средняя (~400 мс/кадр, оценка)", weights="weights/yolo26m.pt", imgsz=(736, 1280)),
         Variant("y11x_1920", "YOLO11x, 1920 — самая крупная (~2,5 с/кадр, замер в 001)", weights="weights/yolo11x.pt",
                 imgsz=(1088, 1920))],
        CLIPS)
    start_wall = datetime.fromisoformat(args.start_wall) if args.start_wall else None
    print(build(args.video, [cmp], args.out, fps=5.0, start_wall=start_wall))


if __name__ == "__main__":
    main()
