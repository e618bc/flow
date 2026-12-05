"""Эксперимент 007: сколько людей детектор видит в полосе деревьев — прямая мера «дерево съедает людей».

Полоса деревьев — клетки, где треки чаще всего рвутся (learn_occlusion по 20 минутам Бухареста, без ручной
разметки: легли на линию стволов вдоль тротуара и на столбики). Для каждого варианта из run.py — людей на кадр
всего и в этой полосе при уверенности ≥ 0,25 и ≥ 0,4.

    uv run python experiments/007_occlusion/tree_band.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from flow.tracking import OCCLUSION_GRID, learn_occlusion

tracks = [json.loads(x) for x in Path("runs/m20/tracks.jsonl").read_text(encoding="utf-8").splitlines() if x]
cells = np.array(sorted(learn_occlusion(tracks, min_events=5)))
gx, gy = OCCLUSION_GRID
print(f"клеток в полосе деревьев: {len(cells)} из {gx * gy}")
for v in sorted(Path("runs/exp007").iterdir()):
    if not (v / "summary.json").exists():
        continue
    W, H = json.loads((v / "summary.json").read_text(encoding="utf-8"))["frame_size"]
    d = pd.read_parquet(v / "detections.parquet")
    d = d[d.cls == 0]
    frames = d.frame.nunique()
    fx, fy = (d.x1 + d.x2) / 2 / W, d.y2 / H
    cell = np.minimum((fy * gy).astype(int), gy - 1) * gx + np.minimum((fx * gx).astype(int), gx - 1)
    tree = np.isin(cell, cells)
    print(v.name, " ".join(f"conf≥{t}: всего {(d.conf >= t).sum() / frames:.2f}, у деревьев {((d.conf >= t) & tree).sum() / frames:.2f};"
                           for t in (0.25, 0.4)))
