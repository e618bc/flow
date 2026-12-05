"""Эксперимент 013: правило против отметок человека — отсеивает ли оно всё ещё размеченные случаи.

Отметки (answers.json) сделаны по первой версии правила (без условия «ниже крыши»): ключ «прогон:время»,
1 — человек правда в машине, 0 — пешеход. Для каждого ключа — детекции, которые первая версия отсеивала
в этом кадре, и решение текущего правила по ним.

    uv run python experiments/013_people_in_vehicles/check_labels.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from flow.detection import people_in_vehicles
from flow.replay import load_frames

HERE = Path(__file__).parent
RUNS = {"m20": "runs/m20", "20261204_0800": "runs/kabukicho2_sample/20261204_0800",
        "20261204_1200": "runs/kabukicho2_sample/20261204_1200", "20261204_1800": "runs/day_sample/20261204_1800"}
answers = json.loads((HERE / "answers.json").read_text(encoding="utf-8"))["answers"]
res = {1: [0, 0], 0: [0, 0]}  # метка → [всё ещё отсеивается, всего]
for name, run in RUNS.items():
    keys = {round(float(k.split(":")[1]), 1): v for k, v in answers.items() if k.split(":")[0] == name}
    frames, _ = load_frames(Path(run))
    for t, d in frames:
        v = keys.get(round(t, 1))
        if v is None:
            continue
        old = people_in_vehicles(d, below_roof=-1.0) & (d.conf >= 0.25)
        new = people_in_vehicles(d) & (d.conf >= 0.25)
        res[v][1] += 1
        res[v][0] += bool((old & new).any())
print(f"в машине (верно отсеяны первой версией): текущее правило отсеивает {res[1][0]} из {res[1][1]}")
print(f"пешеходы (ошибка первой версии): текущее правило всё ещё отсеивает {res[0][0]} из {res[0][1]}")
