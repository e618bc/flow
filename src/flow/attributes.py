"""Признаки трека из объектов, которые находит тот же детектор: на чём едет, что несёт, с кем идёт.

Объект привязываем к человеку по геометрии рамок на каждом кадре; у трека копим, в какой доле
кадров объект был рядом. Каждый объект достаётся только ближайшему человеку.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from flow.detection import Detections
from flow.tracking import TrackPoint

OBJECTS = {1: "bicycle", 3: "motorcycle", 16: "dog", 24: "backpack", 25: "umbrella", 26: "handbag", 28: "suitcase"}
RIDES = ("bicycle", "motorcycle")
MIN_SHARE = 0.3  # признак есть, если объект был рядом хотя бы в этой доле кадров трека
MIN_POINTS = 2


def _fits(label: str, p: TrackPoint, o: np.ndarray) -> float | None:
    """Подходит ли объект `o` (x1, y1, x2, y2) человеку `p`; чем меньше число, тем ближе. None — не подходит."""
    h = max(p.h, 1.0)
    pcx = (p.x1 + p.x2) / 2
    ox1, oy1, ox2, oy2 = o
    ocx, ocy = (ox1 + ox2) / 2, (oy1 + oy2) / 2
    dx = abs(ocx - pcx) / h
    ix = max(0.0, min(p.x2, ox2) - max(p.x1, ox1))
    iy = max(0.0, min(p.y2, oy2) - max(p.y1, oy1))
    o_area = max((ox2 - ox1) * (oy2 - oy1), 1.0)
    overlap = ix * iy / o_area
    if label in RIDES:  # транспорт под нижней половиной человека
        if dx < 0.5 and overlap > 0.3 and oy2 > p.y1 + 0.5 * h:
            return dx
    elif label == "umbrella":  # над головой или у верха рамки
        if dx < 0.6 and p.y1 - 0.6 * h < ocy < p.y1 + 0.4 * h:
            return dx
    elif label == "dog":  # рядом, низом на уровне ступней, ниже человека
        if dx < 1.2 and abs(oy2 - p.y2) < 0.3 * h and (oy2 - oy1) < 0.7 * h:
            return dx
    elif label == "suitcase":  # у ног, рядом
        if dx < 0.7 and abs(oy2 - p.y2) < 0.3 * h:
            return dx
    elif label in ("backpack", "handbag"):  # на человеке
        if overlap > 0.5:
            return dx
    return None


def associate(points: dict[int, TrackPoint], dets: Detections, min_conf: float = 0.3) -> dict[int, set[str]]:
    """Какие объекты кадра у каких людей. `points` — номер трека → его точка на этом кадре."""
    found: dict[int, set[str]] = {tid: set() for tid in points}
    if not points:
        return found
    for box, conf, cls in zip(dets.xyxy, dets.conf, dets.cls):
        label = OBJECTS.get(int(cls))
        if label is None or conf < min_conf:
            continue
        best = None
        for tid, p in points.items():
            score = _fits(label, p, box)
            if score is not None and (best is None or score < best[0]):
                best = (score, tid)
        if best is not None:
            found[best[1]].add(label)
    return found


def summarize(counts: Counter, n_points: int) -> dict:
    """Итог по треку: доли кадров с каждым объектом, признаки и способ передвижения."""
    shares = {k: round(v / max(n_points, 1), 3) for k, v in counts.items()}
    tags = sorted(k for k, v in counts.items() if v >= MIN_POINTS and shares[k] >= MIN_SHARE)
    ride = max((k for k in RIDES if k in tags), key=lambda k: shares[k], default=None)
    return {"object_shares": shares, "tags": tags, "mode": ride or "walking"}
