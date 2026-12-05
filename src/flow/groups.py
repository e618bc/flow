"""Группы и одиночки по трекам в метрах (эксперимент 011).

Пара треков «вместе», если люди идут рядом: расстояние по земле ≤ dist_m, разница скоростей ≤ dv_ms,
оба движутся — не меньше min_s секунд и не меньше min_frac того времени, когда они близко (≤ 3·dist_m).
Группы — связные компоненты пар. Метры — по автокалибровке камеры (flow.calibration).
Внешность не используется: только положение и движение.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from flow.calibration import MIN_H, Calibration


@dataclass
class GroupConfig:
    dist_m: float = 1.5
    dv_ms: float = 0.5
    min_speed: float = 0.4  # оба идут; стоящие компании — это остановки, не группы на ходу
    min_s: float = 4.0
    min_frac: float = 0.7


def _ground_series(tr: dict, cal: Calibration) -> dict[float, tuple[float, float, float, float]]:
    """Время → (X, Z, vX, vZ) по точкам трека; скорость сглажена по ±1 с."""
    pts = np.array([p[:4] for p in tr["path"] if p[3] >= MIN_H])
    if len(pts) < 5:
        return {}
    X, Z = cal.ground(pts[:, 1], pts[:, 2])
    t = pts[:, 0]
    out = {}
    for i in range(len(t)):
        j0, j1 = max(0, i - 5), min(len(t) - 1, i + 5)
        dt = max(t[j1] - t[j0], 1e-6)
        out[round(float(t[i]), 1)] = (float(X[i]), float(Z[i]), float((X[j1] - X[j0]) / dt), float((Z[j1] - Z[j0]) / dt))
    return out


def pair_stats(tracks: list[dict], cal: Calibration, cfg: GroupConfig = GroupConfig(), fps: float = 5.0) -> dict:
    """По каждой паре, которая хоть раз была близко: (секунд рядом на ходу, секунд близко)."""
    series = {tr["track_id"]: _ground_series(tr, cal) for tr in tracks if tr.get("mode", "walking") == "walking"}
    at: dict[float, list[int]] = defaultdict(list)
    for tid, s in series.items():
        for t in s:
            at[t].append(tid)
    together, near = Counter(), Counter()
    for t, ids in at.items():
        for i in range(len(ids)):
            a = series[ids[i]][t]
            for j in range(i + 1, len(ids)):
                b = series[ids[j]][t]
                d = np.hypot(a[0] - b[0], a[1] - b[1])
                if d > 3 * cfg.dist_m:
                    continue
                key = (min(ids[i], ids[j]), max(ids[i], ids[j]))
                near[key] += 1
                va, vb = np.hypot(a[2], a[3]), np.hypot(b[2], b[3])
                if d <= cfg.dist_m and va >= cfg.min_speed and vb >= cfg.min_speed \
                        and np.hypot(a[2] - b[2], a[3] - b[3]) <= cfg.dv_ms:
                    together[key] += 1
    return {k: (together[k] / fps, near[k] / fps) for k in near}


def find_groups(tracks: list[dict], cal: Calibration, cfg: GroupConfig = GroupConfig(), fps: float = 5.0
                ) -> tuple[list[tuple[int, int]], dict[int, int]]:
    """Пары «вместе» и размер группы для каждого трека (1 — один)."""
    stats = pair_stats(tracks, cal, cfg, fps)
    pairs = [k for k, (tog, near) in stats.items() if tog >= cfg.min_s and tog / max(near, 1e-9) >= cfg.min_frac]
    parent = {tr["track_id"]: tr["track_id"] for tr in tracks}

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in pairs:
        parent[root(a)] = root(b)
    sizes = Counter(root(i) for i in parent)
    return pairs, {i: sizes[root(i)] for i in parent}
