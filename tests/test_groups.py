"""Группы: двое рядом на ходу — вместе; встречные и далёкие — нет."""

import math

from flow.calibration import Calibration
from flow.groups import find_groups

CAL = Calibration(16 / 9, 1.2, math.radians(20), 8.0)


def walker(tid, x0, z0, vx, vz, t0=0.0, n=50):
    """Трек по земле → кадр: проектируем ступни и рост по калибровке."""
    th, F, C = CAL.theta, CAL.F, CAL.C
    ct, st = math.cos(th), math.sin(th)
    path = []
    for k in range(n):
        t = t0 + k * 0.2
        X, Z = x0 + vx * t, z0 + vz * t
        yc, zc = C * ct - Z * st, C * st + Z * ct
        u, v = F * X / zc, F * yc / zc
        y = v + 0.5
        path.append([round(t, 1), u / CAL.aspect + 0.5, y, float(CAL.height(y))])
    return {"track_id": tid, "mode": "walking", "path": path}


def test_side_by_side_is_group_and_oncoming_is_not():
    tracks = [walker(1, 0.0, 12.0, 0.0, 1.3), walker(2, 0.8, 12.0, 0.0, 1.3),  # рядом, в одну сторону
              walker(3, -1.0, 22.0, 0.0, -1.3),  # встречный, проходит мимо
              walker(4, 4.0, 12.0, 0.0, 1.3)]  # параллельно, но далеко
    pairs, size = find_groups(tracks, CAL)
    assert pairs == [(1, 2)]
    assert size == {1: 2, 2: 2, 3: 1, 4: 1}
