"""Сетка 1×1 м на земле по автокалибровке камеры (эксперимент 010) — наглядно «камера сама поняла метры».

Сетка повёрнута вдоль главного направления ходьбы (по трекам). Только для показа.

    uv run python scripts/ground_grid.py --camera configs/cameras/kabukicho2 --runs runs/kabukicho2_sample/20261204_0800 \
        --frame runs/features/kab_frame.jpg --out runs/features/kab_grid.jpg
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

from flow.calibration import Calibration, walk_segments


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=Path, required=True)
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--frame", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--zmax", type=float, default=30.0, help="до скольких метров от камеры рисовать")
    args = ap.parse_args()
    c = json.loads((args.camera / "calibration.json").read_text(encoding="utf-8"))["calibration"]
    cal = Calibration(c["aspect"], c["F"], c["theta"], c["C"], c["person_m"])
    tracks = [json.loads(x) for r in args.runs for x in (r / "tracks.jsonl").read_text(encoding="utf-8").splitlines() if x]
    seg = walk_segments(tracks)
    X0, Z0 = cal.ground(seg[:, 0], seg[:, 1])
    X1, Z1 = cal.ground(seg[:, 2], seg[:, 3])
    ang = np.arctan2(Z1 - Z0, X1 - X0)
    # главное направление — по удвоенному углу (туда и обратно — одно направление)
    a = 0.5 * math.atan2(np.median(np.sin(2 * ang)), np.median(np.cos(2 * ang)))
    ca, sa = math.cos(a), math.sin(a)
    img = cv2.imread(str(args.frame))
    H, W = img.shape[:2]
    ct, st = math.cos(cal.theta), math.sin(cal.theta)

    def proj(X, Z):
        v = cal.F * (cal.C * ct - Z * st) / (Z * ct + cal.C * st)
        u = X * (v * ct + cal.F * st) / cal.C
        return u * H + W / 2, (v + 0.5) * H

    # видимая земля: нижняя часть кадра → диапазон в повёрнутых координатах
    ys, xs = np.meshgrid(np.linspace(0.5 - cal.F * math.tan(cal.theta) + 0.05, 1.0, 40), np.linspace(0, 1, 40))
    GX, GZ = cal.ground(xs.ravel(), ys.ravel())
    keep = GZ < args.zmax
    S, N = GX[keep] * ca + GZ[keep] * sa, -GX[keep] * sa + GZ[keep] * ca
    layer = img.copy()

    def line(points):
        pts = [proj(s * ca - n * sa, s * sa + n * ca) for s, n in points]
        pts = [p for p, (s, n) in zip(pts, points) if 0 < s * sa + n * ca < args.zmax]
        if len(pts) > 1:
            cv2.polylines(layer, [np.array(pts, np.int32)], False, (60, 220, 250), 2, cv2.LINE_AA)

    for s in np.arange(math.floor(S.min()), math.ceil(S.max()) + 1):
        line([(s, n) for n in np.linspace(N.min(), N.max(), 80)])
    for n in np.arange(math.floor(N.min()), math.ceil(N.max()) + 1):
        line([(s, n) for s in np.linspace(S.min(), S.max(), 80)])
    cv2.addWeighted(layer, 0.5, img, 0.5, 0, dst=img)
    cv2.imwrite(str(args.out), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(args.out, f"камера {cal.C:.1f} м, наклон {math.degrees(cal.theta):.0f}°, поворот сетки {math.degrees(a):.0f}°")


if __name__ == "__main__":
    main()
