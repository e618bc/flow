"""Автокалибровка по пешеходам на синтетической камере с известными высотой, наклоном и фокусом."""

import math

import numpy as np

from flow.calibration import fit, track_speed


def synthetic_tracks(F=1.2, theta_deg=20.0, C=8.0, aspect=16 / 9, speed=1.3, n=300, seed=0):
    rng = np.random.default_rng(seed)
    th = math.radians(theta_deg)
    ct, st = math.cos(th), math.sin(th)

    def project(X, Y, Z):
        yc, zc = Y * ct - Z * st, Y * st + Z * ct
        return F * X / zc, F * yc / zc

    tracks = []
    for _ in range(n):
        X, Z = rng.uniform(-8, 8), rng.uniform(10, 45)
        ang = rng.uniform(0, 2 * math.pi)
        s = speed * rng.uniform(0.85, 1.15)
        tall = 1.70 * rng.uniform(0.93, 1.07)
        path = []
        for k in range(50):  # 10 с на 5 к/с
            t = k * 0.2
            gx, gz = X + s * t * math.cos(ang), Z + s * t * math.sin(ang)
            u, vf = project(gx, C, gz)
            _, vh = project(gx, C - tall, gz)
            x, y, h = u / aspect + 0.5, vf + 0.5, vf - vh
            x += rng.normal(0, 0.002)
            y += rng.normal(0, 0.002)
            h *= 1 + rng.normal(0, 0.03)
            if 0 < x < 1 and 0 < y < 1 and y - h > 0:
                path.append([t, x, y, h])
        if len(path) >= 15:
            tracks.append({"mode": "walking", "path": path})
    return tracks


def test_recovers_camera_and_speed():
    tracks = synthetic_tracks()
    cal, rep = fit(tracks, 16 / 9)
    assert abs(rep["walk_speed_median"] - 1.3) / 1.3 < 0.1, rep
    assert abs(cal.C - 8.0) / 8.0 < 0.2, rep
    assert abs(math.degrees(cal.theta) - 20.0) < 6, rep
    near = max(tracks, key=lambda t: max(p[3] for p in t["path"]))  # скорость трека — по крупным людям
    v = track_speed(near["path"], cal, rep["segments_min_h"])
    assert v is not None and 0.9 < v < 1.8


def test_other_camera():
    tracks = synthetic_tracks(F=0.9, theta_deg=35.0, C=12.0, seed=1)
    cal, rep = fit(tracks, 16 / 9)
    assert abs(rep["walk_speed_median"] - 1.3) / 1.3 < 0.12, rep
    assert abs(cal.C - 12.0) / 12.0 < 0.3, rep  # высота камеры — побочный результат, на крутом наклоне ±30%
