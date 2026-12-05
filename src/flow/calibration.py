"""Автокалибровка камеры по пешеходам: метры на земле без ручной разметки (эксперимент 010).

Модель: камера на высоте C над плоской землёй, наклонена вниз на θ, без крена, фокусная длина F.
Координаты кадра — в долях высоты кадра от центра: u = (x − 0,5)·W/H, v = y − 0,5.

1. Рост человека P в кадре по строке его ступней v — точная проекция:
   h(v) = P·(F·cosθ − v·sinθ)·(v·cosθ + F·sinθ) / (F·C − P·sinθ·(v·cosθ + F·sinθ)).
   При заданной F подгоняем θ и C по точкам треков (медианы — устойчиво к детям и заслонам); P = 1,70 м.
2. F подбираем так, чтобы скорость ходьбы не зависела от направления: медиана скорости на участках
   «поперёк кадра» равна медиане «вдоль глубины» (люди не ходят быстрее от камеры, чем вбок).

Точка ступней (u, v) → земля: X = u·C / (v·cosθ + F·sinθ), Z = (F·cosθ − v·sinθ)·C / (v·cosθ + F·sinθ).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

PERSON_M = 1.70  # средний рост взрослого в обуви, м — допущение; ошибка в нём даёт такую же ошибку в метрах
WINDOW_S = 2.0  # скорость — по смещению за 2 с: дрожание рамки на 5 к/с почти не влияет
MIN_H = 0.05  # точки с человеком мельче — не используем (рамка неточна)
SEG_MIN_H = 0.10  # для скорости — только близкие люди: вдали ошибка строки ступней раздувает глубину (замер 010)
F_GRID = np.geomspace(0.4, 4.0, 72)


@dataclass
class Calibration:
    aspect: float  # W/H
    F: float  # фокусная длина, высоты кадра
    theta: float  # наклон камеры вниз, рад
    C: float  # высота камеры, м
    person_m: float = PERSON_M

    def ground(self, x, y):
        """Доли кадра (ступни) → метры на земле: X — вправо, Z — от камеры. Работает с массивами."""
        u, v = (np.asarray(x) - 0.5) * self.aspect, np.asarray(y) - 0.5
        ct, st = math.cos(self.theta), math.sin(self.theta)
        den = np.maximum(v * ct + self.F * st, 1e-4)  # выше горизонта земли нет
        return u * self.C / den, (self.F * ct - v * st) * self.C / den

    def height(self, y):
        """Ожидаемый рост человека в кадре (доля высоты) по строке ступней."""
        return height_model(np.asarray(y) - 0.5, self.F, self.theta, self.C, self.person_m)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["theta_deg"] = round(math.degrees(self.theta), 1)
        d["horizon_y"] = round(0.5 - self.F * math.tan(self.theta), 3)
        return d


def height_model(v, F: float, theta: float, C: float, P: float):
    ct, st = math.cos(theta), math.sin(theta)
    den = v * ct + F * st
    return P * (F * ct - v * st) * den / (F * C - P * st * den)


def fit_pose(v: np.ndarray, h: np.ndarray, F: float, P: float) -> tuple[float, float, float]:
    """При заданной F — наклон θ и высота C по росту людей; возвращает (θ, C, медианная относительная ошибка)."""
    best = (0.0, 0.0, math.inf)
    for theta in np.radians(np.arange(0.0, 75.5, 0.5)):
        ct, st = math.cos(theta), math.sin(theta)
        den = v * ct + F * st
        ok = den > 1e-3
        if ok.mean() < 0.95:  # часть людей «выше горизонта» — такой наклон невозможен
            continue
        Cs = (P * (F * ct - v[ok] * st) * den[ok] / h[ok] + P * st * den[ok]) / F
        C = float(np.median(Cs))
        if C <= 0.5:
            continue
        pred = height_model(v[ok], F, float(theta), C, P)
        err = float(np.median(np.abs(h[ok] - pred) / np.maximum(pred, 1e-4)))
        if err < best[2]:
            best = (float(theta), C, err)
    return best


def usable(p: list[float], min_h: float = MIN_H) -> bool:
    """Точка трека, где рамка не обрезана краем кадра и человек не слишком мелкий."""
    _, x, y, h = p[:4]
    return h >= min_h and 0.02 < x < 0.98 and y < 0.985 and y - h > 0.01


def height_samples(tracks: list[dict], per_track: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """Строка ступней (v от центра кадра) и рост по точкам треков, не больше per_track точек на трек."""
    vs, hs = [], []
    for tr in tracks:
        pts = [p for p in tr["path"] if usable(p)]
        for p in pts[:: max(1, len(pts) // per_track)][:per_track]:
            vs.append(p[2] - 0.5)
            hs.append(p[3])
    if len(vs) < 50:
        raise ValueError(f"мало точек для калибровки: {len(vs)}")
    return np.array(vs), np.array(hs)


def walk_segments(tracks: list[dict], window_s: float = WINDOW_S, min_h: float = SEG_MIN_H) -> np.ndarray:
    """Пары точек трека через ~window_s, где человек идёт: [x0, y0, x1, y1, dt]."""
    out = []
    for tr in tracks:
        if tr.get("mode", "walking") != "walking":
            continue
        pts = [p for p in tr["path"] if usable(p, min_h)]
        j = 0
        for p in pts:
            while j < len(pts) and pts[j][0] - p[0] < window_s:
                j += 1
            if j >= len(pts):
                break
            q = pts[j]
            dt = q[0] - p[0]
            if dt > 1.5 * window_s:
                continue
            hm = 0.5 * (p[3] + q[3])
            # идёт: смещение больше 0,3 роста в секунду (стоящие и топчущиеся не в счёт)
            if math.hypot(q[1] - p[1], q[2] - p[2]) / hm / dt < 0.3:
                continue
            out.append([p[1], p[2], q[1], q[2], dt])
    return np.array(out).reshape(-1, 5)


def speeds(cal: Calibration, seg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Скорость, м/с, и доля смещения вдоль глубины (|dZ| / |d|) для каждого участка."""
    X0, Z0 = cal.ground(seg[:, 0], seg[:, 1])
    X1, Z1 = cal.ground(seg[:, 2], seg[:, 3])
    d = np.hypot(X1 - X0, Z1 - Z0)
    return d / seg[:, 4], np.abs(Z1 - Z0) / np.maximum(d, 1e-6)


def fit(tracks: list[dict], aspect: float, person_m: float = PERSON_M) -> tuple[Calibration, dict]:
    """Калибровка по трекам камеры и отчёт с проверками."""
    v_h, h = height_samples(tracks)
    seg_min_h = min(SEG_MIN_H, float(np.median(h)))  # высокая камера: все люди мелкие — берём крупную половину
    seg = walk_segments(tracks, min_h=seg_min_h)
    if len(seg) < 40:
        raise ValueError(f"мало участков ходьбы: {len(seg)}")
    best = None
    for F in F_GRID:
        theta, C, err = fit_pose(v_h, h, float(F), person_m)
        if not math.isfinite(err):
            continue
        cal = Calibration(aspect, float(F), theta, C, person_m)
        v, depth = speeds(cal, seg)
        lat, dep = v[depth < 0.35], v[depth > 0.85]
        if len(lat) < 15 or len(dep) < 15:
            continue
        gap = math.log(np.median(dep) / np.median(lat))
        if best is None or abs(gap) < abs(best[1]):
            best = (cal, gap, err)
    if best is None:
        raise ValueError("не хватает участков ходьбы поперёк и вдоль глубины")
    cal, gap, err = best
    v, depth = speeds(cal, seg)
    report = {
        "height_fit_median_rel_error": round(err, 3),
        "segments": int(len(seg)),
        "segments_min_h": round(seg_min_h, 3),
        "lateral_vs_depth_log_gap": round(gap, 3),
        "at_grid_edge": cal.F in (float(F_GRID[0]), float(F_GRID[-1])),
        "walk_speed_median": round(float(np.median(v)), 2),
        "walk_speed_p15": round(float(np.quantile(v, 0.15)), 2),
        "camera": {"height_m": round(cal.C, 1), "tilt_deg": round(math.degrees(cal.theta), 1),
                   "focal_frame_heights": round(cal.F, 2)},
    }
    return cal, report


def track_speed(path: list[list[float]], cal: Calibration, min_h: float = SEG_MIN_H, window_s: float = WINDOW_S
                ) -> float | None:
    """Медианная скорость трека на участках ходьбы, м/с; None — если трек короткий, стоял или был мелким.
    min_h — как при калибровке (`check.segments_min_h`): по мелким людям вдали скорость шумная (замер 010:
    при всех от 5% кадра «быстрее 2 м/с» — 21% пешеходов, при калибровочном пороге — 6%)."""
    seg = walk_segments([{"path": path}], window_s, min_h)
    if len(seg) < 2:
        return None
    v, _ = speeds(cal, seg)
    return float(np.median(v))


def save_calibration(camera_dir: Path, run_dirs: list[Path]) -> dict:
    """Автокалибровка по трекам прогонов камеры → camera_dir/calibration.json."""
    import json

    tracks, aspect = [], None
    for d in run_dirs:
        w, h = json.loads((d / "summary.json").read_text(encoding="utf-8"))["frame_size"]
        aspect = w / h
        tracks += [json.loads(x) for x in (d / "tracks.jsonl").read_text(encoding="utf-8").splitlines() if x]
    cal, rep = fit(tracks, aspect)
    out = {"calibration": cal.to_dict(), "check": rep, "runs": [d.name for d in run_dirs], "tracks": len(tracks)}
    (camera_dir / "calibration.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out
