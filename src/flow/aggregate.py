"""Агрегаты для города: из треков — числа по времени и месту. Наружу уходят только они.

Что считаем (всё — по интервалам времени, интенсивности — на час наблюдения, чтобы выборка
«10 минут каждого часа» и сплошная запись сравнивались честно):
- поток: сколько людей, велосипедистов, мотоциклистов; направления движения;
- время в кадре (медиана) и остановки — где люди задерживаются;
- зоны входа и выхода (края кадра, дальний конец улицы, двери) и потоки между ними; конец трека
  вне зон — обрыв (дерево, столб, человек заслонил), а не вход или выход;
- тепловая карта — где люди проводят время;
- признаки: с собакой, с зонтом, с чемоданом, с рюкзаком или сумкой.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

MODES = ("walking", "bicycle", "motorcycle")
TAGS = ("dog", "umbrella", "suitcase", "backpack", "handbag", "stroller", "wheelchair")
# второй этап по трекам (flow classify, эксперимент 009): класс YOLOE на вырезках и порог уверенности —
# предварительный, уточняется проверкой человеком. Самокат — ещё и скорость трека ≥ 2 м/с: на вырезке модель
# путает его с ногами, столбами и припаркованными самокатами (замер на m20).
# самокат пока не выдаём: по вырезке модель путает его с ногами и столбами, со скоростью ≥ 2 м/с остаются
# нераспознанные велосипеды и мопеды (эксперимент 009); включить — добавить "scooter": ("kick scooter", порог)
CLASSIFY_TAGS = {"stroller": ("stroller", 0.1), "wheelchair": ("wheelchair", 0.5)}
SCOOTER_MIN_SPEED = 2.0
GRID = (96, 54)  # клетки тепловой карты по ширине и высоте кадра
STOP_MIN_S = 5.0  # остановка — стоял на месте хотя бы столько
STOP_RADIUS_H = 0.35  # «на месте» — в пределах этой доли роста человека (если камера не откалибрована)
# с калибровкой — в метрах на земле: в пикселях человек вдали, идущий к камере или от неё, почти не смещается
# относительно своего роста и засчитывался как стоящий (замечание человека 05.12: остановок вдали слишком много)
STOP_RADIUS_M = 0.75
AUTO_ZONES = 6  # сколько зон предложить автоматически, если для камеры их не нарисовали
BOUNDARY_H = 0.07  # конец трека, где человек мельче этого, — уход вдаль, а не обрыв
# Зона учёта: человека считаем, только если хоть раз видели его не мелким. Обрывки треков вдали,
# где детектор видит плохо (эксперимент 003), иначе раздувают счёт: один человек — несколько обрывков.
FAR_H = 0.06  # доля высоты кадра
PATHS_PER_BIN = 500


@dataclass
class Run:
    dir: Path
    wall0: datetime  # реальное время нулевой секунды файла
    observed: tuple[datetime, datetime]
    fps: float
    frame_size: tuple[int, int]
    tracks: list[dict]
    classified: dict[int, dict[str, float]] | None = None  # трек → уверенность второго этапа; None — не считали


def load_runs(run_dirs: list[Path]) -> list[Run]:
    runs = []
    for d in run_dirs:
        sf = d / "summary.json"
        if not sf.exists():
            continue
        s = json.loads(sf.read_text(encoding="utf-8"))
        wall0 = datetime.fromisoformat(s["start_wall"]) if s.get("start_wall") else datetime(2000, 1, 1)
        start = wall0 + timedelta(seconds=s.get("start_s", 0.0))
        tracks = [json.loads(line) for line in (d / "tracks.jsonl").read_text(encoding="utf-8").splitlines() if line]
        cf = d / "classify.jsonl"
        classified = {r["track_id"]: r["scores"] for r in map(json.loads, cf.read_text(encoding="utf-8").splitlines())} \
            if cf.exists() else None
        runs.append(Run(d, wall0, (start, start + timedelta(seconds=s["video_seconds"])), s["fps"],
                        tuple(s["frame_size"]), tracks, classified))
    return sorted(runs, key=lambda r: r.observed[0])


def bin_size(observed_s: float, span_s: float) -> int:
    """Шаг гистограммы по времени: минута для коротких записей, час — для суток."""
    if span_s <= 40 * 60:
        return 60
    if span_s <= 4 * 3600:
        return 600
    return 3600


def find_stops(path: list[list[float]], aspect: float = 16 / 9, cal=None) -> list[tuple[float, float, float, float]]:
    """Остановки в пути [[t, x, y, h], …] (доли кадра, x и y — ступни): (t начала, x, y, длительность).

    Остановка — отрезок не короче STOP_MIN_S, все точки которого лежат в круге вокруг их среднего:
    с калибровкой — радиусом STOP_RADIUS_M метров на земле, без неё — STOP_RADIUS_H роста человека в кадре.
    """
    if cal is not None:
        gx, gz = cal.ground([p[1] for p in path], [p[2] for p in path])
        pts, radius_of = np.column_stack([gx, gz]), (lambda seg: STOP_RADIUS_M)
    else:
        pts = np.array([[p[1] * aspect, p[2]] for p in path])
        radius_of = lambda seg: STOP_RADIUS_H * float(np.median([p[3] for p in seg]))  # noqa: E731
    stops = []
    i, n = 0, len(path)
    while i < n:
        j = i
        while j + 1 < n:
            seg = pts[i:j + 2]
            if np.max(np.hypot(*(seg - seg.mean(axis=0)).T)) > radius_of(path[i:j + 2]):
                break
            j += 1
        dur = path[j][0] - path[i][0]
        if dur >= STOP_MIN_S:
            seg = path[i:j + 1]
            stops.append((path[i][0], float(np.mean([p[1] for p in seg])), float(np.mean([p[2] for p in seg])), dur))
            i = j + 1
        else:
            i += 1
    return stops


def cell_areas(cal, grid: tuple[int, int], horizon_margin: float = 0.03) -> list[float | None]:
    """Площадь каждой клетки сетки на земле, м² (для плотности «на квадратный метр»); выше горизонта — None."""
    gx, gy = grid
    xs, ys = np.meshgrid(np.arange(gx + 1) / gx, np.arange(gy + 1) / gy)
    X, Z = cal.ground(xs, ys)
    horizon = 0.5 - cal.F * math.tan(cal.theta) if hasattr(cal, "F") else 0.0
    out = []
    for j in range(gy):
        for i in range(gx):
            if j / gy < horizon + horizon_margin:
                out.append(None)
                continue
            quad = [(X[j, i], Z[j, i]), (X[j, i + 1], Z[j, i + 1]), (X[j + 1, i + 1], Z[j + 1, i + 1]), (X[j + 1, i], Z[j + 1, i])]
            a = 0.5 * abs(sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(quad, quad[1:] + quad[:1])))
            out.append(round(float(a), 3))
    return out


def kmeans(points: np.ndarray, k: int, seed: int = 0, iters: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """Простой k-means с инициализацией k-means++; возвращает центры и метки."""
    rng = np.random.default_rng(seed)
    k = min(k, len(points))
    centers = [points[rng.integers(len(points))]]
    for _ in range(1, k):
        d = np.min(((points[:, None] - np.array(centers)[None]) ** 2).sum(-1), 1)
        centers.append(points[rng.choice(len(points), p=d / d.sum())] if d.sum() > 0 else points[rng.integers(len(points))])
    centers = np.array(centers)
    for _ in range(iters):
        labels = ((points[:, None] - centers[None]) ** 2).sum(-1).argmin(1)
        new = np.array([points[labels == c].mean(0) if (labels == c).any() else centers[c] for c in range(k)])
        if np.allclose(new, centers):
            break
        centers = new
    return centers, labels


def in_polygon(x: float, y: float, poly: list[list[float]]) -> bool:
    """Точка внутри многоугольника (лучом)."""
    inside = False
    for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1]):
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


def is_boundary(e: dict) -> bool:
    """Конец трека у края кадра или вдали — человек вошёл в кадр или вышел из него."""
    return bool(e["at_edge"]) or e["h"] < BOUNDARY_H


class Zones:
    """Зоны входа и выхода камеры. Нарисованные (camera.json, "zones") или предложенные по концам треков.

    Конец трека относится к зоне, если лежит в её многоугольнике; у нарисованных зон конец у края
    кадра вне всех зон — зона «другие края». Конец посреди кадра вне зон — обрыв (-1). Без разметки
    уходом вдаль считается и конец, где человек мельче BOUNDARY_H.
    """

    def __init__(self, drawn: list[dict], ends: list[dict]):
        self.drawn = bool(drawn)
        if drawn:
            self.zones = [{"id": z["id"], "name": z["name"], "kind": z.get("kind", "edge"), "polygon": z["polygon"]}
                          for z in drawn]
            self.zones.append({"id": "X", "name": "другие края кадра", "kind": "edge", "polygon": None})
            self.centers = None
        else:  # предложение: группы концов треков у края кадра и вдали; концы посреди кадра не участвуют
            pts = np.array([[e["x"], e["y"]] for e in ends if is_boundary(e)])
            self.centers = kmeans(pts, AUTO_ZONES)[0] if len(pts) >= AUTO_ZONES else np.zeros((0, 2))
            self.zones = [{"id": chr(65 + i), "name": f"зона {chr(65 + i)}", "kind": "edge", "polygon": None}
                          for i in range(len(self.centers))]
        # окрестность входа: прямоугольник зоны, расширенный на половину размера, — «прошёл мимо двери»
        self.near = []
        for i, z in enumerate(self.zones):
            if z["kind"] == "door" and z["polygon"]:
                xs, ys = [p[0] for p in z["polygon"]], [p[1] for p in z["polygon"]]
                bw, bh = max(xs) - min(xs), max(ys) - min(ys)
                self.near.append((i, min(xs) - bw / 2, max(xs) + bw / 2, min(ys) - bh / 2, max(ys) + bh / 2))

    def doors_passed(self, path: list[list[float]]) -> int:
        """Битовая маска входов, мимо которых прошёл трек (точка пути в окрестности входа)."""
        mask = 0
        for i, x0, x1, y0, y1 in self.near:
            if any(x0 <= p[1] <= x1 and y0 <= p[2] <= y1 for p in path):
                mask |= 1 << i
        return mask

    def classify(self, e: dict) -> int:
        if self.drawn:
            # ступни у края кадра лежат ровно на 0 или 1 — на границе многоугольника; сдвигаем внутрь кадра
            x, y = min(max(e["x"], 1e-4), 1 - 1e-4), min(max(e["y"], 1e-4), 1 - 1e-4)
            for i, z in enumerate(self.zones[:-1]):
                if in_polygon(x, y, z["polygon"]):
                    return i
            # даль задают сами нарисованные зоны; мелкий человек вне них — чаще обрыв за деревом, чем уход вдаль
            return len(self.zones) - 1 if e["at_edge"] else -1
        if not is_boundary(e) or not len(self.centers):
            return -1
        return int(((self.centers - np.array([e["x"], e["y"]])) ** 2).sum(1).argmin())


SCENE_CLASSES = ("other", "road", "walkable", "building", "door", "vegetation", "vehicle")  # как в эксперименте 002
ROAD = 1
ROAD_SHARE = 0.3  # «шёл по проезжей части» — хотя бы такая доля точек пути на дороге


def road_mask(scene: np.ndarray, erode_px: int = 8) -> np.ndarray:
    """Проезжая часть, суженная от края: человек у бордюра не должен считаться идущим по дороге."""
    import cv2

    road = (scene == ROAD).astype(np.uint8)
    return cv2.erode(road, np.ones((2 * erode_px + 1, 2 * erode_px + 1), np.uint8)).astype(bool)


ROAD_MIN_H = 0.08  # проезжую часть смотрим только у людей крупнее: вдали карта сцены заходит дорогой на тротуар (замер на m20)


def road_share(path: list[list[float]], road: np.ndarray | None) -> float | None:
    """Доля точек пути на проезжей части — только там, где человек не мелкий (вдали карта сцены ненадёжна)."""
    if road is None:
        return None
    h, w = road.shape
    on = [road[min(int(y * h), h - 1), min(int(x * w), w - 1)] for _, x, y, ph in path if ph >= ROAD_MIN_H]
    return float(np.mean(on)) if on else 0.0


def road_axis(road: np.ndarray, cal=None, aspect: float = 16 / 9) -> np.ndarray | None:
    """Направление проезжей части (единичный вектор на земле или в кадре) — главная ось пикселей дороги
    в ближней половине кадра (вдали карта сцены ненадёжна)."""
    h, w = road.shape
    ys, xs = np.nonzero(road[h // 3:: 4, :: 4])
    if len(xs) < 50:
        return None
    x, y = xs * 4 / w, (ys * 4 + h // 3) / h
    if cal is not None:
        X, Z = cal.ground(x, y)
        pts = np.stack([X, Z], 1)
    else:
        pts = np.stack([x * aspect, y], 1)
    pts = pts - pts.mean(0)
    _, _, vt = np.linalg.svd(pts, full_matrices=False)
    return vt[0]


def road_crossing(path: list[list[float]], road: np.ndarray | None, axis: np.ndarray | None, cal=None,
                  aspect: float = 16 / 9, speed: float | None = None) -> tuple[int, float, float] | None:
    """Что человек делал на проезжей части: 1 — переходил (поперёк оси дороги), 2 — шёл вдоль, 0 — ни то ни другое
    (у бордюра, коротко); и середина этого участка (доли кадра). None — на дороге не был или нет карты сцены.
    «Вдоль» — только со скоростью шага (≤ 2 м/с): быстрее — это нераспознанные велосипеды и мопеды. На странице
    «вдоль» не показываем: на Бухаресте это в основном люди на тротуаре за столбиками, куда заходит карта сцены."""
    if road is None or axis is None:
        return None
    h, w = road.shape
    on = [p for p in path if p[3] >= ROAD_MIN_H and road[min(int(p[2] * h), h - 1), min(int(p[1] * w), w - 1)]]
    if len(on) < 3:
        return None
    a, b = on[0], on[-1]
    if cal is not None:
        (x0, x1), (z0, z1) = cal.ground([a[1], b[1]], [a[2], b[2]])
        d, along_min, across_min = np.array([x1 - x0, z1 - z0]), 5.0, 3.0  # метры
    else:
        d = np.array([(b[1] - a[1]) * aspect, b[2] - a[2]]) / max(a[3], 1e-3) * 1.7  # в ростах ≈ метры
        along_min, across_min = 5.0, 3.0
    along, across = abs(float(d @ axis)), abs(float(d[0] * axis[1] - d[1] * axis[0]))
    mid = on[len(on) // 2]
    if across >= across_min and across > along:
        return 1, mid[1], mid[2]
    if along >= along_min and along > 2 * across and (speed is None or speed <= 2.0):
        return 2, mid[1], mid[2]
    return 0, mid[1], mid[2]


def _round(v: float | None, nd: int = 2) -> float | None:
    return None if v is None else round(v, nd)


def aggregate(run_dirs: list[Path], name: str = "", scene_path: Path | None = None,
              zones: list[dict] | None = None, calibration: dict | None = None) -> dict:
    scene = None
    if scene_path is not None and scene_path.exists():
        import cv2

        scene = cv2.imread(str(scene_path), cv2.IMREAD_UNCHANGED)
    road = road_mask(scene) if scene is not None else None
    cal = None
    if calibration is not None:  # автокалибровка по пешеходам (эксперимент 010): скорость в м/с
        from flow.calibration import Calibration, track_speed

        c = calibration["calibration"]
        cal = Calibration(c["aspect"], c["F"], c["theta"], c["C"], c["person_m"])
        speed_min_h = calibration.get("check", {}).get("segments_min_h", 0.1)
    runs = load_runs(run_dirs)
    if not runs:
        raise ValueError("нет прогонов с summary.json")
    axis = road_axis(road, cal, runs[0].frame_size[0] / runs[0].frame_size[1]) if road is not None else None
    crossings = []  # где переходят проезжую часть: [x, y, бин]
    t0 = min(r.observed[0] for r in runs)
    t1 = max(r.observed[1] for r in runs)
    observed_s = sum((r.observed[1] - r.observed[0]).total_seconds() for r in runs)
    step = bin_size(observed_s, (t1 - t0).total_seconds())
    first_bin = datetime.fromtimestamp(t0.timestamp() // step * step)
    n_bins = int((t1 - first_bin).total_seconds() // step) + 1
    starts = [first_bin + timedelta(seconds=step * i) for i in range(n_bins)]

    bins = [{"start": s.isoformat(), "label": s.strftime("%H:%M"), "observed_s": 0.0,
             "counts": {m: 0 for m in MODES}, "dir": {"down": 0, "up": 0}, "tags": {t: 0 for t in TAGS},
             "durations": [], "stops": 0, "far_fragments": 0} for s in starts]
    for r in runs:  # сколько секунд каждого интервала реально наблюдали
        for b, s in zip(bins, starts):
            e = s + timedelta(seconds=step)
            overlap = (min(e, r.observed[1]) - max(s, r.observed[0])).total_seconds()
            b["observed_s"] += max(0.0, overlap)

    gx, gy = GRID
    heat = [dict() for _ in range(n_bins)]  # bin → {"mode:cell": секунды}
    stops, paths = [], [[] for _ in range(n_bins)]
    zs = Zones(zones or [], [e for r in runs for tr in r.tracks if max(p[3] for p in tr["path"]) >= FAR_H
                             for e in (tr["appear"], tr["disappear"])])
    # по учтённому треку: [бин, вид, x0, y0, x1, y1, длительность, доля на дороге, признаки-биты, зона0, зона1,
    # входы рядом — биты, скорость м/с и размер группы (если камера откалибрована),
    # на проезжей части: 1 — переходил, 2 — шёл вдоль, 0 — у бордюра (если есть карта сцены)]
    compact = []
    for r in runs:
        dt = 1.0 / r.fps
        group = {}  # трек → размер группы, с которой он идёт (эксперимент 011); нужны метры
        if cal is not None:
            from flow.groups import find_groups

            walking = [tr for tr in r.tracks if tr.get("mode", "walking") == "walking"
                       and max(p[3] for p in tr["path"]) >= FAR_H]
            group = find_groups(walking, cal, fps=r.fps)[1]
        for tr in r.tracks:
            wall = r.wall0 + timedelta(seconds=tr["t_start"])
            bi = int((wall - first_bin).total_seconds() // step)
            if not 0 <= bi < n_bins:
                continue
            b = bins[bi]
            if max(p[3] for p in tr["path"]) < FAR_H:
                b["far_fragments"] += 1
                continue
            mode = tr.get("mode", "walking")
            mi = MODES.index(mode) if mode in MODES else 0
            b["counts"][MODES[mi]] += 1
            speed = None if cal is None or mi != 0 else _round(track_speed(tr["path"], cal, speed_min_h))
            tags = list(tr.get("tags", []))
            if r.classified is not None and mi == 0:
                sc = r.classified.get(tr.get("track_id"), {})
                for tag, (cls, thr) in CLASSIFY_TAGS.items():
                    if sc.get(cls, 0.0) >= thr and (tag != "scooter" or (speed or 0.0) >= SCOOTER_MIN_SPEED):
                        tags.append(tag)
            for tag in tags:
                if tag in b["tags"]:
                    b["tags"][tag] += 1
            a, d = tr["appear"], tr["disappear"]
            if mi == 0:
                b["durations"].append(tr["duration_s"])
                b["dir"]["down" if d["y"] > a["y"] else "up"] += 1
            rs = road_share(tr["path"], road)
            rc = road_crossing(tr["path"], road, axis, cal, r.frame_size[0] / r.frame_size[1], speed) if mi == 0 else None
            if rc is not None and rc[0] == 1:
                crossings.append([round(rc[1], 4), round(rc[2], 4), bi])
            mask = sum(1 << k for k, tag in enumerate(TAGS) if tag in tags)
            compact.append([bi, mi, round(a["x"], 4), round(a["y"], 4), round(d["x"], 4), round(d["y"], 4),
                            round(tr["duration_s"], 1), None if rs is None else round(rs, 2), mask,
                            zs.classify(a), zs.classify(d), zs.doors_passed(tr["path"]),
                            speed,
                            group.get(tr.get("track_id")) if mi == 0 else None,
                            None if rc is None else rc[0]])
            for _, x, y, _h in tr["path"]:
                cell = min(int(y * gy), gy - 1) * gx + min(int(x * gx), gx - 1)
                key = f"{mi}:{cell}"
                heat[bi][key] = heat[bi].get(key, 0.0) + dt
            if mi == 0:
                for ts, x, y, dur in find_stops(tr["path"], r.frame_size[0] / r.frame_size[1], cal):
                    stops.append([round(x, 4), round(y, 4), round(dur, 1), bi])
                    b["stops"] += 1
            paths[bi].append([mi, [round(v, 3) for p in tr["path"][::3] + tr["path"][-1:] for v in (p[1], p[2])],
                              zs.classify(a), zs.classify(d)])

    rng = np.random.default_rng(0)
    for i, ps in enumerate(paths):
        if len(ps) > PATHS_PER_BIN:
            paths[i] = [ps[j] for j in sorted(rng.choice(len(ps), PATHS_PER_BIN, replace=False))]

    # зоны: где люди входят в кадр и выходят из него; потоки — только между зонами
    for i, z in enumerate(zs.zones):
        a_pts = [(c[2], c[3]) for c in compact if c[9] == i]
        d_pts = [(c[4], c[5]) for c in compact if c[10] == i]
        if z["polygon"]:  # подпись — в центре многоугольника, прижатом к кадру
            cx, cy = np.mean(z["polygon"], 0)
        elif a_pts or d_pts:
            cx, cy = np.mean(a_pts + d_pts, 0)
        else:
            cx, cy = (zs.centers[i] if zs.centers is not None and i < len(zs.centers) else (0.5, 0.5))
        z.update(x=round(float(np.clip(cx, 0.02, 0.98)), 4), y=round(float(np.clip(cy, 0.03, 0.97)), 4),
                 appear=len(a_pts), disappear=len(d_pts))
    counts = np.zeros((len(zs.zones), len(zs.zones)), int)
    for c in compact:
        if c[9] >= 0 and c[10] >= 0:
            counts[c[9], c[10]] += 1
    od = sorted(([int(i), int(j), int(counts[i, j])] for i, j in zip(*np.nonzero(counts))), key=lambda x: -x[2])
    breaks = {"appear": sum(c[9] < 0 for c in compact), "disappear": sum(c[10] < 0 for c in compact),
              "complete": sum(c[9] >= 0 and c[10] >= 0 for c in compact)}

    for b in bins:
        durs = b.pop("durations")
        b["median_duration_s"] = round(float(np.median(durs)), 1) if durs else None
        hours = b["observed_s"] / 3600
        b["per_hour"] = {m: round(b["counts"][m] / hours, 1) if hours > 0 else None for m in MODES}

    total = {m: sum(b["counts"][m] for b in bins) for m in MODES}
    return {
        "camera": {"name": name or runs[0].dir.parent.name, "frame_size": list(runs[0].frame_size)},
        "period": {"start": t0.isoformat(), "end": t1.isoformat(), "observed_s": round(observed_s), "bin_s": step,
                   "runs": len(runs)},
        "totals": {**total, "stops": len(stops), "tags": {t: sum(b["tags"][t] for b in bins) for t in TAGS},
                   "far_fragments": sum(b["far_fragments"] for b in bins), **breaks},
        "far_h": FAR_H,
        "bins": bins,
        "tags_order": list(TAGS),
        "road_crossings": crossings,
        "classified_runs": sum(r.classified is not None for r in runs),
        "modes": list(MODES),
        "tracks": compact,  # поля: бин, вид, x0, y0, x1, y1, длительность, доля на дороге, признаки, зона0, зона1 (-1 — обрыв), входы рядом, скорость м/с, размер группы, на дороге (1 переход, 2 вдоль)
        "scene": scene is not None,
        "grid": list(GRID),
        "cell_m2": cell_areas(cal, GRID) if cal is not None else None,
        "heat": [[[int(k.split(":")[0]), int(k.split(":")[1]), round(v, 1)] for k, v in h.items()] for h in heat],
        "zones": zs.zones,
        "zones_drawn": zs.drawn,
        "od": od,
        "stops": stops,
        "paths": paths,
    }
