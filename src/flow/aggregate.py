"""Агрегаты для города: из треков — числа по времени и месту. Наружу уходят только они.

Что считаем (всё — по интервалам времени, интенсивности — на час наблюдения, чтобы выборка
«10 минут каждого часа» и сплошная запись сравнивались честно):
- поток: сколько людей, велосипедистов, мотоциклистов; направления движения;
- время в кадре (медиана) и остановки — где люди задерживаются;
- точки появления и исчезновения, «ворота» — места, где они скапливаются, и потоки между воротами;
- тепловая карта — где люди проводят время;
- признаки: с собакой, с зонтом, с чемоданом, с рюкзаком или сумкой.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

MODES = ("walking", "bicycle", "motorcycle")
TAGS = ("dog", "umbrella", "suitcase", "backpack", "handbag")
GRID = (96, 54)  # клетки тепловой карты по ширине и высоте кадра
STOP_MIN_S = 5.0  # остановка — стоял на месте хотя бы столько
STOP_RADIUS_H = 0.35  # «на месте» — в пределах этой доли роста человека
N_GATES = 8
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
        runs.append(Run(d, wall0, (start, start + timedelta(seconds=s["video_seconds"])), s["fps"],
                        tuple(s["frame_size"]), tracks))
    return sorted(runs, key=lambda r: r.observed[0])


def bin_size(observed_s: float, span_s: float) -> int:
    """Шаг гистограммы по времени: минута для коротких записей, час — для суток."""
    if span_s <= 40 * 60:
        return 60
    if span_s <= 4 * 3600:
        return 600
    return 3600


def find_stops(path: list[list[float]], aspect: float = 16 / 9) -> list[tuple[float, float, float, float]]:
    """Остановки в пути [[t, x, y, h], …] (доли кадра): (t начала, x, y, длительность).

    Остановка — отрезок не короче STOP_MIN_S, все точки которого лежат в круге радиусом
    STOP_RADIUS_H роста человека вокруг их среднего. `aspect` — ширина кадра / высота.
    """
    stops = []
    i, n = 0, len(path)
    while i < n:
        j = i
        while j + 1 < n:
            seg = path[i:j + 2]
            xs = np.array([p[1] * aspect for p in seg])
            ys = np.array([p[2] for p in seg])
            radius = STOP_RADIUS_H * float(np.median([p[3] for p in seg]))
            if np.max(np.hypot(xs - xs.mean(), ys - ys.mean())) > radius:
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


SCENE_CLASSES = ("other", "road", "walkable", "building", "door", "vegetation", "vehicle")  # как в эксперименте 002
ROAD = 1
ROAD_SHARE = 0.3  # «шёл по проезжей части» — хотя бы такая доля точек пути на дороге


def road_mask(scene: np.ndarray, erode_px: int = 8) -> np.ndarray:
    """Проезжая часть, суженная от края: человек у бордюра не должен считаться идущим по дороге."""
    import cv2

    road = (scene == ROAD).astype(np.uint8)
    return cv2.erode(road, np.ones((2 * erode_px + 1, 2 * erode_px + 1), np.uint8)).astype(bool)


def road_share(path: list[list[float]], road: np.ndarray | None) -> float | None:
    """Доля точек пути на проезжей части — только там, где человек не мелкий (вдали карта сцены ненадёжна)."""
    if road is None:
        return None
    h, w = road.shape
    on = [road[min(int(y * h), h - 1), min(int(x * w), w - 1)] for _, x, y, ph in path if ph >= FAR_H]
    return float(np.mean(on)) if on else 0.0


def aggregate(run_dirs: list[Path], name: str = "", scene_path: Path | None = None) -> dict:
    scene = None
    if scene_path is not None and scene_path.exists():
        import cv2

        scene = cv2.imread(str(scene_path), cv2.IMREAD_UNCHANGED)
    road = road_mask(scene) if scene is not None else None
    runs = load_runs(run_dirs)
    if not runs:
        raise ValueError("нет прогонов с summary.json")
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
    endpoints, stops, paths = [], [], [[] for _ in range(n_bins)]
    walking_ends = []
    compact = []  # по учтённому треку: [бин, вид, x0, y0, x1, y1, длительность, доля на дороге, признаки-биты]
    for r in runs:
        dt = 1.0 / r.fps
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
            for tag in tr.get("tags", []):
                if tag in b["tags"]:
                    b["tags"][tag] += 1
            a, d = tr["appear"], tr["disappear"]
            if mi == 0:
                b["durations"].append(tr["duration_s"])
                b["dir"]["down" if d["y"] > a["y"] else "up"] += 1
                walking_ends.append((a["x"], a["y"], d["x"], d["y"]))
            rs = road_share(tr["path"], road)
            mask = sum(1 << k for k, tag in enumerate(TAGS) if tag in tr.get("tags", []))
            compact.append([bi, mi, round(a["x"], 4), round(a["y"], 4), round(d["x"], 4), round(d["y"], 4),
                            round(tr["duration_s"], 1), None if rs is None else round(rs, 2), mask])
            endpoints.append([round(a["x"], 4), round(a["y"], 4), 0, bi, mi, int(a["at_edge"])])
            endpoints.append([round(d["x"], 4), round(d["y"], 4), 1, bi, mi, int(d["at_edge"])])
            for _, x, y, _h in tr["path"]:
                cell = min(int(y * gy), gy - 1) * gx + min(int(x * gx), gx - 1)
                key = f"{mi}:{cell}"
                heat[bi][key] = heat[bi].get(key, 0.0) + dt
            if mi == 0:
                for ts, x, y, dur in find_stops(tr["path"], r.frame_size[0] / r.frame_size[1]):
                    stops.append([round(x, 4), round(y, 4), round(dur, 1), bi])
                    b["stops"] += 1
            paths[bi].append([mi, [round(v, 3) for p in tr["path"][::3] + tr["path"][-1:] for v in (p[1], p[2])]])

    rng = np.random.default_rng(0)
    for i, ps in enumerate(paths):
        if len(ps) > PATHS_PER_BIN:
            paths[i] = [ps[j] for j in sorted(rng.choice(len(ps), PATHS_PER_BIN, replace=False))]

    # ворота: где скапливаются точки появления и исчезновения пешеходов; потоки между ними
    gates, od = [], []
    if len(walking_ends) >= N_GATES:
        ends = np.array(walking_ends)
        pts = np.concatenate([ends[:, :2], ends[:, 2:]])
        centers, labels = kmeans(pts, N_GATES)
        n = len(ends)
        la, ld = labels[:n], labels[n:]
        for g, (cx, cy) in enumerate(centers):
            gates.append({"id": g, "x": round(float(cx), 4), "y": round(float(cy), 4),
                          "appear": int((la == g).sum()), "disappear": int((ld == g).sum())})
        counts = np.zeros((len(centers), len(centers)), int)
        for i, j in zip(la, ld):
            counts[i, j] += 1
        od = [[int(i), int(j), int(counts[i, j])] for i in range(len(centers)) for j in range(len(centers)) if counts[i, j]]
        od.sort(key=lambda x: -x[2])
        # ворота для каждого учтённого трека (любого вида) — ближайший центр к его началу и концу
        for c in compact:
            for xy in ((c[2], c[3]), (c[4], c[5])):
                c.append(int(((centers - np.array(xy)) ** 2).sum(1).argmin()))
    else:
        for c in compact:
            c += [-1, -1]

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
                   "far_fragments": sum(b["far_fragments"] for b in bins)},
        "far_h": FAR_H,
        "bins": bins,
        "tags_order": list(TAGS),
        "modes": list(MODES),
        "tracks": compact,  # поля: бин, вид, x0, y0, x1, y1, длительность, доля на дороге, признаки, ворота0, ворота1
        "scene": scene is not None,
        "grid": list(GRID),
        "heat": [[[int(k.split(":")[0]), int(k.split(":")[1]), round(v, 1)] for k, v in h.items()] for h in heat],
        "endpoints": endpoints,
        "gates": gates,
        "od": od,
        "stops": stops,
        "paths": paths,
    }
