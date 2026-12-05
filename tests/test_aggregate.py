"""Агрегаты: остановки, ворота, интенсивность на час наблюдения."""

import json
import math

import numpy as np

from flow.aggregate import aggregate, find_stops, kmeans


def test_stop_found_only_where_person_stands():
    walk = [[t / 5, 0.1 + 0.02 * t, 0.5, 0.2] for t in range(20)]  # идёт
    stand = [[4 + t / 5, 0.5 + 0.002 * (t % 2), 0.5, 0.2] for t in range(40)]  # стоит 8 с
    stops = find_stops(walk + stand)
    assert len(stops) == 1
    t, x, y, dur = stops[0]
    assert dur >= 7.0 and abs(x - 0.5) < 0.02
    assert find_stops(walk) == []


def test_kmeans_separates_two_clusters():
    pts = np.array([[0, 0]] * 10 + [[1, 1]] * 10, float) + np.random.default_rng(0).normal(0, 0.01, (20, 2))
    centers, labels = kmeans(pts, 2)
    assert len(set(labels[:10])) == 1 and len(set(labels[10:])) == 1 and labels[0] != labels[-1]


def test_rates_are_per_observed_hour(tmp_path):
    run = tmp_path / "h15"
    run.mkdir()
    (run / "summary.json").write_text(json.dumps({"start_wall": "2026-12-04T15:00:00", "start_s": 0.0,
                                                  "video_seconds": 600.0, "fps": 5.0, "frame_size": [1920, 1080]}))
    track = {"t_start": 10.0, "t_end": 20.0, "duration_s": 10.0, "mode": "walking", "tags": ["dog"],
             "appear": {"x": 0.0, "y": 0.5, "at_edge": True}, "disappear": {"x": 1.0, "y": 0.6, "at_edge": True},
             "path": [[10 + k, k / 10, 0.5, 0.2] for k in range(11)]}
    (run / "tracks.jsonl").write_text("\n".join(json.dumps(track) for _ in range(5)))
    agg = aggregate([run])
    total_walking = sum(b["counts"]["walking"] for b in agg["bins"])
    assert total_walking == 5 and agg["totals"]["tags"]["dog"] == 5
    b = next(b for b in agg["bins"] if b["counts"]["walking"])
    # 5 человек за наблюдаемые минуты бина — в пересчёте на час
    assert b["per_hour"]["walking"] == round(5 / (b["observed_s"] / 3600), 1)


def test_zones_drawn_and_breaks():
    """Конец трека в нарисованной зоне — вход/выход; у края вне зон — «другие края»; посреди кадра — обрыв."""
    from flow.aggregate import Zones

    door = {"id": "C", "name": "дверь", "polygon": [[0.4, 0.3], [0.5, 0.3], [0.5, 0.4], [0.4, 0.4]]}
    zs = Zones([door], [])
    mid = {"x": 0.6, "y": 0.6, "h": 0.2, "at_edge": False}
    assert zs.classify({"x": 0.45, "y": 0.35, "h": 0.2, "at_edge": False}) == 0
    assert zs.classify({"x": 0.99, "y": 0.6, "h": 0.2, "at_edge": True}) == 1  # другие края кадра
    assert zs.classify({"x": 0.3, "y": 0.1, "h": 0.05, "at_edge": False}) == -1  # мелкий вне зон — обрыв за деревом
    assert zs.classify(mid) == -1
    corner = {"id": "F", "name": "угол", "polygon": [[0.9, 0.9], [1.0, 0.9], [1.0, 1.0], [0.9, 1.0]]}
    assert Zones([corner], []).classify({"x": 1.0, "y": 1.0, "h": 0.2, "at_edge": True}) == 0  # ровно на краю кадра


def test_auto_zones_ignore_mid_frame_ends():
    """Без разметки зоны ищутся только по концам у края кадра и вдали; обрывы посреди кадра их не сдвигают."""
    from flow.aggregate import Zones

    edge = [{"x": 0.0, "y": 0.5 + 0.01 * k, "h": 0.2, "at_edge": True} for k in range(20)]
    breaks = [{"x": 0.5, "y": 0.5, "h": 0.2, "at_edge": False} for _ in range(50)]
    zs = Zones([], edge + breaks)
    assert all(abs(c[0] - 0.5) > 0.2 or abs(c[1] - 0.5) > 0.2 for c in zs.centers)
    assert zs.classify(breaks[0]) == -1 and zs.classify(edge[0]) >= 0


def _image_point(cal, X: float, Z: float) -> tuple[float, float]:
    """Точка на земле (м) → доли кадра (обратное к Calibration.ground)."""
    ct, st = math.cos(cal.theta), math.sin(cal.theta)
    v = cal.F * (cal.C * ct - Z * st) / (Z * ct + cal.C * st)
    u = X * (v * ct + cal.F * st) / cal.C
    return u / cal.aspect + 0.5, v + 0.5


def test_far_walker_is_not_a_stop_in_metres():
    """Вдали человек, идущий к камере, почти не смещается в кадре — по пикселям он «стоит», по метрам — нет."""
    from flow.calibration import Calibration

    cal = Calibration(16 / 9, 1.058, 0.2618, 3.6)
    walker = []
    for k in range(40):  # 8 с, 1,2 м/с от камеры на 30–40 м
        x, y = _image_point(cal, 0.0, 30 + 1.2 * k / 5)
        walker.append([k / 5, x, y, float(cal.height(y))])
    assert find_stops(walker) != []  # старое правило в пикселях ошибается
    assert find_stops(walker, cal=cal) == []
    stander = []
    for k in range(40):  # стоит на 8 м, переминается на 10 см
        x, y = _image_point(cal, 0.1 * (k % 2), 8.0)
        stander.append([k / 5, x, y, float(cal.height(y))])
    assert len(find_stops(stander, cal=cal)) == 1


def test_cell_areas_grow_with_distance():
    from flow.aggregate import cell_areas
    from flow.calibration import Calibration

    areas = cell_areas(Calibration(16 / 9, 1.058, 0.2618, 3.6), (16, 9))
    near, far = areas[8 * 16 + 8], areas[4 * 16 + 8]
    assert near is not None and far is not None and far > 3 * near
    assert areas[0] is None  # верх кадра — выше горизонта
