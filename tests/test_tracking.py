"""Сшивание треков на искусственных данных: человек идёт, пропадает (заслонили), появляется снова."""

import numpy as np

from flow.detection import Detections
from flow.tracking import PersonTracker, StitchConfig, TrackerConfig

FPS = 5.0
W, H = 1920, 1080


def box(x: float, y: float, h: float = 120.0) -> list[float]:
    """Рамка человека с ногами в точке (x, y)."""
    return [x - h * 0.2, y - h, x + h * 0.2, y]


def frame_dets(boxes: list[list[float]]) -> Detections:
    if not boxes:
        return Detections.empty()
    return Detections(np.array(boxes, np.float32), np.full(len(boxes), 0.9, np.float32), np.zeros(len(boxes), np.int32))


def run(scenario: list[list[list[float]]], stitch: bool = True) -> list:
    tracker = PersonTracker(W, H, TrackerConfig(fps=FPS), StitchConfig(enabled=stitch))
    done = []
    for i, boxes in enumerate(scenario):
        done += tracker.update(i / FPS, frame_dets(boxes))
    return done + tracker.flush()


def walk(x0: float, y0: float, vx: float, vy: float, n: int, start: int = 0):
    return {start + i: box(x0 + vx * i, y0 + vy * i) for i in range(n)}


def compose(n_frames: int, *people: dict[int, list[float]]) -> list[list[list[float]]]:
    return [[p[i] for p in people if i in p] for i in range(n_frames)]


def test_gap_longer_than_tracker_buffer_is_stitched():
    # человек идёт 4 с, пропадает на 3 с (трекер держит только 2 с), идёт дальше
    path = walk(400, 700, 12, 0, 50)
    hidden = set(range(20, 35))
    person = {i: b for i, b in path.items() if i not in hidden}
    tracks = run(compose(60, person))
    assert len(tracks) == 1
    assert len(tracks[0].stitch_gaps) == 1
    assert 2.5 < tracks[0].stitch_gaps[0] < 3.5


def test_without_stitching_the_same_gap_splits_person_in_two():
    path = walk(400, 700, 12, 0, 50)
    person = {i: b for i, b in path.items() if not 20 <= i < 35}
    assert len(run(compose(60, person), stitch=False)) == 2


def test_new_person_far_away_is_not_stitched():
    # один ушёл за дерево и не вернулся, другой появился в 600 px от прогноза
    first = walk(400, 700, 12, 0, 20)
    second = walk(1500, 400, -12, 0, 20, start=25)
    assert len(run(compose(50, first, second))) == 2


def test_person_leaving_at_edge_is_not_stitched_to_one_entering_there():
    # ушёл за левый край кадра, через секунду с того же края зашёл другой
    leaving = walk(300, 700, -15, 0, 20)  # к кадру 19 рамка у края
    entering = walk(20, 700, 15, 0, 20, start=25)
    tracks = run(compose(50, leaving, entering))
    assert len(tracks) == 2


def test_different_size_is_not_stitched():
    # на месте пропавшего появился человек втрое меньше — это кто-то вдали, не он
    near = walk(800, 700, 10, 0, 15)
    far = {i: box(800 + 10 * i, 700, h=40) for i in range(20, 35)}
    assert len(run(compose(40, near, far))) == 2


def test_track_is_emitted_only_after_max_gap():
    tracker = PersonTracker(W, H, TrackerConfig(fps=FPS), StitchConfig(max_gap_s=4.0))
    person = walk(400, 700, 12, 0, 10)
    emitted_at = None
    for i in range(60):
        out = tracker.update(i / FPS, frame_dets([person[i]] if i in person else []))
        if out and emitted_at is None:
            emitted_at = i / FPS
    last_seen = 9 / FPS
    assert emitted_at is not None and 4.0 < emitted_at - last_seen <= 4.0 + 1 / FPS + 1e-6
