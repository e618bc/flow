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


def test_small_far_person_gets_shorter_stitch_window():
    """Мелкого человека вдали (рамка ниже small_h кадра) сшиваем только через короткие разрывы."""
    from flow.detection import Detections
    from flow.tracking import PersonTracker, StitchConfig, TrackerConfig

    def walk(st, gap_s, h):
        tr = PersonTracker(1920, 1080, TrackerConfig(fps=5), st)
        done = []
        for k in range(60):
            t = k / 5
            if 4.0 <= t < 4.0 + gap_s:
                done += tr.update(t, Detections.empty())
                continue
            x = 600 + 6 * h / 100 * k
            box = [[x, 500 - h, x + 0.4 * h, 500]]
            import numpy as np
            done += tr.update(t, Detections(np.array(box, np.float32), np.array([0.9], np.float32), np.array([0], np.int32)))
        return done + tr.flush()

    st = StitchConfig(max_gap_s=6.0, small_h=0.08, small_max_gap_s=2.0)
    assert len(walk(st, 3.0, h=200)) == 1  # крупный: разрыв 3 с сшит
    assert len(walk(st, 3.0, h=60)) == 2  # мелкий: 3 с больше его предела 2 с — не сшиваем
    assert len(walk(st, 1.0, h=60)) == 1


# --- сшивание v2 (эксперимент 008) ---

V2 = StitchConfig(defer_s=1.0, symmetric=True, direction_veto=True, ratio_margin=0.1, no_stand_to_walk=True)


def run_cfg(scenario, st: StitchConfig) -> list:
    tracker = PersonTracker(W, H, TrackerConfig(fps=FPS), st)
    done = []
    for i, boxes in enumerate(scenario):
        done += tracker.update(i / FPS, frame_dets(boxes))
    return done + tracker.flush()


def test_v2_stitches_the_same_gap():
    path = walk(400, 700, 12, 0, 50)
    person = {i: b for i, b in path.items() if not 20 <= i < 35}
    tracks = run_cfg(compose(60, person), V2)
    assert len(tracks) == 1 and len(tracks[0].stitch_gaps) == 1


def test_v2_prefers_piece_that_continues_motion_over_earlier_one():
    """Двое появились после пропажи: раньше — идущий навстречу, чуть позже — продолжение ушедшего.
    Прежнее сшивание жадно отдаёт трек первому; отложенное — тому, кто продолжает движение."""
    walker = walk(400, 700, 12, 0, 20)  # идёт вправо, пропадает около x = 630
    hidden_to = 30
    cont = {i: box(400 + 12 * i, 700) for i in range(hidden_to + 2, 55)}  # продолжение, появилось на 2 кадра позже
    opposite = {i: box(400 + 12 * hidden_to + 30 - 12 * (i - hidden_to), 700) for i in range(hidden_to, 55)}  # навстречу
    tracks = run_cfg(compose(60, walker, cont, opposite), V2)
    whole = min(tracks, key=lambda t: t.first.t)
    assert whole.last.foot[0] > 400 + 12 * 50  # ушедший продолжен своим куском, а не встречным


def test_v2_standing_person_is_not_continued_by_walker():
    stand = {i: box(800, 700) for i in range(25)}  # стоит 5 с, потом пропал (заслонили)
    # через 3 с (дольше памяти трекера) рядом появился и сразу быстро идёт другой
    walker = {i: box(820 + 25 * (i - 40), 700) for i in range(40, 60)}
    assert len(run_cfg(compose(65, stand, walker), V2)) == 2
    # без правила «стоявший не продолжается идущим» сшивание склеило бы их
    assert len(run_cfg(compose(65, stand, walker), StitchConfig(defer_s=1.0, symmetric=True))) == 1


def test_perspective_fit():
    from flow.tracking import Perspective, Track, TrackPoint

    persp = Perspective(1080)
    for k in range(60):  # люди на разных строках: рост = 0,14·y + 0,04 (доли кадра)
        y = 0.3 + 0.01 * k
        h = (0.14 * y + 0.04) * 1080
        tr = Track(k, [TrackPoint(i * 0.2, 500, y * 1080 - h, 540, y * 1080, 0.9) for i in range(12)])
        persp.add(tr, 1920)
    assert persp.coef is not None and abs(persp.coef[0] - 0.14) < 0.01
    assert abs(persp.expected(0.5 * 1080) - (0.14 * 0.5 + 0.04) * 1080) < 2


def test_learn_occlusion_finds_tree():
    from flow.tracking import OCCLUSION_GRID, learn_occlusion

    tracks = []
    for k in range(5):  # пятеро пропали у дерева в (0,5; 0,5) и через 2 с появились за ним
        t0 = 20.0 * k
        tracks.append({"t_start": t0, "t_end": t0 + 5, "appear": {"x": 0.1, "y": 0.5, "h": 0.2, "at_edge": True},
                       "disappear": {"x": 0.48, "y": 0.5, "h": 0.2, "at_edge": False},
                       "path": [[t0, 0.1, 0.5, 0.2], [t0 + 5, 0.48, 0.5, 0.2]]})
        tracks.append({"t_start": t0 + 7, "t_end": t0 + 12, "appear": {"x": 0.53, "y": 0.5, "h": 0.2, "at_edge": False},
                       "disappear": {"x": 0.99, "y": 0.5, "h": 0.2, "at_edge": True},
                       "path": [[t0 + 7, 0.53, 0.5, 0.2], [t0 + 7.2, 0.54, 0.5, 0.2]]})
    cells = learn_occlusion(tracks)
    gx, gy = OCCLUSION_GRID
    assert int(0.5 * gy) * gx + int(0.505 * gx) in cells
    assert 0 not in cells


STAND = StitchConfig(stand_max_gap_s=10.0)


def test_standing_person_lost_for_8s_is_found_at_same_place():
    stand = {i: box(800, 700) for i in range(25)}  # стоит 5 с
    back = {i: box(805, 700) for i in range(65, 90)}  # детектор потерял на 8 с, человек на том же месте
    assert len(run_cfg(compose(95, stand, back), StitchConfig())) == 2  # прежнее сшивание: до 6 с
    tracks = run_cfg(compose(95, stand, back), STAND)
    assert len(tracks) == 1 and 7.5 < tracks[0].stitch_gaps[0] < 8.5


def test_long_gap_only_for_the_same_place():
    stand = {i: box(800, 700) for i in range(25)}
    other = {i: box(900, 700) for i in range(65, 90)}  # через 8 с, но на 100 px (почти роста) в стороне
    assert len(run_cfg(compose(95, stand, other), STAND)) == 2


def test_walker_does_not_get_long_gap():
    path = walk(400, 700, 12, 0, 20)  # шёл, пропал
    back = {i: box(400 + 12 * 19, 700) for i in range(60, 80)}  # через 8 с на месте пропажи
    assert len(run_cfg(compose(85, path, back), STAND)) == 2
