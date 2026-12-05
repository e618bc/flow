"""Интерполяция рамок между кадрами анализа для плавного видео."""

from flow.render import box_at
from flow.tracking import Track, TrackPoint


def test_box_between_analysis_frames_is_interpolated():
    tr = Track(1, [TrackPoint(0.0, 0, 0, 10, 20, 0.9), TrackPoint(0.2, 10, 0, 20, 20, 0.9)])
    p = box_at(tr, 0.1, max_dt=0.3)
    assert p is not None and abs(p.x1 - 5) < 1e-6 and abs(p.x2 - 15) < 1e-6


def test_no_box_across_a_gap_or_before_start():
    tr = Track(1, [TrackPoint(0.0, 0, 0, 10, 20, 0.9), TrackPoint(2.0, 10, 0, 20, 20, 0.9)])
    assert box_at(tr, 1.0, max_dt=0.3) is None  # разрыв: человека не видно, не выдумываем
    assert box_at(tr, -0.1, max_dt=0.3) is None
    assert box_at(tr, 2.0, max_dt=0.3).x1 == 10
