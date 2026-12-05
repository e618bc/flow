"""Трекинг людей и сшивание оборванных треков. Всё онлайн: кадр за кадром, задержка ограничена.

Два уровня:
1. Трекер (ByteTrack из пакета trackers) связывает рамки соседних кадров и держит
   потерянного человека `lost_s` секунд.
2. Сшиватель: если трек пропал посреди кадра, а через несколько секунд рядом появился новый,
   продолжающий движение (место, скорость, размер рамки), это один и тот же человек.
   Внешность не сравниваем. Трек считается законченным через `max_gap_s` после последнего
   наблюдения — это и есть задержка выдачи результата.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import supervision as sv
from scipy.optimize import linear_sum_assignment

from flow.detection import Detections


TRACKER_KINDS = ("bytetrack", "bytetrack_biou", "cbiou", "botsort", "ocsort")


@dataclass
class TrackerConfig:
    fps: float = 5.0
    lost_s: float = 2.0  # сколько трекер держит потерянного человека
    activation_conf: float = 0.2
    high_conf: float = 0.3
    min_iou: float = 0.2  # эксперимент 006: при буфере 2 с порог 0,1 чаще отдаёт трек чужой рамке
    min_consecutive: int = 2
    kind: str = "bytetrack"  # какой трекер из пакета trackers, см. TRACKER_KINDS и эксперимент 006


def make_tracker(cfg: TrackerConfig):
    """Трекер из пакета trackers (Apache-2.0) по настройкам."""
    import trackers as tk
    from trackers.utils.state_representations import XCYCWHStateEstimator

    # В пакете trackers буфер задаётся в кадрах при 30 к/с, а не в кадрах нашего потока:
    # lost_s * fps при 5 к/с давало 10 «кадров» = 0,33 с вместо 2 с (найдено в эксперименте 006).
    common = dict(lost_track_buffer=max(1, round(cfg.lost_s * 30)), frame_rate=cfg.fps,
                  minimum_consecutive_frames=cfg.min_consecutive, high_conf_det_threshold=cfg.high_conf)
    if cfg.kind == "bytetrack":
        return tk.ByteTrackTracker(**common, track_activation_threshold=cfg.activation_conf,
                                   minimum_iou_threshold=cfg.min_iou)
    if cfg.kind == "bytetrack_biou":  # расширенные рамки: перекрытие есть и при быстром движении на 5 к/с
        return tk.ByteTrackTracker(**common, track_activation_threshold=cfg.activation_conf,
                                   minimum_iou_threshold=cfg.min_iou,
                                   state_estimator_class=XCYCWHStateEstimator, iou=tk.BIoU(buffer_ratio=0.3))
    if cfg.kind == "cbiou":
        return tk.CBIoUTracker(**common, track_activation_threshold=cfg.activation_conf)
    if cfg.kind == "botsort":  # камера неподвижна: компенсация движения камеры не нужна
        return tk.BoTSORTTracker(**common, track_activation_threshold=cfg.activation_conf, enable_cmc=False)
    if cfg.kind == "ocsort":
        return tk.OCSORTTracker(**common, minimum_iou_threshold=cfg.min_iou)
    raise ValueError(f"неизвестный трекер {cfg.kind!r}; есть: {', '.join(TRACKER_KINDS)}")


@dataclass
class StitchConfig:
    enabled: bool = True
    max_gap_s: float = 6.0  # самый длинный разрыв, который сшиваем; он же задержка выдачи трека
    gate_base: float = 0.5  # допуск на место, в ростах человека
    gate_per_s: float = 0.5  # рост допуска с каждой секундой разрыва, в ростах
    max_log_size_ratio: float = 0.35  # допустимое отличие размера рамки, |ln(h1/h2)|
    max_speed: float = 3.0  # ограничение скорости при прогнозе, ростов в секунду
    velocity_window_s: float = 1.0  # по какому хвосту трека оцениваем скорость
    edge_margin: float = 0.01  # «у края кадра» — ближе этой доли ширины/высоты
    # мелкие люди вдали: детектор их видит хуже, похожих рядом много — сшиваем только короткие разрывы
    small_h: float = 0.08  # «мелкий» — рамка ниже этой доли высоты кадра; 0 — правило выключено
    small_max_gap_s: float = 3.0  # подобрано в эксперименте 003 (tune.py)


@dataclass
class TrackPoint:
    t: float
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float

    @property
    def foot(self) -> tuple[float, float]:
        return (self.x1 + self.x2) / 2, self.y2

    @property
    def h(self) -> float:
        return self.y2 - self.y1


@dataclass
class Track:
    track_id: int
    points: list[TrackPoint] = field(default_factory=list)
    raw_ids: list[int] = field(default_factory=list)
    stitch_gaps: list[float] = field(default_factory=list)  # длительности сшитых разрывов, с
    objects: Counter = field(default_factory=Counter)  # в скольких кадрах рядом был объект (велосипед, зонт…)

    @property
    def first(self) -> TrackPoint:
        return self.points[0]

    @property
    def last(self) -> TrackPoint:
        return self.points[-1]

    def velocity(self, window_s: float, max_speed: float) -> tuple[float, float]:
        """Скорость ступней по хвосту трека, пикселей в секунду."""
        tail = [p for p in self.points if p.t >= self.last.t - window_s]
        if len(tail) < 2 or tail[-1].t - tail[0].t < 1e-3:
            return 0.0, 0.0
        (x0, y0), (x1, y1) = tail[0].foot, tail[-1].foot
        dt = tail[-1].t - tail[0].t
        vx, vy = (x1 - x0) / dt, (y1 - y0) / dt
        limit = max_speed * self.last.h
        speed = math.hypot(vx, vy)
        if speed > limit > 0:
            vx, vy = vx * limit / speed, vy * limit / speed
        return vx, vy


def at_edge(p: TrackPoint, width: int, height: int, margin: float) -> bool:
    mx, my = margin * width, margin * height
    return p.x1 <= mx or p.y1 <= my or p.x2 >= width - mx or p.y2 >= height - my


class PersonTracker:
    """Трекер плюс сшиватель. `update` принимает детекции людей кадра и возвращает законченные треки."""

    def __init__(self, width: int, height: int, tracker: TrackerConfig, stitch: StitchConfig):
        self.width, self.height = width, height
        self.cfg, self.st = tracker, stitch
        self.byte = make_tracker(tracker)
        self.active: dict[int, Track] = {}  # наши треки, которые ещё могут продолжиться
        self.raw_to_track: dict[int, int] = {}  # у сшитого трека несколько номеров трекера
        self._next_id = 1
        self.stats = {"stitched": 0, "raw_tracks": 0}

    def update(self, t: float, people: Detections) -> list[Track]:
        tracked = self.byte.update(
            sv.Detections(xyxy=people.xyxy, confidence=people.conf, class_id=np.zeros(len(people.conf), int)),
            timestamp=t,
        )
        ids = tracked.tracker_id if tracked.tracker_id is not None else np.full(len(tracked), -1)
        confs = tracked.confidence if tracked.confidence is not None else np.ones(len(tracked))

        new_raw: list[tuple[int, TrackPoint]] = []
        seen_tracks: set[int] = set()
        for (x1, y1, x2, y2), conf, raw in zip(tracked.xyxy, confs, ids):
            raw = int(raw)
            if raw < 0:  # трекер ещё не подтвердил трек
                continue
            point = TrackPoint(t, float(x1), float(y1), float(x2), float(y2), float(conf))
            if raw in self.raw_to_track:
                track = self.active[self.raw_to_track[raw]]
                if point.t > track.last.t:
                    track.points.append(point)
                seen_tracks.add(track.track_id)
            else:
                new_raw.append((raw, point))

        self._attach_new(t, new_raw, seen_tracks)
        return self._finalize(t)

    def flush(self) -> list[Track]:
        """Конец источника: отдать все незаконченные треки."""
        done = list(self.active.values())
        self.active.clear()
        self.raw_to_track.clear()
        return done

    def _attach_new(self, t: float, new_raw: list[tuple[int, TrackPoint]], seen: set[int]) -> None:
        self.stats["raw_tracks"] += len(new_raw)
        candidates = [
            tr
            for tid, tr in self.active.items()
            if tid not in seen and 0 < t - tr.last.t <= self._max_gap(tr)
            and not at_edge(tr.last, self.width, self.height, self.st.edge_margin)
        ]
        stitchable = [
            (raw, p) for raw, p in new_raw if not at_edge(p, self.width, self.height, self.st.edge_margin)
        ]
        matched: dict[int, Track] = {}
        if self.st.enabled and candidates and stitchable:
            cost = np.full((len(stitchable), len(candidates)), np.inf)
            for i, (_, p) in enumerate(stitchable):
                for j, tr in enumerate(candidates):
                    cost[i, j] = self._stitch_cost(tr, p)
            finite = np.where(np.isfinite(cost), cost, 1e9)
            rows, cols = linear_sum_assignment(finite)
            for i, j in zip(rows, cols):
                if np.isfinite(cost[i, j]):
                    matched[stitchable[i][0]] = candidates[j]

        for raw, point in new_raw:
            track = matched.get(raw)
            if track is not None:
                track.stitch_gaps.append(point.t - track.last.t)
                self.stats["stitched"] += 1
            else:
                track = Track(self._next_id)
                self._next_id += 1
                self.active[track.track_id] = track
            track.raw_ids.append(raw)
            track.points.append(point)
            self.raw_to_track[raw] = track.track_id

    def _max_gap(self, tr: Track) -> float:
        if self.st.small_h > 0 and tr.last.h < self.st.small_h * self.height:
            return min(self.st.small_max_gap_s, self.st.max_gap_s)
        return self.st.max_gap_s

    def _stitch_cost(self, lost: Track, p: TrackPoint) -> float:
        """Насколько новая рамка похожа на продолжение потерянного трека; inf — точно нет."""
        gap = p.t - lost.last.t
        h_ref = max(lost.last.h, 1.0)
        size = abs(math.log(max(p.h, 1.0) / h_ref))
        if size > self.st.max_log_size_ratio:
            return math.inf
        vx, vy = lost.velocity(self.st.velocity_window_s, self.st.max_speed)
        fx, fy = lost.last.foot
        px, py = p.foot
        dist = math.hypot(px - (fx + vx * gap), py - (fy + vy * gap)) / h_ref
        gate = self.st.gate_base + self.st.gate_per_s * gap
        if dist > gate:
            return math.inf
        return dist / gate + size + 0.1 * gap

    def _finalize(self, t: float) -> list[Track]:
        done = [tr for tr in self.active.values() if t - tr.last.t > self.st.max_gap_s]
        for tr in done:
            del self.active[tr.track_id]
            for raw in tr.raw_ids:
                self.raw_to_track.pop(raw, None)
        return done
