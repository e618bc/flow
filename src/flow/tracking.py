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
    # --- сшивание v2 (эксперимент 008); значения по умолчанию = прежнее поведение ---
    defer_s: float = 0.0  # новый кусок ждёт столько секунд, решение по всем парам сразу; 0 — решать при рождении
    symmetric: bool = False  # прогноз и потерянного вперёд, и нового куска назад (нужен defer_s > 0)
    direction_veto: bool = False  # не сшивать, если оба явно движутся в разные стороны
    ratio_margin: float = 0.0  # не сшивать, если второй кандидат хуже лучшего меньше чем на столько
    no_stand_to_walk: bool = False  # стоявший на месте не продолжается сразу идущим куском
    perspective: bool = False  # размер сравнивать с ожидаемым ростом в этом месте кадра (модель учится по трекам)
    occlusion_cells: tuple[int, ...] = ()  # клетки сетки OCCLUSION_GRID, где стоят помехи (выучены по трекам камеры)
    occlusion_max_gap_s: float = 10.0  # разрыв, который разрешён в клетках помех
    # стоявший на месте человек, которого детектор потерял, находится там же (эксперимент 012); 0 — выключено
    stand_max_gap_s: float = 0.0
    stand_gate: float = 0.4  # для таких разрывов — только в той же точке, в ростах человека, без прогноза движения


OCCLUSION_GRID = (32, 18)  # клетки по ширине и высоте кадра для зон помех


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


class Perspective:
    """Ожидаемый рост человека по строке ступней: h ≈ a·y + b (доли кадра). Учится онлайн по трекам.

    Замер на Бухаресте: h = 0,140·y + 0,038, медианная ошибка 8% (исследование фич). Модель нужна,
    чтобы сравнивать размер рамки до и после разрыва с поправкой на то, что человек приблизился или ушёл.
    """

    MIN_SAMPLES, REFIT_EVERY = 300, 200

    def __init__(self, height: int):
        self.height = height
        self.ys: list[float] = []
        self.hs: list[float] = []
        self.coef: tuple[float, float] | None = None
        self._fitted_at = 0

    def add(self, tr: Track, width: int) -> None:
        pts = [p for p in tr.points if not at_edge(p, width, self.height, 0.01)]
        if len(pts) < 10 or np.mean([p.conf for p in pts]) < 0.5:
            return
        for p in pts[:: max(1, len(pts) // 10)]:
            self.ys.append(p.y2 / self.height)
            self.hs.append(p.h / self.height)
        if len(self.ys) >= self.MIN_SAMPLES and len(self.ys) - self._fitted_at >= self.REFIT_EVERY:
            self._fit()

    def _fit(self) -> None:
        y, h = np.array(self.ys), np.array(self.hs)
        keep = np.ones(len(y), bool)
        for _ in range(3):  # МНК с отбрасыванием выбросов (сидящие, обрезанные рамки)
            a, b = np.polyfit(y[keep], h[keep], 1)
            pred = a * y + b
            keep = np.abs(h - pred) < 0.25 * np.maximum(pred, 1e-3)
        self.coef = (float(a), float(b)) if a > 0 and keep.mean() > 0.5 else None
        self._fitted_at = len(self.ys)

    def expected(self, foot_y: float) -> float | None:
        if self.coef is None:
            return None
        a, b = self.coef
        return max(a * foot_y / self.height + b, 0.01) * self.height


def learn_occlusion(tracks: list[dict], min_events: int = 3, min_gap_s: float = 0.8,
                    max_pair_gap_s: float = 10.0) -> tuple[int, ...]:
    """Клетки помех по трекам камеры (записи tracks.jsonl): где детектор теряет человека.

    События: (1) разрыв внутри трека дольше min_gap_s — человек пропал и нашёлся (трекер или сшиватель);
    (2) трек кончился посреди кадра, а рядом через несколько секунд начался новый, похожий по месту
    и размеру. Помеха — между пропажей и появлением. Клетка — помеха, если событий не меньше min_events.
    """
    gx, gy = OCCLUSION_GRID
    counts = np.zeros(gx * gy, int)

    def add(x0: float, y0: float, x1: float, y1: float) -> None:
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        counts[min(int(my * gy), gy - 1) * gx + min(int(mx * gx), gx - 1)] += 1

    for t in tracks:
        path = t["path"]
        for a, b in zip(path, path[1:]):
            if b[0] - a[0] >= min_gap_s and min(a[3], b[3]) >= 0.07:
                add(a[1], a[2], b[1], b[2])
    ends = [t for t in tracks if not t["disappear"]["at_edge"] and t["disappear"]["h"] >= 0.07]
    starts = sorted((t for t in tracks if not t["appear"]["at_edge"] and t["appear"]["h"] >= 0.07),
                    key=lambda t: t["t_start"])
    for e in ends:
        d = e["disappear"]
        for s_ in starts:
            gap = s_["t_start"] - e["t_end"]
            if gap <= 0:
                continue
            if gap > max_pair_gap_s:
                break
            a = s_["appear"]
            if math.hypot((a["x"] - d["x"]) * 16 / 9, a["y"] - d["y"]) < (d["h"] + a["h"]) / 2 * (1.0 + 0.5 * gap) \
                    and abs(math.log(a["h"] / d["h"])) < 0.35:
                add(d["x"], d["y"], a["x"], a["y"])
                break
    cells = set(int(i) for i in np.nonzero(counts >= min_events)[0])
    grown = set(cells)
    for c in cells:  # соседние клетки тоже: человек пропадает чуть раньше помехи
        cx, cy = c % gx, c // gx
        grown.update((cy + dy) * gx + cx + dx for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                     if 0 <= cx + dx < gx and 0 <= cy + dy < gy)
    return tuple(sorted(grown))


class PersonTracker:
    """Трекер плюс сшиватель. `update` принимает детекции людей кадра и возвращает законченные треки."""

    def __init__(self, width: int, height: int, tracker: TrackerConfig, stitch: StitchConfig):
        self.width, self.height = width, height
        self.cfg, self.st = tracker, stitch
        self.byte = make_tracker(tracker)
        self.active: dict[int, Track] = {}  # наши треки, которые ещё могут продолжиться
        self.raw_to_track: dict[int, int] = {}  # у сшитого трека несколько номеров трекера
        self.pending: set[int] = set()  # новые куски, по которым ещё не решили, чьё это продолжение
        self.persp = Perspective(height)
        self.occlusion = set(stitch.occlusion_cells)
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

        if self.st.defer_s > 0:
            self._add_pending(new_raw)
            self._resolve_pending(t)
        else:
            self._attach_new(t, new_raw, seen_tracks)
        return self._finalize(t)

    def flush(self) -> list[Track]:
        """Конец источника: отдать все незаконченные треки."""
        if self.pending:
            self._resolve_pending(math.inf)
        done = list(self.active.values())
        self.active.clear()
        self.raw_to_track.clear()
        return done

    # --- сшивание v2: отложенное решение ---

    def _add_pending(self, new_raw: list[tuple[int, TrackPoint]]) -> None:
        self.stats["raw_tracks"] += len(new_raw)
        for raw, point in new_raw:
            track = Track(self._next_id)
            self._next_id += 1
            self.active[track.track_id] = track
            track.raw_ids.append(raw)
            track.points.append(point)
            self.raw_to_track[raw] = track.track_id
            if self.st.enabled and not at_edge(point, self.width, self.height, self.st.edge_margin):
                self.pending.add(track.track_id)

    def _resolve_pending(self, t: float) -> None:
        ready = [self.active[tid] for tid in self.pending
                 if t - self.active[tid].first.t >= self.st.defer_s - 1e-9 or self.active[tid].last.t < t]
        if not ready:
            return
        cands = [tr for tid, tr in self.active.items() if tid not in self.pending
                 and not at_edge(tr.last, self.width, self.height, self.st.edge_margin)]
        if cands:
            cost = np.array([[self._pair_cost(lost, new.points) for lost in cands] for new in ready])
            finite = np.where(np.isfinite(cost), cost, 1e9)
            rows, cols = linear_sum_assignment(finite)
            for i, j in zip(rows, cols):
                if not np.isfinite(cost[i, j]):
                    continue
                if self.st.ratio_margin > 0:  # второй кандидат почти так же хорош — двое рядом, не угадываем
                    alt = min(np.min(np.delete(cost[i], j), initial=np.inf), np.min(np.delete(cost[:, j], i), initial=np.inf))
                    if alt - cost[i, j] < self.st.ratio_margin:
                        continue
                self._merge(cands[j], ready[i])
        for tr in ready:
            self.pending.discard(tr.track_id)

    def _merge(self, lost: Track, new: Track) -> None:
        lost.stitch_gaps.append(new.first.t - lost.last.t)
        lost.points.extend(new.points)
        lost.raw_ids.extend(new.raw_ids)
        lost.objects.update(new.objects)
        for raw in new.raw_ids:
            self.raw_to_track[raw] = lost.track_id
        del self.active[new.track_id]
        self.stats["stitched"] += 1

    @staticmethod
    def _head_velocity(points: list[TrackPoint], window_s: float) -> tuple[float, float] | None:
        head = [p for p in points if p.t <= points[0].t + window_s]
        if len(head) < 2 or head[-1].t - head[0].t < 1e-3:
            return None
        (x0, y0), (x1, y1) = head[0].foot, head[-1].foot
        dt = head[-1].t - head[0].t
        return (x1 - x0) / dt, (y1 - y0) / dt

    def _pair_cost(self, lost: Track, new: list[TrackPoint]) -> float:
        """Стоимость «новый кусок — продолжение потерянного»; inf — точно нет. Для отложенного решения."""
        p0 = new[0]
        gap = p0.t - lost.last.t
        if gap <= 0 or gap > self._max_gap(lost):
            return math.inf
        h_lost = float(np.median([p.h for p in lost.points[-3:]]))
        h_new = float(np.median([p.h for p in new[:3]]))
        size = math.log(max(h_new, 1.0) / max(h_lost, 1.0))
        if self.st.perspective:
            e0, e1 = self.persp.expected(lost.last.y2), self.persp.expected(p0.y2)
            if e0 and e1:
                size -= math.log(e1 / e0)  # человек приблизился или ушёл — рамка и должна была измениться
        size = abs(size)
        if size > self.st.max_log_size_ratio:
            return math.inf
        if gap > self.st.max_gap_s and not (self.occlusion and self._max_gap(lost) == max(self.st.occlusion_max_gap_s, self.st.max_gap_s)
                                            and not self._stood(lost)):
            dist = math.hypot(p0.foot[0] - lost.last.foot[0], p0.foot[1] - lost.last.foot[1]) / max(h_lost, 1.0)
            return math.inf if dist > self.st.stand_gate or size > 0.25 else 1.0 + dist + size + 0.1 * gap
        vx, vy = lost.velocity(self.st.velocity_window_s, self.st.max_speed)
        fx, fy = lost.last.foot
        px, py = p0.foot
        h_ref = max((h_lost + h_new) / 2 if self.st.symmetric else h_lost, 1.0)
        dist = math.hypot(px - (fx + vx * gap), py - (fy + vy * gap))
        vn = self._head_velocity(new, self.st.velocity_window_s)
        if self.st.symmetric and vn is not None:  # и новый кусок назад к моменту пропажи
            dist = (dist + math.hypot(fx - (px - vn[0] * gap), fy - (py - vn[1] * gap))) / 2
        dist /= h_ref
        gate = self.st.gate_base + self.st.gate_per_s * gap
        if dist > gate:
            return math.inf
        if vn is not None:
            speed_lost, speed_new = math.hypot(vx, vy) / h_ref, math.hypot(*vn) / h_ref
            if self.st.direction_veto and speed_lost > 0.3 and speed_new > 0.3 and vx * vn[0] + vy * vn[1] < 0:
                return math.inf
            if self.st.no_stand_to_walk and speed_new > 0.4 and self._stood(lost):
                return math.inf
        return dist / gate + size + 0.1 * gap

    def _stood(self, tr: Track, window_s: float = 2.0) -> bool:
        tail = [p for p in tr.points if p.t >= tr.last.t - window_s]
        if len(tail) < 3 or tail[-1].t - tail[0].t < window_s * 0.8:
            return False
        # медианы первой и второй половины хвоста: рамка стоящего в толпе дрожит на полроста, медиана — нет
        mid = tail[0].t + (tail[-1].t - tail[0].t) / 2
        a = [p.foot for p in tail if p.t <= mid]
        b = [p.foot for p in tail if p.t > mid]
        if not a or not b:
            return False
        (ax, ay), (bx, by) = np.median(np.array(a), axis=0), np.median(np.array(b), axis=0)
        return math.hypot(bx - ax, by - ay) < 0.25 * float(np.median([p.h for p in tail]))

    # --- прежнее сшивание: решение в момент рождения нового куска ---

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
        if self.st.stand_max_gap_s > 0 and self._stood(tr):
            return max(self.st.stand_max_gap_s, self.st.max_gap_s)
        if self.occlusion:
            gx, gy = OCCLUSION_GRID
            fx, fy = tr.last.foot
            cell = min(int(fy / self.height * gy), gy - 1) * gx + min(int(fx / self.width * gx), gx - 1)
            if cell in self.occlusion:
                return max(self.st.occlusion_max_gap_s, self.st.max_gap_s)
        return self.st.max_gap_s

    def _stitch_cost(self, lost: Track, p: TrackPoint) -> float:
        """Насколько новая рамка похожа на продолжение потерянного трека; inf — точно нет."""
        gap = p.t - lost.last.t
        h_ref = max(lost.last.h, 1.0)
        size = abs(math.log(max(p.h, 1.0) / h_ref))
        if size > self.st.max_log_size_ratio:
            return math.inf
        if gap > self.st.max_gap_s:  # длинный разрыв разрешён только стоявшему — и только на том же месте
            dist = math.hypot(p.foot[0] - lost.last.foot[0], p.foot[1] - lost.last.foot[1]) / h_ref
            return math.inf if dist > self.st.stand_gate or size > 0.25 else 1.0 + dist + size + 0.1 * gap
        vx, vy = lost.velocity(self.st.velocity_window_s, self.st.max_speed)
        fx, fy = lost.last.foot
        px, py = p.foot
        dist = math.hypot(px - (fx + vx * gap), py - (fy + vy * gap)) / h_ref
        gate = self.st.gate_base + self.st.gate_per_s * gap
        if dist > gate:
            return math.inf
        return dist / gate + size + 0.1 * gap

    def _finalize(self, t: float) -> list[Track]:
        if self.st.defer_s > 0 or self.occlusion or self.st.stand_max_gap_s > 0:  # у каждого трека свой предел ожидания
            done = [tr for tid, tr in self.active.items() if tid not in self.pending
                    and t - tr.last.t > max(self._max_gap(tr), self.st.max_gap_s if not self.occlusion else 0)
                    + self.st.defer_s]
        else:
            done = [tr for tr in self.active.values() if t - tr.last.t > self.st.max_gap_s]
        for tr in done:
            del self.active[tr.track_id]
            for raw in tr.raw_ids:
                self.raw_to_track.pop(raw, None)
            if self.st.perspective:
                self.persp.add(tr, self.width)
        return done
