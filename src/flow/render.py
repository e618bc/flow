"""Видео с наложением для проверки глазами: рамки и номера людей, хвосты траекторий,
признаки (велосипед, зонт…), точки появления (зелёные) и исчезновения (красные)."""

from __future__ import annotations

from pathlib import Path

import av
import cv2
import numpy as np

from flow.attributes import summarize
from flow.tracking import Track, TrackPoint

APPEAR = (80, 220, 80)
DISAPPEAR = (60, 60, 230)
TRAIL_S = 3.0
MARK_TTL_S = 8.0
SHORT = {"bicycle": "bike", "motorcycle": "moto", "dog": "dog", "umbrella": "umbr", "suitcase": "case",
         "backpack": "bag", "handbag": "hbag"}


def _color(track_id: int) -> tuple[int, int, int]:
    rng = np.random.default_rng(track_id * 7919)
    r, g, b = (int(c) for c in rng.integers(60, 255, 3))
    return r, g, b


def box_at(tr: Track, t: float, max_dt: float = 0.0) -> TrackPoint | None:
    """Рамка трека в момент t: точка трека или, между двумя соседними точками не дальше max_dt
    друг от друга, — линейная интерполяция (для плавного видео между кадрами анализа)."""
    pts = tr.points
    i = len(pts) - 1
    while i >= 0 and pts[i].t > t + 1e-6:
        i -= 1
    if i < 0:
        return None
    a = pts[i]
    if t - a.t < 1e-6:
        return a
    if i + 1 < len(pts) and pts[i + 1].t - a.t <= max_dt + 1e-6:
        b = pts[i + 1]
        k = (t - a.t) / (b.t - a.t)
        lerp = lambda u, v: u + k * (v - u)  # noqa: E731
        return TrackPoint(t, lerp(a.x1, b.x1), lerp(a.y1, b.y1), lerp(a.x2, b.x2), lerp(a.y2, b.y2), a.conf)
    return None


class OverlayPainter:
    """Рисует наложение на кадр; помнит точки появления и исчезновения последних секунд.

    `step_s` — шаг кадров анализа: если видео рисуется чаще, рамки между ними интерполируются.
    """

    def __init__(self, width: int, out_width: int = 1280, step_s: float = 0.0, blur_heads: bool = True):
        self.scale = out_width / width
        self.step_s = step_s
        self.blur_heads = blur_heads  # видео для показа: головы пикселизуем по рамкам — лица не видны
        self.marks: list[tuple[float, tuple[float, float], tuple[int, int, int]]] = []

    def finished(self, tracks: list[Track]) -> None:
        for tr in tracks:
            self.marks.append((tr.last.t, tr.last.foot, DISAPPEAR))

    def draw(self, image: np.ndarray, t: float, active: list[Track], caption: str) -> np.ndarray:
        img = cv2.resize(image, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        s = self.scale
        self.marks = [m for m in self.marks if t - m[0] <= MARK_TTL_S]
        for tr in active:
            if t - MARK_TTL_S <= tr.first.t and not any(m[0] == tr.first.t and m[1] == tr.first.foot for m in self.marks):
                self.marks.append((tr.first.t, tr.first.foot, APPEAR))
        if self.blur_heads:
            for tr in active:
                p = box_at(tr, t, 1.5 * self.step_s)
                if p is not None:
                    pixelate_head(img, p.x1 * s, p.y1 * s, p.x2 * s, p.y2 * s)
        for mt, (x, y), color in self.marks:
            if mt <= t + 1e-6:
                cv2.circle(img, (int(x * s), int(y * s)), 6, color, -1)
                cv2.circle(img, (int(x * s), int(y * s)), 7, (0, 0, 0), 1)
        for tr in active:
            color = _color(tr.track_id)
            p = box_at(tr, t, 1.5 * self.step_s)  # None — человека на этом кадре не видно
            trail = [q.foot for q in tr.points if t - TRAIL_S <= q.t <= t + 1e-6]
            if p is not None and p.t > trail_end(tr, t):
                trail.append(p.foot)
            if len(trail) > 1:
                pts = (np.array(trail) * s).astype(np.int32)
                cv2.polylines(img, [pts], False, color, 2)
            if p is not None:
                cv2.rectangle(img, (int(p.x1 * s), int(p.y1 * s)), (int(p.x2 * s), int(p.y2 * s)), color, 2)
                tags = summarize(tr.objects, len(tr.points))["tags"]
                label = f"{tr.track_id}" + (f" +{len(tr.stitch_gaps)}" if tr.stitch_gaps else "")
                label += "".join(f" {SHORT.get(x, x)}" for x in tags)
                cv2.putText(img, label, (int(p.x1 * s), int(p.y1 * s) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 4)
                cv2.putText(img, label, (int(p.x1 * s), int(p.y1 * s) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        bar = np.zeros((26, img.shape[1], 3), np.uint8)  # подпись над кадром, чтобы не закрывать верх сцены
        cv2.putText(bar, caption, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        return np.vstack([bar, img])


def pixelate_head(img: np.ndarray, x1: float, y1: float, x2: float, y2: float) -> None:
    """Голова — верхняя четверть рамки с запасом; крупная пикселизация (необратима, в отличие от лёгкого размытия)."""
    w, h = x2 - x1, y2 - y1
    hx1, hy1 = int(max(0, x1 - 0.1 * w)), int(max(0, y1 - 0.06 * h))
    hx2, hy2 = int(min(img.shape[1], x2 + 0.1 * w)), int(min(img.shape[0], y1 + 0.27 * h))
    if hx2 - hx1 < 2 or hy2 - hy1 < 2:
        return
    roi = img[hy1:hy2, hx1:hx2]
    small = cv2.resize(roi, (max(1, (hx2 - hx1) // 8), max(1, (hy2 - hy1) // 8)), interpolation=cv2.INTER_AREA)
    img[hy1:hy2, hx1:hx2] = cv2.resize(small, (hx2 - hx1, hy2 - hy1), interpolation=cv2.INTER_NEAREST)


def trail_end(tr: Track, t: float) -> float:
    """Время последней настоящей точки трека не позже t."""
    return max((q.t for q in tr.points if q.t <= t + 1e-6), default=-1.0)


class VideoWriter:
    """Запись кадров в H.264 (проигрывается в браузере)."""

    def __init__(self, path: Path, fps: float):
        # faststart — браузер начинает играть, не дожидаясь конца файла
        self.container = av.open(str(path), mode="w", options={"movflags": "+faststart"})
        codec = "libx264" if "libx264" in av.codecs_available else "h264"
        self.stream = self.container.add_stream(codec, rate=round(fps))
        self.stream.pix_fmt = "yuv420p"
        # опорный кадр раз в секунду: перемотка в браузере не декодирует весь ролик заново
        gop = str(max(1, round(fps)))
        self.stream.options = {"crf": "26", "preset": "veryfast", "g": gop} if codec == "libx264" else {"g": gop}
        self.size_set = False

    def write(self, img: np.ndarray) -> None:
        if not self.size_set:
            self.stream.width, self.stream.height = img.shape[1] // 2 * 2, img.shape[0] // 2 * 2
            self.size_set = True
        frame = av.VideoFrame.from_ndarray(img[: self.stream.height, : self.stream.width], format="bgr24")
        for packet in self.stream.encode(frame):
            self.container.mux(packet)

    def close(self) -> None:
        for packet in self.stream.encode():
            self.container.mux(packet)
        self.container.close()


class OverlayWriter:
    """Наложение + запись: одно видео прогона."""

    def __init__(self, path: Path, fps: float, width: int, out_width: int = 1280):
        self.painter = OverlayPainter(width, out_width)
        self.video = VideoWriter(path, fps)

    def finished(self, tracks: list[Track]) -> None:
        self.painter.finished(tracks)

    def write(self, image: np.ndarray, t: float, active: list[Track], caption: str) -> None:
        self.video.write(self.painter.draw(image, t, active, caption))

    def close(self) -> None:
        self.video.close()


def draw_zones(img: np.ndarray, zones: list[dict]) -> None:
    """Зоны камеры — буква; у нарисованных зон ещё лёгкая заливка многоугольника,
    у найденных автоматически (только центр x, y) — одна буква в центре."""
    H, W = img.shape[:2]
    drawn = [z for z in zones if z.get("polygon")]
    if drawn:
        layer = img.copy()
        for z in drawn:
            pts = (np.array(z["polygon"]) * [W, H]).astype(np.int32)
            cv2.fillPoly(layer, [pts], (250, 250, 250))
        cv2.addWeighted(layer, 0.12, img, 0.88, 0, dst=img)  # зоны — лёгкая заливка, не путать с рамками людей
    for z in zones:
        if z.get("polygon"):
            x, y = (np.array(z["polygon"]) * [W, H]).mean(0).astype(int)
        elif z.get("x") is not None:
            x, y = int(z["x"] * W), int(z["y"] * H)
        else:
            continue
        cv2.rectangle(img, (x - 16, y - 18), (x + 16, y + 14), (250, 250, 250), -1)
        cv2.putText(img, z["id"], (x - 10, y + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (11, 9, 9), 2, cv2.LINE_AA)


def render_run(run_dir: Path, out: Path, start: float = 0.0, duration: float = 60.0, zones: list[dict] | None = None,
               out_width: int = 1280, display_fps: float = 15.0, warmup_s: float = 6.0) -> Path:
    """Видео для показа по готовому прогону: трекинг заново по сохранённым детекциям (детектор не нужен),
    кадры — из исходного видео. `start` — секунды от начала прогона. Головы пикселизуются."""
    import json
    from datetime import datetime

    from flow.pipeline import track_frame
    from flow.replay import load_frames
    from flow.sources import read_frames
    from flow.tracking import PersonTracker, StitchConfig, TrackerConfig

    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    fps = summary["fps"]
    frames, (w, h) = load_frames(run_dir)
    by_t = {round(t * fps): d for t, d in frames}  # кадр анализа по номеру шага
    t0 = summary.get("start_s", 0.0) + start
    warm = min(warmup_s, start)
    wall = datetime.fromisoformat(summary["start_wall"]) if summary.get("start_wall") else None
    tracker = PersonTracker(w, h, TrackerConfig(fps=fps), StitchConfig())
    painter = OverlayPainter(w, out_width, step_s=1.0 / fps)
    writer = VideoWriter(out, display_fps)
    every = max(1, round(display_fps / fps))
    pending = []

    def flush() -> None:
        active = list(tracker.active.values())
        for f in pending:
            if f.t < t0 - 1e-6:
                continue
            img = f.image.copy()
            if zones:
                draw_zones(img, zones)
            n = sum(1 for tr in active if box_at(tr, f.t, 1.5 / fps) is not None)
            # своё время не пишем: у записей YouTube оно за часы расходится с часами камеры на кадре на секунды
            writer.write(painter.draw(img, f.t, active, f"people in frame: {n}"))
        pending.clear()

    for i, f in enumerate(read_frames(summary["uri"], fps * every, t0 - warm, duration + warm, wall)):
        pending.append(f)
        if i % every == 0:
            done = track_frame(tracker, f.t, by_t.get(round(f.t * fps), frames[0][1].select(np.zeros(0, bool))))
            painter.finished(done)
            flush()
    flush()
    writer.close()
    return out
