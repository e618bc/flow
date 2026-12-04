"""Видео с наложением для проверки глазами: рамки и номера людей, хвосты траекторий,
признаки (велосипед, зонт…), точки появления (зелёные) и исчезновения (красные)."""

from __future__ import annotations

from pathlib import Path

import av
import cv2
import numpy as np

from flow.attributes import summarize
from flow.tracking import Track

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


class OverlayPainter:
    """Рисует наложение на кадр; помнит точки появления и исчезновения последних секунд."""

    def __init__(self, width: int, out_width: int = 1280):
        self.scale = out_width / width
        self.marks: list[tuple[float, tuple[float, float], tuple[int, int, int]]] = []

    def finished(self, tracks: list[Track]) -> None:
        for tr in tracks:
            self.marks.append((tr.last.t, tr.last.foot, DISAPPEAR))

    def draw(self, image: np.ndarray, t: float, active: list[Track], caption: str) -> np.ndarray:
        img = cv2.resize(image, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        s = self.scale
        self.marks = [m for m in self.marks if t - m[0] <= MARK_TTL_S]
        for tr in active:
            if tr.first.t >= t - MARK_TTL_S and not any(m[0] == tr.first.t and m[1] == tr.first.foot for m in self.marks):
                self.marks.append((tr.first.t, tr.first.foot, APPEAR))
        for _, (x, y), color in self.marks:
            cv2.circle(img, (int(x * s), int(y * s)), 6, color, -1)
            cv2.circle(img, (int(x * s), int(y * s)), 7, (0, 0, 0), 1)
        for tr in active:
            color = _color(tr.track_id)
            trail = [p.foot for p in tr.points if p.t >= t - TRAIL_S]
            if len(trail) > 1:
                pts = (np.array(trail) * s).astype(np.int32)
                cv2.polylines(img, [pts], False, color, 2)
            if tr.last.t == t:  # человек виден на этом кадре
                p = tr.last
                cv2.rectangle(img, (int(p.x1 * s), int(p.y1 * s)), (int(p.x2 * s), int(p.y2 * s)), color, 2)
                tags = summarize(tr.objects, len(tr.points))["tags"]
                label = f"{tr.track_id}" + (f" +{len(tr.stitch_gaps)}" if tr.stitch_gaps else "")
                label += "".join(f" {SHORT.get(x, x)}" for x in tags)
                cv2.putText(img, label, (int(p.x1 * s), int(p.y1 * s) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 4)
                cv2.putText(img, label, (int(p.x1 * s), int(p.y1 * s) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        bar = np.zeros((26, img.shape[1], 3), np.uint8)  # подпись над кадром, чтобы не закрывать верх сцены
        cv2.putText(bar, caption, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        return np.vstack([bar, img])


class VideoWriter:
    """Запись кадров в H.264 (проигрывается в браузере)."""

    def __init__(self, path: Path, fps: float):
        self.container = av.open(str(path), mode="w")
        codec = "libx264" if "libx264" in av.codecs_available else "h264"
        self.stream = self.container.add_stream(codec, rate=round(fps))
        self.stream.pix_fmt = "yuv420p"
        self.stream.options = {"crf": "26", "preset": "veryfast"} if codec == "libx264" else {}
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
