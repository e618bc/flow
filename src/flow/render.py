"""Видео с наложением для проверки глазами: рамки и номера людей, хвосты траекторий,
точки появления (зелёные) и исчезновения (красные)."""

from __future__ import annotations

from pathlib import Path

import av
import cv2
import numpy as np

from flow.tracking import Track

APPEAR = (80, 220, 80)
DISAPPEAR = (60, 60, 230)
TRAIL_S = 3.0
MARK_TTL_S = 8.0


def _color(track_id: int) -> tuple[int, int, int]:
    rng = np.random.default_rng(track_id * 7919)
    return tuple(int(c) for c in rng.integers(60, 255, 3))


class OverlayWriter:
    def __init__(self, path: Path, fps: float, width: int, out_width: int = 1280):
        self.scale = out_width / width
        self.container = av.open(str(path), mode="w")
        codec = "libx264" if "libx264" in av.codecs_available else "mpeg4"
        self.stream = self.container.add_stream(codec, rate=round(fps))
        self.stream.pix_fmt = "yuv420p"
        self.stream.options = {"crf": "26", "preset": "veryfast"} if codec == "libx264" else {}
        self.size_set = False
        self.marks: list[tuple[float, tuple[float, float], tuple[int, int, int]]] = []

    def finished(self, tracks: list[Track]) -> None:
        for tr in tracks:
            self.marks.append((tr.last.t, tr.last.foot, DISAPPEAR))

    def write(self, image: np.ndarray, t: float, active: list[Track], caption: str) -> None:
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
                label = f"{tr.track_id}" + (f" +{len(tr.stitch_gaps)}" if tr.stitch_gaps else "")
                cv2.putText(img, label, (int(p.x1 * s), int(p.y1 * s) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        cv2.rectangle(img, (0, 0), (img.shape[1], 26), (0, 0, 0), -1)
        cv2.putText(img, caption, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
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
