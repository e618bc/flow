"""Источники кадров: видеофайл или поток (RTSP, HTTP). Кадры выдаются по одному, как в реальном времени."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import BinaryIO

import av
import numpy as np


@dataclass(frozen=True)
class Frame:
    index: int  # номер выданного кадра (после прореживания)
    t: float  # секунды от начала источника
    image: np.ndarray  # BGR, H×W×3
    wall_time: datetime | None = None  # реальное время кадра, если известно начало записи


def read_frames(
    uri: str | BinaryIO,
    fps: float,
    start_s: float = 0.0,
    duration_s: float | None = None,
    start_wall: datetime | None = None,
) -> Iterator[Frame]:
    """Читает источник и выдаёт кадры с шагом 1/fps по меткам времени видео.

    Декодируются все кадры (так устроен H.264), но в массив переводятся только выбранные.
    `uri` — путь, адрес или файловый объект (живой поток HLS из flow.live).
    """
    options = {"rtsp_transport": "tcp"} if isinstance(uri, str) and uri.startswith("rtsp://") else {}
    with av.open(uri, options=options) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        if start_s > 0:
            container.seek(int(start_s / stream.time_base), stream=stream, backward=True)
        step = 1.0 / fps
        next_t = start_s
        index = 0
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            t = float(frame.pts * stream.time_base)
            if t + 1e-6 < next_t:
                continue
            if duration_s is not None and t >= start_s + duration_s:
                break
            wall = start_wall + timedelta(seconds=t) if start_wall else None
            yield Frame(index=index, t=t, image=frame.to_ndarray(format="bgr24"), wall_time=wall)
            index += 1
            next_t += step
            if next_t < t:  # пропуск в потоке — догоняем, а не выдаём пачку старых кадров
                next_t = t + step


def is_screen(uri: str) -> bool:
    return isinstance(uri, str) and (uri == "screen" or uri.startswith("screen:"))


def parse_screen(uri: str) -> tuple[int, tuple[int, int, int, int] | None]:
    """«screen» — весь основной экран; «screen:2» — экран №2; «screen:X,Y,W,H» — участок основного экрана
    в пикселях (левый верхний угол, ширина, высота)."""
    spec = uri.partition(":")[2].strip()
    if not spec:
        return 1, None
    parts = [int(v) for v in spec.replace(" ", "").split(",")]
    if len(parts) == 1:
        return parts[0], None
    if len(parts) == 4 and parts[2] > 0 and parts[3] > 0:
        return 1, (parts[0], parts[1], parts[2], parts[3])
    raise ValueError("экран задаётся так: screen, screen:2 или screen:X,Y,ШИРИНА,ВЫСОТА")


def screen_frames(uri: str, fps: float) -> Iterator[Frame]:
    """Кадры с экрана с шагом 1/fps: окно браузера с трансляцией сайта, клиент видеонаблюдения и т. п.
    Система видит то же, что человек на экране; сами потоки сайта не трогаем."""
    import time

    import mss

    monitor_no, region = parse_screen(uri)
    with mss.mss() as grab:
        if region is None:
            if monitor_no >= len(grab.monitors):
                raise ValueError(f"экрана {monitor_no} нет, есть: {len(grab.monitors) - 1}")
            area = grab.monitors[monitor_no]
        else:
            area = {"left": region[0], "top": region[1], "width": region[2], "height": region[3]}
        step, t0, index = 1.0 / fps, time.monotonic(), 0
        while True:
            due = t0 + index * step
            if (wait := due - time.monotonic()) > 0:
                time.sleep(wait)
            shot = np.asarray(grab.grab(area))  # BGRA
            yield Frame(index=index, t=time.monotonic() - t0, image=np.ascontiguousarray(shot[:, :, :3]))
            index += 1
