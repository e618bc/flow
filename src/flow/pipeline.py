"""Конвейер: источник → детектор → трекер со сшиванием → законченные треки.

Работает кадр за кадром и годится для живого потока. Пишет в папку прогона:
- `tracks.jsonl` — по строке на законченный трек: появление, исчезновение, длительность, путь;
- `detections.parquet` — все детекции с низким порогом (чтобы подбирать пороги без нового прогона);
- `summary.json` — параметры, скорость, счётчики;
- `overlay.mp4` — видео с наложением для проверки глазами (по флагу).
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from flow.attributes import associate, summarize
from flow.detection import COCO_CLASSES, PERSON, Detections, Detector
from flow.sources import read_frames
from flow.tracking import PersonTracker, StitchConfig, Track, TrackerConfig, at_edge

MIN_TRACK_POINTS = 3  # короче — шум, в результаты не пишем


@dataclass
class RunConfig:
    uri: str
    out_dir: Path
    fps: float = 5.0
    weights: str = "weights/yolo26s.pt"
    imgsz: tuple[int, int] = (736, 1280)
    tiles: list[tuple[float, float, float, float]] = field(default_factory=list)
    start_s: float = 0.0
    duration_s: float | None = None
    start_wall: datetime | None = None
    render: bool = False
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    stitch: StitchConfig = field(default_factory=StitchConfig)


def track_record(tr: Track, width: int, height: int, margin: float) -> dict:
    """Трек в виде записи. Координаты — доли кадра (0…1), не зависят от разрешения потока."""

    def point(p):
        x, y = p.foot
        return {"x": round(x / width, 4), "y": round(y / height, 4), "h": round(p.h / height, 4),
                "at_edge": at_edge(p, width, height, margin)}

    first, last = tr.first, tr.last
    return {
        "track_id": tr.track_id,
        "t_start": round(first.t, 2),
        "t_end": round(last.t, 2),
        "duration_s": round(last.t - first.t, 2),
        "n_points": len(tr.points),
        "stitches": len(tr.stitch_gaps),
        "stitch_gaps_s": [round(g, 2) for g in tr.stitch_gaps],
        "mean_conf": round(float(np.mean([p.conf for p in tr.points])), 3),
        **summarize(tr.objects, len(tr.points)),
        "appear": point(first),
        "disappear": point(last),
        # путь: время, ступни (x, y) и высота рамки — всё в долях кадра
        "path": [[round(p.t, 2), round(p.foot[0] / width, 4), round(p.foot[1] / height, 4), round(p.h / height, 4)]
                 for p in tr.points],
    }


def track_frame(tracker: PersonTracker, t: float, dets: Detections) -> list[Track]:
    """Один кадр: люди — в трекер, объекты (велосипед, зонт…) — к людям. Возвращает законченные треки."""
    done = tracker.update(t, dets.select(dets.cls == PERSON))
    visible = {tid: tr.last for tid, tr in tracker.active.items() if tr.last.t == t}
    for tid, labels in associate(visible, dets).items():
        tracker.active[tid].objects.update(labels)
    return done


class _DetectionLog:
    SCHEMA = pa.schema([("frame", pa.int32()), ("t", pa.float32()), ("cls", pa.int16()), ("conf", pa.float32()),
                        ("x1", pa.float32()), ("y1", pa.float32()), ("x2", pa.float32()), ("y2", pa.float32())])

    def __init__(self, path: Path):
        self.writer = pq.ParquetWriter(path, self.SCHEMA)
        self.rows: list[tuple] = []

    def add(self, frame: int, t: float, dets) -> None:
        for (x1, y1, x2, y2), c, k in zip(dets.xyxy, dets.conf, dets.cls):
            self.rows.append((frame, t, int(k), float(c), float(x1), float(y1), float(x2), float(y2)))
        if len(self.rows) > 50_000:
            self.flush()

    def flush(self) -> None:
        if self.rows:
            cols = list(zip(*self.rows))
            self.writer.write_table(pa.table({n: c for n, c in zip(self.SCHEMA.names, cols)}, schema=self.SCHEMA))
            self.rows.clear()

    def close(self) -> None:
        self.flush()
        self.writer.close()


def run(cfg: RunConfig) -> dict:
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    detector = Detector(cfg.weights, imgsz=cfg.imgsz, tiles=cfg.tiles)
    det_log = _DetectionLog(cfg.out_dir / "detections.parquet")
    tracks_file = open(cfg.out_dir / "tracks.jsonl", "w", encoding="utf-8")
    tracker = overlay = None
    width = height = 0
    n_frames = n_tracks = n_short = 0
    t_detect = 0.0
    wall0 = time.perf_counter()
    last_t = 0.0

    def emit(done: list[Track]) -> None:
        nonlocal n_tracks, n_short
        for tr in done:
            if len(tr.points) < MIN_TRACK_POINTS:
                n_short += 1
                continue
            tracks_file.write(json.dumps(track_record(tr, width, height, cfg.stitch.edge_margin)) + "\n")
            n_tracks += 1

    for frame in read_frames(cfg.uri, cfg.fps, cfg.start_s, cfg.duration_s, cfg.start_wall):
        if tracker is None:
            height, width = frame.image.shape[:2]
            tracker = PersonTracker(width, height, cfg.tracker, cfg.stitch)
            if cfg.render:
                from flow.render import OverlayWriter

                overlay = OverlayWriter(cfg.out_dir / "overlay.mp4", cfg.fps, width)
        t0 = time.perf_counter()
        dets = detector(frame.image)
        t_detect += time.perf_counter() - t0
        det_log.add(frame.index, frame.t, dets)
        done = track_frame(tracker, frame.t, dets)
        emit(done)
        if overlay is not None:
            overlay.finished(done)
            clock = frame.wall_time.strftime("%H:%M:%S") if frame.wall_time else f"{frame.t:7.1f} s"
            caption = f"{clock}   active: {len(tracker.active)}   tracks: {n_tracks}   stitched: {tracker.stats['stitched']}"
            overlay.write(frame.image, frame.t, list(tracker.active.values()), caption)
        n_frames += 1
        last_t = frame.t

    if tracker is not None:
        emit(tracker.flush())
    tracks_file.close()
    det_log.close()
    if overlay is not None:
        overlay.close()

    elapsed = time.perf_counter() - wall0
    video_s = last_t - cfg.start_s
    summary = {
        "uri": cfg.uri,
        "start_s": cfg.start_s,
        "frame_size": [width, height],
        "detector": detector.name,
        "tiles": [list(t) for t in cfg.tiles],
        "device": detector.device,
        "fps": cfg.fps,
        "frames": n_frames,
        "video_seconds": round(video_s, 1),
        "processing_seconds": round(elapsed, 1),
        "realtime_factor": round(video_s / elapsed, 2) if elapsed else None,
        "detector_ms_per_frame": round(1000 * t_detect / max(n_frames, 1), 1),
        "tracks": n_tracks,
        "short_tracks_dropped": n_short,
        "raw_tracks": tracker.stats["raw_tracks"] if tracker else 0,
        "stitched": tracker.stats["stitched"] if tracker else 0,
        "classes": {str(k): v for k, v in COCO_CLASSES.items()},
        "tracker": asdict(cfg.tracker),
        "stitch": asdict(cfg.stitch),
        "start_wall": cfg.start_wall.isoformat() if cfg.start_wall else None,
    }
    (cfg.out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
