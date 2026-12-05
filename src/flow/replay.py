"""Повторный трекинг по сохранённым детекциям: подбор параметров трекера и сшивания без нового прохода видео."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pandas as pd

from flow.detection import PERSON, Detections, pedestrians
from flow.tracking import PersonTracker, StitchConfig, Track, TrackerConfig


def load_person_frames(run_dir: Path, min_conf: float = 0.1, drop_in_vehicles: bool = True
                       ) -> tuple[list[tuple[float, Detections]], tuple[int, int]]:
    """Кадры прогона только с пешеходами (без сидящих в машинах) — для подбора трекера и сшивания."""
    frames, size = load_frames(run_dir, min_conf, person_only=False)
    return [(t, pedestrians(d, drop_in_vehicles)) for t, d in frames], size


def load_frames(run_dir: Path, min_conf: float = 0.1,
                person_only: bool = False) -> tuple[list[tuple[float, Detections]], tuple[int, int]]:
    """Все кадры прогона с сохранёнными детекциями (включая пустые кадры) и размер кадра."""
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    df = pd.read_parquet(run_dir / "detections.parquet")
    df = df[df.conf >= min_conf]
    if person_only:
        df = df[df.cls == PERSON]
    times = pd.read_parquet(run_dir / "detections.parquet", columns=["frame", "t"]).drop_duplicates("frame")
    by_frame = {f: g for f, g in df.groupby("frame")}
    frames = []
    # кадры без людей тоже нужны трекеру: по ним он понимает, что человек пропал
    all_frames = range(int(times.frame.min()), int(times.frame.max()) + 1) if len(times) else []
    t_of = dict(zip(times.frame, times.t))
    step = 1.0 / summary["fps"]
    last_t = None
    for f in all_frames:
        t = float(t_of.get(f, (last_t + step) if last_t is not None else 0.0))
        g = by_frame.get(f)
        if g is None:
            dets = Detections.empty()
        else:
            dets = Detections(g[["x1", "y1", "x2", "y2"]].to_numpy(np.float32), g.conf.to_numpy(np.float32),
                              g.cls.to_numpy(np.int32))
        frames.append((t, dets))
        last_t = t
    w, h = summary.get("frame_size", [1920, 1080])
    return frames, (w, h)


def retrack(
    frames: list[tuple[float, Detections]],
    size: tuple[int, int],
    tracker: TrackerConfig,
    stitch: StitchConfig,
    edit: Callable[[float, Detections], Detections] | None = None,
) -> list[Track]:
    """Трекинг заново; `edit` может менять детекции кадра (например, прятать человека)."""
    pt = PersonTracker(size[0], size[1], tracker, stitch)
    done: list[Track] = []
    for t, dets in frames:
        done += pt.update(t, edit(t, dets) if edit else dets)
    return done + pt.flush()


def iter_points(tracks: list[Track]) -> Iterator[tuple[int, float, float, float]]:
    for tr in tracks:
        for p in tr.points:
            x, y = p.foot
            yield tr.track_id, p.t, x, y


def retrack_run(run_dir: Path, tracker: TrackerConfig | None = None, stitch: StitchConfig | None = None) -> dict:
    """Пересчитать треки прогона по сохранённым детекциям с текущими настройками, с признаками.

    Исходный `tracks.jsonl` один раз сохраняется как `tracks_run.jsonl`. Видео не нужно.
    """
    from dataclasses import asdict

    from flow.pipeline import MIN_TRACK_POINTS, track_frame, track_record

    summary_path = run_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    tracker = tracker or TrackerConfig(fps=summary["fps"])
    stitch = stitch or StitchConfig()
    frames, (w, h) = load_frames(run_dir)
    pt = PersonTracker(w, h, tracker, stitch)
    done: list[Track] = []
    for t, dets in frames:
        done += track_frame(pt, t, dets)
    done += pt.flush()
    done = [tr for tr in done if len(tr.points) >= MIN_TRACK_POINTS]
    done.sort(key=lambda tr: tr.first.t)
    original = run_dir / "tracks.jsonl"
    backup = run_dir / "tracks_run.jsonl"
    if original.exists() and not backup.exists():
        original.rename(backup)
    with open(original, "w", encoding="utf-8") as f:
        for tr in done:
            f.write(json.dumps(track_record(tr, w, h, stitch.edge_margin)) + "\n")
    summary.update({"tracks": len(done), "stitched": pt.stats["stitched"], "raw_tracks": pt.stats["raw_tracks"],
                    "tracker": asdict(tracker), "stitch": asdict(stitch), "retracked": True})
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"run": str(run_dir), "tracks": len(done), "stitched": pt.stats["stitched"]}

