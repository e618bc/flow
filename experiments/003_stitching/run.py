"""Эксперимент 003: как хорошо сшиваются оборванные треки.

Правильных ответов для настоящих обрывов нет, поэтому делаем обрывы сами: берём хорошие длинные
треки из прогона и прячем человека на 1–4 секунды посреди трека (как будто его заслонило дерево).
Потом заново запускаем трекер по сохранённым детекциям и смотрим, что вышло:
- «восстановлен» — до и после разрыва один трек;
- «склеен с чужим» — после разрыва человек попал в трек другого человека;
- «не сшит» — трек распался на два.

Запуск: uv run python experiments/003_stitching/run.py runs/<прогон>
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from flow.detection import Detections
from flow.replay import load_person_frames, retrack
from flow.tracking import StitchConfig, Track, TrackerConfig

GAPS_S = [1.0, 2.0, 3.0, 4.0]
MARGIN_S = 8.0  # сколько видео до и после трека берём в повторный трекинг


def clean_tracks(tracks: list[Track], min_duration: float, max_n: int, seed: int = 0) -> list[Track]:
    good = [t for t in tracks if t.last.t - t.first.t >= min_duration and not t.stitch_gaps
            and np.mean([p.conf for p in t.points]) >= 0.5]
    rng = np.random.default_rng(seed)
    if len(good) > max_n:
        good = [good[i] for i in sorted(rng.choice(len(good), max_n, replace=False))]
    return good


def owner(tracks: list[Track], t: float, foot: tuple[float, float], tol: float) -> int | None:
    """Какой выходной трек содержит точку (t, foot)."""
    for tr in tracks:
        for p in tr.points:
            if abs(p.t - t) < 1e-3 and np.hypot(p.foot[0] - foot[0], p.foot[1] - foot[1]) < tol:
                return tr.track_id
    return None


def artificial_gaps(frames, size, tcfg: TrackerConfig, chosen: list[Track], st: StitchConfig,
                    gaps: list[float]) -> tuple[dict, dict]:
    """Прячем человека посреди чистого трека на gap секунд и смотрим, что сделает трекер со сшивателем."""
    results = {g: {"recovered": 0, "wrong": 0, "missed": 0} for g in gaps}
    tested = {g: 0 for g in gaps}
    W, H = size
    for tr in chosen:
        window = [(t, d) for t, d in frames if tr.first.t - MARGIN_S <= t <= tr.last.t + MARGIN_S]
        # разрыв ставим там, где человек далеко от краёв кадра: у края сшивание отключено намеренно
        inner = [p for p in tr.points if p.x1 > 0.05 * W and p.x2 < 0.95 * W and p.y1 > 0.05 * H and p.y2 < 0.95 * H]
        if not inner:
            continue
        mid = min(inner, key=lambda p: abs(p.t - (tr.first.t + tr.last.t) / 2)).t
        for gap in gaps:
            g0, g1 = mid - gap / 2, mid + gap / 2
            hidden = {round(p.t, 3): p for p in tr.points if g0 <= p.t <= g1}
            pre_pts = [p for p in tr.points if p.t < g0]
            # точка «после» — через секунду после разрыва: новому треку нужно пару кадров на подтверждение
            post_pts = [p for p in tr.points if p.t > g1 + 1.0]
            if not pre_pts or not post_pts:
                continue
            tested[gap] += 1
            before = max(pre_pts, key=lambda p: p.t)
            after = min(post_pts, key=lambda p: p.t)

            def edit(t: float, d: Detections, hidden=hidden) -> Detections:
                p = hidden.get(round(t, 3))
                if p is None or len(d.conf) == 0:
                    return d
                fx, fy = p.foot
                feet = np.stack([(d.xyxy[:, 0] + d.xyxy[:, 2]) / 2, d.xyxy[:, 3]], 1)
                dist = np.hypot(feet[:, 0] - fx, feet[:, 1] - fy)
                keep = np.ones(len(d.conf), bool)
                keep[int(np.argmin(dist))] = dist.min() > 0.3 * p.h  # прячем ближайшую рамку
                return d.select(keep)

            out = retrack(window, size, tcfg, st, edit)
            tol = 0.15 * before.h
            pre, post = owner(out, before.t, before.foot, tol), owner(out, after.t, after.foot, tol)
            if pre is not None and pre == post:
                verdict = "recovered"
            else:
                post_track = next((o for o in out if o.track_id == post), None)
                started_before = post_track is not None and post_track.first.t < g0 - 1e-6
                verdict = "wrong" if started_before else "missed"
            results[gap][verdict] += 1
    table = {f"{g:.0f} с": {k: round(v / max(tested[g], 1), 3) for k, v in r.items()} for g, r in results.items()}
    return table, {f"{g:.0f} с": n for g, n in tested.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--max-tracks", type=int, default=40)
    ap.add_argument("--min-duration", type=float, default=8.0)
    args = ap.parse_args()

    summary = json.loads((args.run_dir / "summary.json").read_text(encoding="utf-8"))
    tcfg = TrackerConfig(fps=summary["fps"])
    frames, size = load_person_frames(args.run_dir)
    base = retrack(frames, size, tcfg, StitchConfig())
    chosen = clean_tracks(base, args.min_duration, args.max_tracks)
    print(f"треков в прогоне: {len(base)}, выбрано чистых длинных: {len(chosen)}", flush=True)

    table = {}
    for mode, st in (("stitch", StitchConfig()), ("no_stitch", replace(StitchConfig(), enabled=False))):
        table[mode], tested = artificial_gaps(frames, size, tcfg, chosen, st, GAPS_S)
    out = {"run": str(args.run_dir), "cuts_tested": tested, "results": table, "stitch_config": StitchConfig().__dict__}
    print(json.dumps(out, ensure_ascii=False, indent=2))
    (args.run_dir / "exp003_stitching.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
