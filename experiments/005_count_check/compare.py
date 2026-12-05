"""Эксперимент 005: сравнить ручной подсчёт пересечений линии с пересечениями наших треков.

    uv run python experiments/005_count_check/compare.py answers.json runs/m20

answers.json — то, что скопировала страница подсчёта. Пересечения треков считаются по путям
(ступни человека) в tracks.jsonl прогона; направление — по движению вдоль оси x при пересечении.
События сопоставляются по времени (±2 с, в одном направлении).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

TOL_S = 2.0


def crossings(tracks: list[dict], line: tuple, t0: float, t1: float, modes=("walking",)) -> list[tuple[float, str]]:
    (x1, y1, x2, y2) = line
    out = []

    def side(x, y):
        return (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)

    for tr in tracks:
        if tr.get("mode", "walking") not in modes:
            continue
        p = tr["path"]
        for a, b in zip(p, p[1:]):
            sa, sb = side(a[1], a[2]), side(b[1], b[2])
            if sa == 0 or sa * sb > 0:
                continue
            k = sa / (sa - sb)  # точка пересечения прямой должна лежать на отрезке линии
            x, y = a[1] + k * (b[1] - a[1]), a[2] + k * (b[2] - a[2])
            u = ((x - x1) * (x2 - x1) + (y - y1) * (y2 - y1)) / ((x2 - x1) ** 2 + (y2 - y1) ** 2)
            t = a[0] + k * (b[0] - a[0])
            if 0 <= u <= 1 and t0 <= t <= t1:
                out.append((t - t0, "right" if b[1] > a[1] else "left"))
    return sorted(out)


def match(human: list[tuple[float, str]], ours: list[tuple[float, str]]) -> int:
    used, hits = set(), 0
    for t, d in human:
        best = min((abs(t - u), j) for j, (u, e) in enumerate(ours) if e == d and j not in used and abs(t - u) <= TOL_S) \
            if any(e == d and j not in used and abs(t - u) <= TOL_S for j, (u, e) in enumerate(ours)) else None
        if best:
            used.add(best[1])
            hits += 1
    return hits


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("answers", type=Path)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--tracks", default="tracks.jsonl", help="какой файл треков прогона сравнивать")
    args = ap.parse_args()
    ans = json.loads(args.answers.read_text(encoding="utf-8"))
    meta, marks = ans["meta"], ans["marks"]
    t0 = meta["start_s"]
    t1 = t0 + min(ans.get("watched_s", meta["duration_s"]), meta["duration_s"])
    tracks = [json.loads(line) for line in (args.run_dir / args.tracks).read_text(encoding="utf-8").splitlines() if line]
    human = sorted((m["t"], m["d"]) for m in marks)
    ours = crossings(tracks, tuple(meta["line"]), t0, t1)
    hits = match(human, ours)
    res = {"watched_s": round(t1 - t0, 1),
           "human": {"left": sum(d == "left" for _, d in human), "right": sum(d == "right" for _, d in human), "total": len(human)},
           "ours": {"left": sum(d == "left" for _, d in ours), "right": sum(d == "right" for _, d in ours), "total": len(ours)},
           "matched_events": hits,
           "recall": round(hits / max(len(human), 1), 3), "precision": round(hits / max(len(ours), 1), 3),
           "count_error": round((len(ours) - len(human)) / max(len(human), 1), 3)}
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
