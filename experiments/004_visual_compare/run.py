"""Эксперимент 004: сравнение вариантов глазами на показательных кусках видео.

Куски выбираются по готовому прогону (`flow run`): где больше всего людей одновременно, где чаще
всего рвутся треки, где люди вдали (верх кадра), где кто-то едет на велосипеде или мотоцикле.

Два сравнения:
1. детектор — YOLO26n на входе 640, YOLO26s на 960 и YOLO26s на 1280;
2. сшивание обрывов — выключено, до 4 с, до 6 с (детектор один, детекции общие).

Запуск:
    uv run python experiments/004_visual_compare/run.py \
        --video /data/datasets/videos/bucharest_2026-12-04/clips/victoriei_1500_20min.mp4 \
        --run runs/m20 --start-wall 2026-12-04T15:00:27 --out runs/compare
Открыть runs/compare/index.html.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from flow.validation.compare import Clip, Comparison, Variant, build
from flow.tracking import StitchConfig

CLIP_S = 20.0


def pick_clips(tracks: list[dict], duration: float, n_per_kind: int = 1) -> list[Clip]:
    """Показательные непересекающиеся куски по трекам прогона."""
    starts = [s for s in range(0, int(duration - CLIP_S), 5)]

    def in_window(t: float, s: float) -> bool:
        return s <= t < s + CLIP_S

    def busy(s):  # сколько треков в окне
        return sum(1 for tr in tracks if tr["t_start"] < s + CLIP_S and tr["t_end"] > s)

    def breaks(s):  # разрывы внутри треков (сшитые) и треки, начавшиеся или кончившиеся не у края
        gaps = sum(1 for tr in tracks for a, b in zip(tr["path"], tr["path"][1:]) if b[0] - a[0] > 0.5 and in_window(b[0], s))
        cuts = sum(1 for tr in tracks for key, t in (("appear", tr["t_start"]), ("disappear", tr["t_end"]))
                   if not tr[key]["at_edge"] and in_window(t, s))
        return gaps + cuts

    def far(s):  # точки треков в верхней трети кадра — люди вдали
        return sum(1 for tr in tracks for p in tr["path"] if p[2] < 0.33 and in_window(p[0], s))

    def rides(s):
        return sum(1 for tr in tracks if tr.get("mode", "walking") != "walking"
                   and tr["t_start"] < s + CLIP_S and tr["t_end"] > s)

    kinds = [("busy", busy, "больше всего людей одновременно"),
             ("breaks", breaks, "чаще всего рвутся треки"),
             ("far", far, "много людей вдали, вверху кадра"),
             ("ride", rides, "кто-то едет на велосипеде или мотоцикле")]
    chosen: list[Clip] = []
    for key, score, note in kinds:
        for _ in range(n_per_kind):
            free = [s for s in starts if all(abs(s - c.start_s) >= CLIP_S for c in chosen)]
            if not free:
                break
            best = max(free, key=score)
            if score(best) == 0:
                break
            chosen.append(Clip(f"{key}_{best:04d}", float(best), CLIP_S, note))
    return sorted(chosen, key=lambda c: c.start_s)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--run", type=Path, required=True, help="прогон flow run, по которому выбираем куски")
    ap.add_argument("--start-wall", default=None)
    ap.add_argument("--out", type=Path, default=Path("runs/compare"))
    args = ap.parse_args()

    tracks = [json.loads(line) for line in (args.run / "tracks.jsonl").read_text(encoding="utf-8").splitlines()]
    summary_file = args.run / "summary.json"  # его нет, пока прогон не закончен: тогда берём то, что уже есть
    summary = json.loads(summary_file.read_text(encoding="utf-8")) if summary_file.exists() else {"fps": 5.0}
    end = summary["start_s"] + summary["video_seconds"] if "video_seconds" in summary else max(t["t_end"] for t in tracks)
    clips = pick_clips(tracks, end)
    for c in clips:
        print(f"кусок {c.key}: {c.note}", flush=True)

    big = dict(weights="weights/yolo26s.pt", imgsz=(736, 1280))
    detector = Comparison(
        "detector", "1. Детектор: точность против скорости",
        "Какой детектор брать. Справа самый точный по замеру (эксперимент 001), но в 2–4 раза медленнее. "
        "Смотри: пропущенных людей (особенно вдали), рамки на столбах и тенях, рвущиеся номера.",
        [Variant("y26n_640", "YOLO26n, вход 640 — самый быстрый (~40 мс/кадр на процессоре)",
                 weights="weights/yolo26n.pt", imgsz=(384, 640)),
         Variant("y26s_960", "YOLO26s, вход 960 (~80 мс/кадр)", weights="weights/yolo26s.pt", imgsz=(544, 960)),
         Variant("y26s_1280", "YOLO26s, вход 1280 — сейчас основной (~165 мс/кадр)", **big)],
        clips)
    stitching = Comparison(
        "stitching", "2. Сшивание оборванных треков",
        "Нужно ли сшивание и какой длины разрывы сшивать. Детектор у всех один (YOLO26s, 1280). "
        "Смотри: один человек — один номер от входа до выхода? Не склеились ли двое разных людей в один номер?",
        [Variant("no_stitch", "без сшивания", stitch=StitchConfig(enabled=False), **big),
         Variant("stitch_4s", "сшивание разрывов до 4 с — сейчас основное", stitch=StitchConfig(max_gap_s=4.0), **big),
         Variant("stitch_6s", "сшивание разрывов до 6 с", stitch=StitchConfig(max_gap_s=6.0), **big)],
        clips)
    start_wall = datetime.fromisoformat(args.start_wall) if args.start_wall else None
    print(build(args.video, [detector, stitching], args.out, fps=summary["fps"], start_wall=start_wall))


if __name__ == "__main__":
    main()
