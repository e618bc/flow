"""Эксперимент 008: сшивание v2 — что из исследования действительно помогает.

Трекер одинаковый (ByteTrack 2 с, IoU 0,2 — эксперимент 006), меняется только сшивание. Метрики:
1. отметки человека (`003_stitching/review_m20.json`): склейки разных людей распались / верные целы;
2. искусственные разрывы 1–8 с на чистых треках: восстановлен / пришит чужой;
3. маршрут целиком — доля учтённых треков, у которых и вход, и выход в зонах камеры (`camera.json`);
4. ручной подсчёт пересечений линии (эксперимент 005): совпало из 17, лишние.

Зоны помех учатся по трекам: `--occlusion-from` — прогоны, по которым учить (по умолчанию сам m20,
то есть «в выборке»; честнее — другие часы той же камеры).

Запуск: uv run python experiments/008_stitching_v2/run.py runs/m20 --occlusion-from runs/day_sample/h07
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from flow.aggregate import FAR_H, Zones
from flow.replay import load_person_frames, retrack
from flow.tracking import StitchConfig, TrackerConfig, at_edge, learn_occlusion

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "003_stitching"))
sys.path.insert(0, str(HERE.parent / "005_count_check"))
from compare import crossings, match  # noqa: E402
from run import artificial_gaps, clean_tracks  # noqa: E402
from tune import pieces  # noqa: E402

GAPS_S = [1.0, 2.0, 3.0, 4.0, 6.0, 8.0]
CAMERA = Path("configs/cameras/bucharest_victoriei")
COUNT = HERE.parent / "005_count_check" / "answers_bucharest_0273.json"


def variants(occl: tuple[int, ...]) -> dict[str, StitchConfig]:
    v1 = StitchConfig()
    d = replace(v1, defer_s=1.0)
    ds = replace(d, symmetric=True)
    dsv = replace(ds, direction_veto=True)
    dsvr = replace(dsv, ratio_margin=0.1)
    dsvrs = replace(dsvr, no_stand_to_walk=True)
    allp = replace(dsvrs, perspective=True)
    return {
        "v1 — сейчас": v1,
        "отложенное 1 с": d,
        "+ симметричный прогноз": ds,
        "+ запрет встречного направления": dsv,
        "+ проверка отношения 0,1": dsvr,
        "+ стоявший не продолжается идущим": dsvrs,
        "+ перспектива": allp,
        "+ зоны помех до 10 с": replace(allp, occlusion_cells=occl),
        "v1 + только зоны помех": replace(v1, occlusion_cells=occl),
        "отношение 0,2 (строже)": replace(allp, ratio_margin=0.2),
    }


def record(tr, W: int, H: int) -> dict:
    def end(p):
        return {"x": p.foot[0] / W, "y": p.foot[1] / H, "h": p.h / H, "at_edge": at_edge(p, W, H, 0.01)}
    return {"t_start": tr.first.t, "t_end": tr.last.t, "appear": end(tr.first), "disappear": end(tr.last),
            "path": [[p.t, p.foot[0] / W, p.foot[1] / H, p.h / H] for p in tr.points]}


def load_records(dirs: list[Path]) -> list[dict]:
    return [json.loads(line) for d in dirs for line in (d / "tracks.jsonl").read_text(encoding="utf-8").splitlines() if line]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--occlusion-from", type=Path, nargs="*", default=None)
    ap.add_argument("--only", default="")
    ap.add_argument("--min-events", type=int, default=5, help="сколько пропаж в клетке, чтобы считать её помехой")
    args = ap.parse_args()

    summary = json.loads((args.run_dir / "summary.json").read_text(encoding="utf-8"))
    tcfg = TrackerConfig(fps=summary["fps"])
    frames, size = load_person_frames(args.run_dir)
    W, H = size
    answers = json.loads((HERE.parent / "003_stitching" / "review_m20.json").read_text(encoding="utf-8"))["answers"]
    orig_file = args.run_dir / "tracks_run.jsonl"
    orig = {str(t["track_id"]): t for t in map(json.loads, orig_file.open(encoding="utf-8"))}
    zones = Zones(json.loads((CAMERA / "camera.json").read_text(encoding="utf-8"))["zones"], [])
    count = json.loads(COUNT.read_text(encoding="utf-8"))
    t0c = count["meta"]["start_s"]
    human_cross = sorted((m["t"], m["d"]) for m in count["marks"])

    occl_src = args.occlusion_from or [args.run_dir]
    occl = learn_occlusion(load_records(occl_src), min_events=args.min_events)
    print(f"зоны помех: {len(occl)} клеток, выучены по {', '.join(str(d) for d in occl_src)}", flush=True)
    chosen = clean_tracks(retrack(frames, size, tcfg, StitchConfig()), 8.0, 40)

    rows = []
    for name, st in variants(occl).items():
        if args.only and args.only not in name:
            continue
        t_start = time.time()
        out = [t for t in retrack(frames, size, tcfg, st) if len(t.points) >= 3]
        sec = time.time() - t_start
        index, span = defaultdict(list), {}
        for tr in out:
            span[tr.track_id] = (tr.first.t, tr.last.t)
            for p in tr.points:
                index[round(p.t, 2)].append((p.foot, tr.track_id))
        human = {"merged_split": 0, "merged_total": 0, "ok_whole": 0, "ok_total": 0}
        for tid, verdict in answers.items():
            ids, _ = pieces(orig[tid], index, W, H)
            if verdict == "merged":
                human["merged_total"] += 1
                human["merged_split"] += len(ids) >= 2
            elif verdict == "ok":
                human["ok_total"] += 1
                human["ok_whole"] += len(ids) == 1
        recs = [record(t, W, H) for t in out]
        counted = [r for r in recs if max(p[3] for p in r["path"]) >= FAR_H]
        complete = sum(zones.classify(r["appear"]) >= 0 and zones.classify(r["disappear"]) >= 0 for r in counted)
        ours = crossings(recs, tuple(count["meta"]["line"]), t0c, t0c + count["meta"]["duration_s"])
        hits = match(human_cross, ours)
        gaps, tested = artificial_gaps(frames, size, tcfg, chosen, st, GAPS_S)
        row = {"variant": name, "tracks": len(out), "counted": len(counted),
               "complete": round(complete / max(len(counted), 1), 3),
               "stitches": sum(len(t.stitch_gaps) for t in out), "human": human, "artificial": gaps, "tested": tested,
               "count": {"human": len(human_cross), "ours": len(ours), "matched": hits}, "retrack_s": round(sec, 1),
               "stitch": {k: v for k, v in asdict(st).items() if k != "occlusion_cells"}}
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    (args.run_dir / "exp008.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\nВариант | треков | учтено | маршрут целиком | сшиваний | склейки распались | верные целы | "
          + " | ".join(f"{g:.0f} с" for g in GAPS_S) + " | подсчёт (совпало/наших)")
    for r in rows:
        h, c = r["human"], r["count"]
        cells = " | ".join(f"{r['artificial'][f'{g:.0f} с']['recovered']:.0%}/{r['artificial'][f'{g:.0f} с']['wrong']:.0%}"
                           for g in GAPS_S)
        print(f"{r['variant']} | {r['tracks']} | {r['counted']} | {r['complete']:.0%} | {r['stitches']} | "
              f"{h['merged_split']}/{h['merged_total']} | {h['ok_whole']}/{h['ok_total']} | {cells} | {c['matched']}/{c['ours']}")


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
