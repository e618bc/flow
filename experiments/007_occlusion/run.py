"""Эксперимент 007, цифры: какой детектор реже теряет людей за тонкими препятствиями (стволы, ветки).

Окно Бухареста 230–470 с (4 минуты): в нём кусок «двое расходятся у деревьев» (270 с), который человек
отметил «все плохо», и ручной подсчёт пересечений линии (273–453 с, эксперимент 005). Для каждого детектора —
полный прогон `flow run` на окне с одинаковыми трекером и сшиванием. Метрики:
- обрывов на учтённый трек — сколько концов треков посреди кадра (не в зонах камеры) — меньше лучше;
- маршрут целиком — доля учтённых треков, у которых вход и выход в зонах;
- ручной подсчёт: совпало с человеком / наших пересечений из 17 человеческих;
- мс на кадр на этой машине (параллельно шли другие задачи — сравнивать варианты между собой, не с 001).

    uv run python experiments/007_occlusion/run.py --video …/victoriei_1500_20min.mp4
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from flow.aggregate import FAR_H, Zones

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "005_count_check"))
from compare import crossings, match  # noqa: E402

CAMERA = Path("configs/cameras/bucharest_victoriei")
ANSWERS = HERE.parent / "005_count_check" / "answers_bucharest_0273.json"
START, DURATION = 230.0, 240.0
VARIANTS = {  # имя: (веса, вход детектора)
    "y26s_1280": ("weights/yolo26s.pt", "736x1280"),
    "y26s_1920": ("weights/yolo26s.pt", "1088x1920"),
    "y26m_1280": ("weights/yolo26m.pt", "736x1280"),
    "y26m_1920": ("weights/yolo26m.pt", "1088x1920"),
    "y11x_1920": ("weights/yolo11x.pt", "1088x1920"),
}


def metrics(run_dir: Path, zones: Zones, answers: dict) -> dict:
    tracks = [json.loads(x) for x in (run_dir / "tracks.jsonl").read_text(encoding="utf-8").splitlines() if x]
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    counted = [t for t in tracks if t.get("mode", "walking") == "walking" and max(p[3] for p in t["path"]) >= FAR_H]
    ends = [(zones.classify(t["appear"]), zones.classify(t["disappear"])) for t in counted]
    breaks = sum((a < 0) + (d < 0) for a, d in ends)
    complete = sum(a >= 0 and d >= 0 for a, d in ends)
    meta = answers["meta"]
    human = sorted((m["t"], m["d"]) for m in answers["marks"])
    ours = crossings(tracks, tuple(meta["line"]), meta["start_s"], meta["start_s"] + meta["duration_s"])
    hits = match(human, ours)
    return {"counted": len(counted), "breaks_per_track": round(breaks / max(len(counted), 1), 2),
            "complete": round(complete / max(len(counted), 1), 3), "stitches": summary.get("stitched"),
            "count": f"{hits}/{len(ours)} из {len(human)}", "ms_per_frame": summary.get("detector_ms_per_frame")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", type=Path, default=Path("runs/exp007"))
    ap.add_argument("--only", nargs="*", default=None, help="только эти варианты")
    args = ap.parse_args()
    cam = json.loads((CAMERA / "camera.json").read_text(encoding="utf-8"))
    zones, answers = Zones(cam["zones"], []), json.loads(ANSWERS.read_text(encoding="utf-8"))
    for name, (weights, imgsz) in VARIANTS.items():
        if args.only and name not in args.only:
            continue
        out = args.out / name
        if not (out / "summary.json").exists():  # прерванный эксперимент продолжается с места остановки
            subprocess.run([sys.executable, "-m", "flow.cli", "run", args.video, "--out", str(out), "--weights", weights,
                            "--imgsz", imgsz, "--start", str(START), "--duration", str(DURATION)], check=True)
        print(json.dumps({"variant": name, **metrics(out, zones, answers)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
