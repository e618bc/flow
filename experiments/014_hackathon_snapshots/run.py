"""Эксперимент 014: детектор на снимках датасета хакатона (кадр раз в 2 часа, месяц, на камеру 360 снимков).

Треков по таким снимкам не построить, но можно посчитать, сколько людей (велосипедов, машин…) в кадре
в каждый снимок, и собрать профиль по времени суток и дням недели, плюс где в кадре стоят люди.
Результат — по строке на снимок в runs/hackathon/<камера>.jsonl; прерванный прогон продолжается.

    uv run python experiments/014_hackathon_snapshots/run.py --cameras cam174 cam385 ...
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import cv2

from flow.detection import COCO_CLASSES, Detector, people_in_vehicles

FRAMES = Path("/data/datasets/frames")
OUT = Path("runs/hackathon")
KEEP_CONF = 0.25  # храним с запасом; порог счёта выбирается в отчёте


def snapshot_time(path: Path) -> str:
    # 112_2026_10_26_12_00_27.jpeg → 2026-10-26T12:00:27
    _, y, mo, d, h, mi, s = path.stem.split("_")
    return datetime(int(y), int(mo), int(d), int(h), int(mi), int(s)).isoformat()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cameras", nargs="*", help="папки в /data/datasets/frames; по умолчанию все")
    ap.add_argument("--weights", default="weights/yolo26s.pt")
    ap.add_argument("--imgsz", default="736x1280")
    args = ap.parse_args()
    h, w = (int(v) for v in args.imgsz.split("x"))
    det = Detector(args.weights, imgsz=(h, w))
    OUT.mkdir(parents=True, exist_ok=True)
    cams = args.cameras or sorted(p.name for p in FRAMES.iterdir() if p.is_dir())
    for cam in cams:
        out = OUT / f"{cam}.jsonl"
        done = {json.loads(line)["file"] for line in out.open(encoding="utf-8")} if out.exists() else set()
        files = sorted((FRAMES / cam).glob("*.jpeg"))
        t0, n = time.perf_counter(), 0
        with out.open("a", encoding="utf-8") as f:
            for p in files:
                if p.name in done:
                    continue
                img = cv2.imread(str(p))
                if img is None:
                    continue
                d = det(img)
                keep = d.conf >= KEEP_CONF
                seated = people_in_vehicles(d)
                H, W = img.shape[:2]
                rows = [[COCO_CLASSES.get(int(c), str(int(c))), round(float(s), 3),
                         round(float((b[0] + b[2]) / 2 / W), 4), round(float(b[3] / H), 4), round(float((b[3] - b[1]) / H), 4),
                         bool(v)]
                        for c, s, b, v, k in zip(d.cls, d.conf, d.xyxy, seated, keep) if k]
                f.write(json.dumps({"file": p.name, "time": snapshot_time(p), "size": [W, H], "dets": rows},
                                   ensure_ascii=False) + "\n")
                n += 1
        dt = time.perf_counter() - t0
        print(f"{cam}: снимков {len(files)}, новых {n}, {dt / max(n, 1) * 1000:.0f} мс на снимок", flush=True)


if __name__ == "__main__":
    main()
