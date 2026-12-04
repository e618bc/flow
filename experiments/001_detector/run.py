"""Эксперимент 001: какой детектор людей лучше на нашей камере.

Эталон — самая большая модель (YOLO11x) на полном разрешении кадра. Её рамки проверяет человек
по отчёту report.html. Остальные модели сравниваем с эталоном: полнота (по размеру людей),
точность, время на кадр на этом компьютере.

Запуск из корня репозитория:
    uv run python experiments/001_detector/run.py --out runs/exp001
"""

from __future__ import annotations

import argparse
import base64
import json
import time
from pathlib import Path

import cv2
import numpy as np

from flow.detection import PERSON, Detector
from flow.sources import read_frames

VIDEO_DIR = Path("/data/datasets/videos/bucharest_2026-12-04")
VIDEOS = [  # файл, во сколько начинается (часы от полуночи)
    (VIDEO_DIR / "victoriei_2026-12-04_0000_nfhbXC1XZTY.mp4", 0.0),
    (VIDEO_DIR / "victoriei_2026-12-04_1200_5MMJPzDV51I.mp4", 12.0 + 27 / 3600),
]
# днём часто (там люди), вечером и ночью реже
SAMPLE_HOURS = [8 + k / 6 for k in range(54)] + [18.0, 19.5, 21.0, 22.5, 1.0, 4.0]

TEACHER = ("weights/yolo11x.pt", (1088, 1920))
# (веса, вход, нарезка): «tile» — весь кадр плюс увеличенная область, где эталон видит мелких людей
STUDENTS = [(f"weights/{m}.pt", sz, False) for m in ("yolo11n", "yolo11s", "yolo26n", "yolo26s")
            for sz in ((384, 640), (544, 960), (736, 1280))]
STUDENTS += [(f"weights/{m}.pt", sz, True) for m, sz in (("yolo11s", (384, 640)), ("yolo26n", (384, 640)),
                                                         ("yolo26s", (384, 640)), ("yolo11s", (544, 960)))]
TEACHER_CONF = 0.35
STUDENT_CONF = 0.25
SIZE_BUCKETS = [(0, 40, "дальние (<40 px)"), (40, 80, "средние (40–80 px)"), (80, 10_000, "ближние (>80 px)")]


def sample_frames() -> list[tuple[float, np.ndarray]]:
    frames = []
    for hour in SAMPLE_HOURS:
        path, start_h = max((v for v in VIDEOS if v[1] <= hour), key=lambda v: v[1])
        offset = (hour - start_h) * 3600
        frame = next(read_frames(str(path), fps=1, start_s=offset, duration_s=2), None)
        if frame is not None:  # None — момент попал в пропуск между файлами
            frames.append((hour, frame.image))
    return frames


def load_or_compute_teacher(cache: Path) -> tuple[list[tuple[float, np.ndarray]], list[np.ndarray], float]:
    """Кадры и ответы эталона: считаются один раз (эталон медленный) и кладутся в кэш."""
    meta = cache / "teacher.json"
    if meta.exists():
        data = json.loads(meta.read_text(encoding="utf-8"))
        frames = [(h, cv2.imread(str(cache / f"{i:03d}.png"))) for i, h in enumerate(data["hours"])]
        return frames, [np.array(g, np.float32).reshape(-1, 4) for g in data["boxes"]], data["ms"]
    cache.mkdir(parents=True, exist_ok=True)
    frames = sample_frames()
    teacher, ms = timed(Detector(*TEACHER, conf=0.1), [img for _, img in frames])
    gts = [persons(d, TEACHER_CONF) for d in teacher]
    for i, (_, img) in enumerate(frames):
        cv2.imwrite(str(cache / f"{i:03d}.png"), img)
    meta.write_text(json.dumps({"hours": [h for h, _ in frames], "boxes": [g.tolist() for g in gts], "ms": ms}), encoding="utf-8")
    return frames, gts, ms


def auto_tile(gts: list[np.ndarray], shape: tuple, max_h: float = 80, margin: float = 0.03) -> list[float]:
    """Область, где эталон видит мелких людей (ниже max_h пикселей), с запасом — доли кадра."""
    H, W = shape[:2]
    small = np.concatenate([g[(g[:, 3] - g[:, 1]) < max_h] for g in gts if len(g)])
    x1, y1 = np.percentile(small[:, 0], 2) / W - margin, np.percentile(small[:, 1], 2) / H - margin
    x2, y2 = np.percentile(small[:, 2], 98) / W + margin, np.percentile(small[:, 3], 98) / H + margin
    return [round(float(v), 3) for v in (max(x1, 0), max(y1, 0), min(x2, 1), min(y2, 1))]


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def match(gt: np.ndarray, pred: np.ndarray, thr: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Жадное сопоставление по IoU: какие эталонные и какие предсказанные рамки нашли пару."""
    iou = iou_matrix(gt, pred)
    gt_hit, pred_hit = np.zeros(len(gt), bool), np.zeros(len(pred), bool)
    for i, j in sorted(np.argwhere(iou >= thr), key=lambda ij: -iou[ij[0], ij[1]]):
        if not gt_hit[i] and not pred_hit[j]:
            gt_hit[i] = pred_hit[j] = True
    return gt_hit, pred_hit


def persons(det, conf: float) -> np.ndarray:
    return det.xyxy[(det.cls == PERSON) & (det.conf >= conf)]


def timed(detector: Detector, images: list[np.ndarray]):
    detector(images[0])  # прогрев
    out, t0 = [], time.perf_counter()
    for img in images:
        out.append(detector(img))
    return out, 1000 * (time.perf_counter() - t0) / len(images)


def thumb(image: np.ndarray, gt: np.ndarray, gt_hit: np.ndarray, pred: np.ndarray, pred_hit: np.ndarray) -> str:
    img = image.copy()
    for box, hit in zip(gt, gt_hit):  # эталон: зелёный — найден, красный — пропущен
        cv2.rectangle(img, tuple(map(int, box[:2])), tuple(map(int, box[2:])), (60, 200, 60) if hit else (40, 40, 230), 2)
    for box, hit in zip(pred, pred_hit):  # лишнее у модели — синим
        if not hit:
            cv2.rectangle(img, tuple(map(int, box[:2])), tuple(map(int, box[2:])), (230, 120, 30), 2)
    img = cv2.resize(img, (960, 540), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])
    return base64.b64encode(buf.tobytes()).decode()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("runs/exp001"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    frames, gts, t_ms = load_or_compute_teacher(args.out / "cache")
    images = [img for _, img in frames]
    print(f"эталон: {sum(len(g) for g in gts)} людей на {len(images)} кадрах, {t_ms:.0f} мс/кадр", flush=True)
    tile = auto_tile(gts, images[0].shape)
    print(f"область нарезки (доли кадра): {tile}", flush=True)

    # строки, посчитанные раньше (прогон мог упасть), не пересчитываем
    rows_file = args.out / "rows.jsonl"
    rows = [json.loads(line) for line in rows_file.read_text(encoding="utf-8").splitlines()] if rows_file.exists() else []
    done = {r["model"] for r in rows}
    best_vis = {}
    for weights, sz, use_tile in STUDENTS:
        det = Detector(weights, imgsz=sz, conf=0.1, tiles=[tile] if use_tile else None)
        if det.name in done:
            continue
        preds, ms = timed(det, images)
        hits_by_bucket = {name: [0, 0] for *_, name in SIZE_BUCKETS}
        tp = fp = 0
        for gt, d in zip(gts, preds):
            pred = persons(d, STUDENT_CONF)
            gt_hit, pred_hit = match(gt, pred)
            tp += int(pred_hit.sum())
            fp += int((~pred_hit).sum())
            heights = gt[:, 3] - gt[:, 1] if len(gt) else np.zeros(0)
            for lo, hi, name in SIZE_BUCKETS:
                sel = (heights >= lo) & (heights < hi)
                hits_by_bucket[name][0] += int(gt_hit[sel].sum())
                hits_by_bucket[name][1] += int(sel.sum())
        total_hit = sum(h for h, _ in hits_by_bucket.values())
        total = sum(n for _, n in hits_by_bucket.values())
        row = {
            "model": det.name,
            "ms_per_frame": round(ms, 1),
            "recall": round(total_hit / max(total, 1), 3),
            "precision": round(tp / max(tp + fp, 1), 3),
            "recall_by_size": {k: round(h / max(n, 1), 3) for k, (h, n) in hits_by_bucket.items()},
            "people_by_size": {k: n for k, (_, n) in hits_by_bucket.items()},
        }
        if use_tile:
            row["tile"] = tile
        rows.append(row)
        best_vis[det.name] = preds
        with rows_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(json.dumps(row, ensure_ascii=False), flush=True)

    (args.out / "results.json").write_text(json.dumps({"teacher_ms": round(t_ms, 1), "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")

    # Отчёт для проверки глазами: эталон и самая быстрая модель с полнотой выше 0,8 (или самая полная)
    good = [r for r in rows if r["recall"] >= 0.75 and r["model"] in best_vis] or [r for r in rows if r["model"] in best_vis]
    shown = min(good, key=lambda r: r["ms_per_frame"])["model"]
    cards = []
    for (hour, img), gt, d in zip(frames, gts, best_vis[shown]):
        pred = persons(d, STUDENT_CONF)
        gt_hit, pred_hit = match(gt, pred)
        hh, mm = int(hour), int(round((hour % 1) * 60))
        cards.append(f'<figure><img src="data:image/jpeg;base64,{thumb(img, gt, gt_hit, pred, pred_hit)}">'
                     f"<figcaption>{hh:02d}:{mm:02d} — эталон {len(gt)}, найдено {int(gt_hit.sum())}, лишних {int((~pred_hit).sum())}</figcaption></figure>")
    table = "".join(
        f"<tr><td>{r['model']}</td><td>{r['ms_per_frame']}</td><td>{r['recall']}</td><td>{r['precision']}</td>"
        + "".join(f"<td>{v}</td>" for v in r["recall_by_size"].values()) + "</tr>"
        for r in sorted(rows, key=lambda r: r["ms_per_frame"])
    )
    heads = "".join(f"<th>полнота: {k}</th>" for *_, k in SIZE_BUCKETS)
    html = f"""<!doctype html><meta charset="utf-8"><title>Эксперимент 001: детектор</title>
<style>body{{font-family:sans-serif;margin:20px}} table{{border-collapse:collapse}} td,th{{border:1px solid #ccc;padding:4px 8px}}
figure{{display:inline-block;margin:6px}} img{{width:640px}}</style>
<h1>Эксперимент 001: детектор людей</h1>
<p>Эталон — YOLO11x на 1920×1088, порог {TEACHER_CONF}; модели — порог {STUDENT_CONF}. Время — один кадр за раз на Ryzen 5 5500, OpenVINO.</p>
<table><tr><th>модель@вход</th><th>мс/кадр</th><th>полнота</th><th>точность</th>{heads}</tr>{table}</table>
<h2>Проверь эталон: {shown} против эталона</h2>
<p>Зелёный — человек из эталона, модель его нашла. Красный — эталон есть, модель пропустила. Синий — модель нашла то, чего нет в эталоне.
Если эталон сам ошибается (пропустил человека или видит человека там, где его нет) — это важно, напиши время кадра.</p>
{''.join(cards)}"""
    (args.out / "report.html").write_text(html, encoding="utf-8")
    print("готово:", args.out / "report.html")


if __name__ == "__main__":
    main()
