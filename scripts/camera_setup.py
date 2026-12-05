"""Подготовка новой камеры: фон без людей и карта сцены (тротуар, дорога, здания, зелень).

    uv run --with transformers python scripts/camera_setup.py --camera configs/cameras/kabukicho2 \
        --video …/kabukicho2_2026-12-04_0600jst.mp4 --start 28800 --minutes 60

- background.jpg — медиана 31 кадра за указанный интервал видео: прохожие и машины исчезают;
- scene.png — карта сцены по фону: Mask2Former Swin-L (ADE20K), 7 классов, как в эксперименте 002
  (там же проверка человеком: годится на 12 камерах из 13). Делается один раз на камеру, ~20 с на процессоре.
Зоны входа и выхода рисуются вручную в camera.json (см. configs/cameras/*/camera.json).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "002_scene_segmentation"))


def median_background(video: str, start_s: float, minutes: float, n: int = 31) -> np.ndarray:
    cap = cv2.VideoCapture(video)
    frames = []
    for k in range(n):
        cap.set(cv2.CAP_PROP_POS_MSEC, (start_s + minutes * 60 * (k + 0.5) / n) * 1000)
        ok, img = cap.read()
        if ok:
            frames.append(img)
    cap.release()
    if not frames:
        sys.exit(f"не удалось прочитать кадры из {video}")
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=Path, required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--start", type=float, default=0.0, help="с какой секунды файла брать кадры для фона")
    ap.add_argument("--minutes", type=float, default=60.0)
    ap.add_argument("--no-scene", action="store_true", help="только фон")
    args = ap.parse_args()

    bg = median_background(args.video, args.start, args.minutes)
    h, w = bg.shape[:2]
    small = cv2.resize(bg, (1600, round(h * 1600 / w)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(args.camera / "background.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"фон: {args.camera / 'background.jpg'}")
    if args.no_scene:
        return
    from PIL import Image
    from run import MODELS, Segmenter  # эксперимент 002

    seg = Segmenter(MODELS["mask2former_swinl_ade"])
    img = Image.fromarray(cv2.cvtColor(bg, cv2.COLOR_BGR2RGB))
    raw = seg.predict(img, (540, 960))
    scene = seg.lut[raw]
    cv2.imwrite(str(args.camera / "scene.png"), scene)
    print(f"карта сцены: {args.camera / 'scene.png'}; доли классов:",
          {i: round(float((scene == i).mean()), 3) for i in range(7)})


if __name__ == "__main__":
    main()
