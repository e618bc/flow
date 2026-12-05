"""Подготовка камеры один раз: фон без людей и карта сцены (тротуар, дорога, здания, зелень).

- фон — медиана кадров за интервал видео: прохожие и машины исчезают;
- карта сцены — Mask2Former Swin-L (ADE20K), 7 классов. Выбрана в эксперименте 002: годится на 12 камерах из 13
  по проверке человеком. Нужен пакет transformers (`uv sync --extra scene`), веса ~800 МБ скачаются сами,
  ~20 с на процессоре.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

SCENE_CLASSES = ["other", "road", "walkable", "building", "door", "vegetation", "vehicle"]
SCENE_INDEX = {name: i for i, name in enumerate(SCENE_CLASSES)}
# классы ADE20K → класс сцены; всего, чего нет в таблице, — other
ADE_TO_SCENE = {
    "road": "road", "dirt track": "road", "runway": "road",
    "sidewalk": "walkable", "floor": "walkable", "path": "walkable",
    "stairs": "walkable", "stairway": "walkable", "step": "walkable",
    "building": "building", "house": "building", "skyscraper": "building", "wall": "building",
    "hovel": "building", "tower": "building", "windowpane": "building", "column": "building",
    "booth": "building", "awning": "building", "canopy": "building", "trade name": "building",
    "door": "door", "screen door": "door",
    "tree": "vegetation", "grass": "vegetation", "plant": "vegetation", "flower": "vegetation",
    "palm": "vegetation", "field": "vegetation",
    "car": "vehicle", "bus": "vehicle", "truck": "vehicle", "van": "vehicle",
    "minibike": "vehicle", "bicycle": "vehicle",
}
MODEL_REPO = "facebook/mask2former-swin-large-ade-semantic"


def median_background(video: str | Path, start_s: float = 0.0, minutes: float = 10.0, n: int = 31) -> np.ndarray:
    cap = cv2.VideoCapture(str(video))
    frames = []
    for k in range(n):
        cap.set(cv2.CAP_PROP_POS_MSEC, (start_s + minutes * 60 * (k + 0.5) / n) * 1000)
        ok, img = cap.read()
        if ok:
            frames.append(img)
    cap.release()
    if not frames:
        raise RuntimeError(f"не удалось прочитать кадры из {video}")
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def save_background(camera_dir: Path, video: str | Path, start_s: float = 0.0, minutes: float = 10.0) -> np.ndarray:
    bg = median_background(video, start_s, minutes)
    h, w = bg.shape[:2]
    small = cv2.resize(bg, (1600, round(h * 1600 / w)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(camera_dir / "background.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return bg


def scene_map(bgr: np.ndarray, out_hw: tuple[int, int] = (540, 960), short_side: int = 640) -> np.ndarray:
    """Карта классов сцены (индексы SCENE_CLASSES) размером out_hw."""
    import torch
    from transformers import Mask2FormerForUniversalSegmentation

    model = Mask2FormerForUniversalSegmentation.from_pretrained(MODEL_REPO).eval()
    labels = model.config.id2label
    lut = np.array([SCENE_INDEX[ADE_TO_SCENE.get(labels[i].strip(), "other")] for i in range(len(labels))], np.uint8)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    scale = short_side / min(rgb.shape[:2])
    w = max(32, round(rgb.shape[1] * scale / 32) * 32)
    h = max(32, round(rgb.shape[0] * scale / 32) * 32)
    x = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    x = torch.from_numpy(x.transpose(2, 0, 1).copy()).unsqueeze(0)
    with torch.inference_mode():
        out = model(pixel_values=x)
        # семантика Mask2Former: сумма по запросам p(класс)·p(маска); последний класс — «пусто»
        cls = out.class_queries_logits[0].softmax(-1)[:, :-1]
        masks = torch.nn.functional.interpolate(out.masks_queries_logits, size=out_hw, mode="bilinear",
                                                align_corners=False)[0].sigmoid()
        raw = torch.einsum("qc,qhw->chw", cls, masks).argmax(0).numpy().astype(np.uint8)
    return lut[raw]


def save_scene(camera_dir: Path, bgr: np.ndarray) -> dict[str, float]:
    scene = scene_map(bgr)
    cv2.imwrite(str(camera_dir / "scene.png"), scene)
    return {name: round(float((scene == i).mean()), 3) for i, name in enumerate(SCENE_CLASSES)}
