"""Детектор объектов: обёртка над Ultralytics YOLO.

На процессоре модель автоматически экспортируется в OpenVINO под размер входа,
на видеокарте NVIDIA работает через PyTorch с половинной точностью.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Классы COCO, которые сохраняем: люди и всё, что пригодится для признаков потока
COCO_CLASSES = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
    16: "dog",
    24: "backpack",
    25: "umbrella",
    26: "handbag",
    28: "suitcase",
}
PERSON = 0


@dataclass
class Detections:
    xyxy: np.ndarray  # N×4, пиксели кадра
    conf: np.ndarray  # N
    cls: np.ndarray  # N, номера классов COCO

    @classmethod
    def empty(cls) -> Detections:
        return cls(np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int32))

    def select(self, mask: np.ndarray) -> Detections:
        return Detections(self.xyxy[mask], self.conf[mask], self.cls[mask])


def pick_device() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass
    return "cpu"


class Detector:
    def __init__(
        self,
        weights: str | Path = "weights/yolo11s.pt",
        imgsz: tuple[int, int] = (384, 640),
        conf: float = 0.1,
        classes: list[int] | None = None,
        device: str | None = None,
    ):
        from ultralytics import YOLO

        self.imgsz = imgsz
        self.conf = conf
        self.classes = classes if classes is not None else list(COCO_CLASSES)
        self.device = device or pick_device()
        weights = Path(weights)
        if self.device == "cpu" and weights.suffix == ".pt":
            weights = _openvino_export(weights, imgsz)
        self.model = YOLO(str(weights), task="detect")
        self.name = f"{weights.stem.removesuffix('_openvino_model')}@{imgsz[1]}x{imgsz[0]}"

    def __call__(self, image: np.ndarray) -> Detections:
        extra = {"device": 0, "half": True} if self.device == "cuda" else {"device": "cpu"}
        result = self.model.predict(
            image, imgsz=self.imgsz, conf=self.conf, classes=self.classes, verbose=False, **extra
        )[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return Detections.empty()
        return Detections(
            boxes.xyxy.cpu().numpy().astype(np.float32),
            boxes.conf.cpu().numpy().astype(np.float32),
            boxes.cls.cpu().numpy().astype(np.int32),
        )


def _openvino_export(weights: Path, imgsz: tuple[int, int]) -> Path:
    """Экспорт в OpenVINO под прямоугольный вход (h, w); результат кэшируется рядом с весами."""
    out = weights.with_name(f"{weights.stem}_{imgsz[0]}x{imgsz[1]}_openvino_model")
    if not out.exists():
        from ultralytics import YOLO

        exported = Path(YOLO(str(weights)).export(format="openvino", imgsz=list(imgsz), half=False))
        exported.rename(out)
    return out
