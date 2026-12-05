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


VEHICLES = (2, 5, 7)  # car, bus, truck


def people_in_vehicles(dets: Detections, inside: float = 0.8, seat: float = 0.1, vehicle_conf: float = 0.3,
                       max_aspect: float = 1.8, below_roof: float = 0.1) -> np.ndarray:
    """Маска «человек сидит в машине» (эксперимент 013): водители и пассажиры видны через стекло, но это не пешеходы.

    Рамка человека не меньше чем на `inside` площади внутри рамки машины, автобуса или грузовика, и её низ выше
    низа машины хотя бы на `seat` высоты машины — ступней не видно, и рамка почти квадратная (высота меньше
    `max_aspect` ширин: видны голова и плечи). Рамка большой машины на переднем плане накрывает и улицу за ней —
    стоящий там в полный рост пешеход (рамка в 2,5–3,5 раза выше ширины) не отсеивается. Пешеход перед машиной
    стоит ниже её низа и тоже не отсеивается. Верх рамки ниже крыши машины хотя бы на `below_roof` её высоты:
    голова водителя — за стеклом, а у пешехода за грузовиком голова и плечи торчат над кабиной, у верхнего края.
    """
    person = dets.cls == PERSON
    vehicle = np.isin(dets.cls, VEHICLES) & (dets.conf >= vehicle_conf)
    out = np.zeros(len(dets.cls), bool)
    if not person.any() or not vehicle.any():
        return out
    P, V = dets.xyxy[person], dets.xyxy[vehicle]
    iw = np.clip(np.minimum(P[:, None, 2], V[None, :, 2]) - np.maximum(P[:, None, 0], V[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(P[:, None, 3], V[None, :, 3]) - np.maximum(P[:, None, 1], V[None, :, 1]), 0, None)
    area = np.maximum((P[:, 2] - P[:, 0]) * (P[:, 3] - P[:, 1]), 1e-6)
    seated = P[:, None, 3] <= V[None, :, 3] - seat * (V[None, :, 3] - V[None, :, 1])
    seated &= ((P[:, 3] - P[:, 1]) < max_aspect * (P[:, 2] - P[:, 0]))[:, None]
    seated &= P[:, None, 1] >= V[None, :, 1] + below_roof * (V[None, :, 3] - V[None, :, 1])
    out[np.flatnonzero(person)[((iw * ih / area[:, None] >= inside) & seated).any(1)]] = True
    return out


def pedestrians(dets: Detections, drop_in_vehicles: bool = True) -> Detections:
    """Люди кадра для трекера: без сидящих в машинах."""
    mask = dets.cls == PERSON
    if drop_in_vehicles:
        mask &= ~people_in_vehicles(dets)
    return dets.select(mask)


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
        tiles: list[tuple[float, float, float, float]] | None = None,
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
        self.tiles = tiles or []  # дополнительные области кадра (доли x1, y1, x2, y2) — для мелких людей вдали
        self.name = f"{weights.stem.removesuffix('_openvino_model')}@{imgsz[1]}x{imgsz[0]}" + (
            f"+{len(self.tiles)}tile" if self.tiles else "")

    def __call__(self, image: np.ndarray) -> Detections:
        full = self._predict(image)
        if not self.tiles:
            return full
        H, W = image.shape[:2]
        parts = [full]
        for tx1, ty1, tx2, ty2 in self.tiles:
            x1, y1, x2, y2 = int(tx1 * W), int(ty1 * H), int(tx2 * W), int(ty2 * H)
            d = self._predict(image[y1:y2, x1:x2])
            # рамки, упёршиеся во внутреннюю границу области, — обрезанные люди: их берём из полного кадра
            inner = np.zeros(len(d.conf), bool)
            if x1 > 0:
                inner |= d.xyxy[:, 0] <= 2
            if y1 > 0:
                inner |= d.xyxy[:, 1] <= 2
            if x2 < W:
                inner |= d.xyxy[:, 2] >= (x2 - x1) - 2
            if y2 < H:
                inner |= d.xyxy[:, 3] >= (y2 - y1) - 2
            d = d.select(~inner)
            d.xyxy[:, [0, 2]] += x1
            d.xyxy[:, [1, 3]] += y1
            parts.append(d)
        return _merge(parts)

    def _predict(self, image: np.ndarray) -> Detections:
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


def _merge(parts: list[Detections], iou_thr: float = 0.5) -> Detections:
    """Объединение детекций полного кадра и областей: подавление дублей по классам (NMS)."""
    xyxy = np.concatenate([p.xyxy for p in parts])
    conf = np.concatenate([p.conf for p in parts])
    cls = np.concatenate([p.cls for p in parts])
    keep: list[int] = []
    for c in np.unique(cls):
        idx = np.where(cls == c)[0]
        idx = idx[np.argsort(-conf[idx])]
        while len(idx):
            i = idx[0]
            keep.append(i)
            rest = idx[1:]
            ix1 = np.maximum(xyxy[i, 0], xyxy[rest, 0])
            iy1 = np.maximum(xyxy[i, 1], xyxy[rest, 1])
            ix2 = np.minimum(xyxy[i, 2], xyxy[rest, 2])
            iy2 = np.minimum(xyxy[i, 3], xyxy[rest, 3])
            inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
            area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])  # noqa: E731
            iou = inter / (area(xyxy[i]) + area(xyxy[rest]) - inter + 1e-9)
            idx = rest[iou < iou_thr]
    keep_arr = np.array(sorted(keep), dtype=int)
    return Detections(xyxy[keep_arr], conf[keep_arr], cls[keep_arr])


def _openvino_export(weights: Path, imgsz: tuple[int, int]) -> Path:
    """Экспорт в OpenVINO под прямоугольный вход (h, w); результат кэшируется рядом с весами."""
    out = weights.with_name(f"{weights.stem}_{imgsz[0]}x{imgsz[1]}_openvino_model")
    if not out.exists():
        from ultralytics import YOLO

        exported = Path(YOLO(str(weights)).export(format="openvino", imgsz=list(imgsz), half=False))
        exported.rename(out)
    return out
