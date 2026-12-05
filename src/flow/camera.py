"""Камера в папке данных: всё, что о ней известно и посчитано, лежит в одной папке.

    data/cameras/<камера>/
        camera.json            название, город, часовой пояс, координаты, источник, зоны, список видео
        background.jpg         кадр без людей (медиана)                     — один раз на камеру
        scene.png              карта сцены: тротуар, дорога, здания, зелень — один раз, по желанию
        calibration.json       автокалибровка по пешеходам: метры и м/с     — один раз
        weather.json           погода по часам (Open-Meteo)                 — если указаны координаты
        runs/<ГГГГММДД_ЧЧММ>/  прогоны: детекции, треки, вырезки, коляски
        stats.json             агрегаты для приложения (flow stats)

Готовые настройки наших камер (зоны нарисованы вручную) лежат в git, в configs/cameras/<камера>/,
и копируются в папку данных при первом использовании.
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

PRESETS = Path(__file__).resolve().parents[2] / "configs" / "cameras"


def default_data() -> Path:
    return Path(os.environ.get("FLOW_DATA", "data"))


@dataclass
class Camera:
    dir: Path
    meta: dict

    @property
    def name(self) -> str:
        return self.meta.get("name", self.dir.name)

    @property
    def title(self) -> str:
        return self.meta.get("title", self.name)

    @property
    def runs_dir(self) -> Path:
        return self.dir / "runs"

    def runs(self) -> list[Path]:
        """Готовые прогоны (с summary.json) по порядку."""
        return sorted(p.parent for p in self.runs_dir.glob("*/summary.json"))

    def file(self, name: str) -> Path:
        return self.dir / name

    def read(self, name: str) -> dict | None:
        p = self.dir / name
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def save(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "camera.json").write_text(json.dumps(self.meta, ensure_ascii=False, indent=2), encoding="utf-8")


def load(camera_dir: Path) -> Camera:
    return Camera(camera_dir, json.loads((camera_dir / "camera.json").read_text(encoding="utf-8")))


def list_cameras(data: Path) -> list[Camera]:
    return [load(p.parent) for p in sorted((data / "cameras").glob("*/camera.json"))]


def open_camera(data: Path, name: str, defaults: dict | None = None) -> Camera:
    """Камера из папки данных; если её там нет — из готовых настроек в git или новая с defaults."""
    d = data / "cameras" / name
    if not (d / "camera.json").exists():
        preset = PRESETS / name
        if (preset / "camera.json").exists():
            shutil.copytree(preset, d, dirs_exist_ok=True)
        else:
            Camera(d, {"name": name, "title": name, **(defaults or {})}).save()
    cam = load(d)
    cam.runs_dir.mkdir(parents=True, exist_ok=True)
    return cam
