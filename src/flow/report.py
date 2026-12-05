"""Страница камеры для сотрудника службы: агрегаты по прогонам камеры, фон без людей, шрифт Inter.

Внутри — только агрегаты (числа по времени и месту, обезличенные пути). Фильтры по времени и виду движения
пересчитываются в браузере. `compute` считает агрегаты (stats.json), `page` собирает страницу,
`build` — страница одним файлом.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import cv2
import numpy as np

from flow.aggregate import aggregate, load_runs
from flow.sources import read_frames

ASSETS = Path(__file__).parent / "assets"


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


def background(run_dirs: list[Path], samples: int = 11, width: int = 1600) -> np.ndarray | None:
    """Медианный кадр без людей: несколько кадров прогона с наибольшим числом треков."""
    runs = load_runs(run_dirs)
    if not runs:
        return None
    run = max(runs, key=lambda r: len(r.tracks))
    summary = json.loads((run.dir / "summary.json").read_text(encoding="utf-8"))
    start, dur = summary.get("start_s", 0.0), summary["video_seconds"]
    frames = []
    for k in range(samples):
        at = start + dur * (k + 0.5) / samples
        try:
            f = next(read_frames(summary["uri"], 1.0, at, 1.5), None)
        except Exception:  # видео недоступно (отчёт собирают на другой машине) — без фона
            return None
        if f is not None:
            frames.append(f.image)
    if not frames:
        return None
    med = np.median(np.stack(frames), axis=0).astype(np.uint8)
    h, w = med.shape[:2]
    return cv2.resize(med, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)


def compute(run_dirs: list[Path], camera_dir: Path | None = None, drawn_zones: bool = False) -> dict:
    """Агрегаты по прогонам камеры + настройки камеры, калибровка, погода, как посчитано.

    Зоны входа и выхода по умолчанию находятся автоматически — по местам, где люди появляются и исчезают
    (решение 05.12: показываем только то, что система находит сама). drawn_zones — взять зоны,
    нарисованные вручную в camera.json.
    """
    camera = {}
    if camera_dir is not None and (camera_dir / "camera.json").exists():
        camera = json.loads((camera_dir / "camera.json").read_text(encoding="utf-8"))
    if not drawn_zones:
        camera.pop("zones", None)
    scene = camera_dir / "scene.png" if camera_dir is not None else None
    calib = camera_dir / "calibration.json" if camera_dir is not None else None
    calibration = json.loads(calib.read_text(encoding="utf-8")) if calib is not None and calib.exists() else None
    agg = aggregate(run_dirs, camera.get("name", ""), scene, camera.get("zones"), calibration)
    agg["calibration"] = calibration
    agg["camera"].update({k: v for k, v in camera.items() if k != "videos"})
    weather = camera_dir / "weather.json" if camera_dir is not None else None
    agg["weather"] = json.loads(weather.read_text(encoding="utf-8")) if weather is not None and weather.exists() else None
    summaries = [json.loads((d / "summary.json").read_text(encoding="utf-8")) for d in run_dirs if (d / "summary.json").exists()]
    agg["method"] = {"detector": summaries[0].get("detector"), "device": summaries[0].get("device"),
                     "fps": summaries[0].get("fps"), "stitched": sum(s.get("stitched", 0) for s in summaries),
                     "raw_tracks": sum(s.get("raw_tracks", 0) for s in summaries)}
    agg["runs"] = [d.name for d in run_dirs]
    agg["has_wall_time"] = any(s.get("start_wall") for s in summaries)
    return agg


def ensure_background(run_dirs: list[Path], camera_dir: Path) -> Path | None:
    """Кадр без людей для камеры: если его нет — медиана кадров самого людного прогона."""
    own = camera_dir / "background.jpg"
    if not own.exists():
        bg = background(run_dirs)
        if bg is None:
            return None
        cv2.imwrite(str(own), bg, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return own


def page(stats: dict, camera_dir: Path | None = None) -> str:
    """Страница камеры (assets/camera.html) + агрегаты + фон + шрифт Inter + иконки. Работает без сервера и без интернета."""
    bg_path = camera_dir / "background.jpg" if camera_dir is not None else None
    bg_b64 = _b64(bg_path.read_bytes()) if bg_path is not None and bg_path.exists() else ""
    fonts = {k: _b64((ASSETS / f"inter-{k}.woff2").read_bytes()) for k in ("latin", "cyrillic")}
    return ((ASSETS / "camera.html").read_text(encoding="utf-8")
            .replace("__ICONS__", (ASSETS / "icons.json").read_text(encoding="utf-8"))
            .replace("__FONT_LATIN__", fonts["latin"]).replace("__FONT_CYRILLIC__", fonts["cyrillic"])
            .replace("__BG__", bg_b64)
            .replace("__DATA__", json.dumps(stats, ensure_ascii=False)))


def build(run_dirs: list[Path], out: Path, camera_dir: Path | None = None) -> Path:
    """Страница камеры одним файлом — чтобы отправить без приложения."""
    if camera_dir is not None:
        ensure_background(run_dirs, camera_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page(compute(run_dirs, camera_dir), camera_dir), encoding="utf-8")
    return out
