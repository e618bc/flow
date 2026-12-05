"""Тестовое видео для проверки системы и подготовка моделей.

`flow download` качает кусок записи камеры Кабукитё (Токио) с GitHub Release проекта — обычным HTTP,
без yt-dlp — и заранее скачивает модели, чтобы их загрузка не попала во время обработки.
`--youtube` берёт тот же кусок из исходной записи на YouTube.
"""

from __future__ import annotations

import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

RELEASE = "https://github.com/e618bc/flow/releases/download/test-video"
YOUTUBE_ID = "-VpOgtvAm4s"  # запись трансляции Kabukicho Live Camera Stream 2, 04.12.2026 06:00–18:00 по Токио
YOUTUBE_FROM = 21598.0  # секунда записи, с которой начинаются ролики (12:00:02 по часам камеры)
START_TIME = "2026-12-04T12:00:02"  # время по часам камеры на первом кадре роликов
CLIPS = {20: ("kabukicho_20min.mp4", 490), 5: ("kabukicho_5min.mp4", 119)}  # минуты: файл, МБ


def clip_name(minutes: int) -> str:
    if minutes not in CLIPS:
        sys.exit(f"Есть ролики на {', '.join(str(m) for m in sorted(CLIPS))} минут")
    return CLIPS[minutes][0]


def clip_url(minutes: int) -> str:
    return f"{RELEASE}/{clip_name(minutes)}"


def fetch(url: str, out: Path) -> None:
    """Скачать файл с полосой прогресса; недокачанный файл не остаётся под настоящим именем."""
    part = out.with_name(out.name + ".part")
    out.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "flow-download"})
    with urllib.request.urlopen(req, timeout=60) as r, part.open("wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        got, t0, shown = 0, time.monotonic(), 0.0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            got += len(chunk)
            now = time.monotonic()
            if now - shown > 0.5 or got == total:
                shown = now
                pct = f"{got / total * 100:5.1f}% " if total else ""
                speed = got / max(now - t0, 1e-6) / 1e6
                print(f"\r  {pct}{got / 1e6:6.0f} из {total / 1e6:.0f} МБ, {speed:4.1f} МБ/с", end="", flush=True)
    print(flush=True)
    part.replace(out)


def prepare_models() -> None:
    """Скачать и подготовить модели заранее: детектор (на процессоре — перевод в OpenVINO) и второй этап."""
    from flow.classify import load_model
    from flow.cli import DEFAULT_IMGSZ, DEFAULT_WEIGHTS
    from flow.detection import Detector

    h, w = (int(v) for v in DEFAULT_IMGSZ.split("x"))
    print("Готовлю модели (один раз): детектор…", flush=True)
    Detector(DEFAULT_WEIGHTS, imgsz=(h, w))
    print("Готовлю модели: второй этап (детские коляски, кресла-коляски)…", flush=True)
    load_model()


def download_day(data: Path) -> Path:
    """Готовая статистика 17 часов камеры Кабукитё (04.12.2026, 07:00–24:00, по 10 минут в час) —
    чтобы посмотреть сутки в приложении без многочасового расчёта."""
    import zipfile

    cameras = data / "cameras"
    target = cameras / "kabukicho2_day"
    if (target / "stats.json").exists():
        print(f"Уже есть: {target}", flush=True)
    else:
        archive = data / "videos" / "kabukicho2_day.zip"
        print("Скачиваю готовую статистику суток (1,4 МБ) с GitHub…", flush=True)
        try:
            fetch(f"{RELEASE}/kabukicho2_day.zip", archive)
        except (urllib.error.URLError, OSError) as e:
            sys.exit(f"Не удалось скачать ({e}). Попробуйте ещё раз.")
        cameras.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as z:
            z.extractall(cameras)
    print("Готово. Открыть приложение: uv run flow app", flush=True)
    return target


def download(data: Path, minutes: int = 20, youtube: bool = False) -> Path:
    name = clip_name(minutes)
    out = data / "videos" / name
    if out.exists():
        print(f"Видео уже скачано: {out}", flush=True)
    elif youtube:
        from flow.analyze import download_youtube

        download_youtube(YOUTUBE_ID, out, (YOUTUBE_FROM, minutes * 60))
    else:
        print(f"Скачиваю {name} (около {CLIPS[minutes][1]} МБ) с GitHub…", flush=True)
        try:
            fetch(clip_url(minutes), out)
        except (urllib.error.URLError, OSError) as e:
            sys.exit(f"Не удалось скачать ({e}). Попробуйте ещё раз или возьмите то же видео с YouTube: "
                     f"uv run flow download --minutes {minutes} --youtube")
    prepare_models()
    print("\nГотово. Обработать видео (время обработки программа напечатает в конце):", flush=True)
    data_arg = "" if data == Path("data") else f" --data {data}"
    print(f'  uv run flow analyze {out.as_posix() if data == Path("data") else out} --camera kabukicho2 '
          f"--start-time {START_TIME}{data_arg}", flush=True)
    return out
