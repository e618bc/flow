"""Всё от видео до статистики одной командой: `flow analyze ИСТОЧНИК`.

Источник:
- путь к видеофайлу;
- ссылка на YouTube (запись или трансляция) — скачается в data/videos; часть видео — `--from` и `--duration`;
- адрес потока (rtsp://, http…/.m3u8) — обрабатывается на лету `--duration` секунд;
- без источника, `--camera kabukicho2` — видео из списка камеры (наши камеры для показа, сутки по часам).

Шаги: видео режется на часовые куски (каждый — прогон `flow run` в data/cameras/<камера>/runs/),
затем второй этап (коляски, кресла-коляски), фон без людей, автокалибровка, погода (если указаны
координаты), карта сцены (если `--scene`), агрегаты stats.json. Готовые куски и шаги пропускаются:
прерванную команду можно просто запустить снова.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

from flow.camera import Camera, open_camera

# порядок «вразброс»: сначала часы, равномерно покрывающие день, — если прогон прервать,
# готовые часы всё равно дают профиль суток
SPREAD = [12, 18, 8, 15, 21, 10, 17, 7, 13, 19, 23, 9, 14, 16, 20, 11, 22, 6, 0, 2, 4, 1, 3, 5]
YOUTUBE = re.compile(r"(?:youtube\.com/(?:watch\?v=|live/)|youtu\.be/)([\w-]{11})")


@dataclass
class Chunk:
    uri: str
    start_s: float
    duration_s: float | None
    start_wall: datetime | None  # реальное время нулевой секунды файла
    out: Path

    @property
    def wall(self) -> datetime | None:
        return self.start_wall + timedelta(seconds=self.start_s) if self.start_wall else None

    def key(self) -> dict:
        """Чем кусок задан; совпадает с метками прежнего scripts/day.py — готовые часы не пересчитываются."""
        src = {"video": Path(self.uri).name} if Path(self.uri).exists() else {"uri": self.uri}
        return {**src, "start_s": self.start_s, "duration_s": self.duration_s}


def say(text: str) -> None:
    print(text, flush=True)


def minutes(seconds: float) -> str:
    m, s = divmod(round(seconds), 60)
    return f"{m} мин {s:02d} с" if m else f"{s} с"


def yt_dlp() -> list[str]:
    uv = shutil.which("uv")
    if uv is None:
        sys.exit("Не найден uv. Поставьте его по README и откройте терминал заново.")
    return [uv, "tool", "run", "--from", "yt-dlp[default,deno]", "yt-dlp"]


def download_youtube(video_id: str, out: Path, section: tuple[float, float] | None = None) -> Path:
    """Скачать запись YouTube (1080p, H.264). section — (с какой секунды, сколько секунд)."""
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [*yt_dlp(), "-N", "8", "-f", "137/bv*[height<=1080][vcodec^=avc1]/bv*[height<=1080]",
           "-P", str(out.parent), "-o", out.name, f"https://www.youtube.com/watch?v={video_id}"]
    if section:
        a, d = section
        cmd[-1:-1] = ["--download-sections", f"*{a:.0f}-{a + d:.0f}"]
    say(f"Скачиваю {out.name}{'' if section else ' (целиком; длинные записи — 10–40 минут)'}…")
    if subprocess.run(cmd).returncode != 0 or not out.exists():
        sys.exit(f"Не удалось скачать {video_id}. Запустите команду ещё раз.")
    return out


def video_seconds(uri: str) -> float | None:
    import av

    try:
        with av.open(uri) as c:
            s = c.streams.video[0]
            if s.duration is not None:
                return float(s.duration * s.time_base)
            return c.duration / 1e6 if c.duration else None
    except Exception:  # noqa: BLE001 — поток без длины
        return None


def chunks_for(uri: str, out: Path, start_wall: datetime | None, start_s: float, duration_s: float | None,
               hours: set[int] | None, sample_min: float, stem: str) -> list[Chunk]:
    """Часовые куски видео. Имя прогона — время начала куска (ГГГГММДД_ЧЧММ) или <видео>_<номер>."""
    total = video_seconds(uri)
    end = start_s + duration_s if duration_s else total
    if end is None:  # поток без длины и без --duration
        sys.exit("У потока нет длины: укажите, сколько секунд обработать, --duration 600.")
    res, s, k = [], start_s, 0
    while s < end - 1:
        length = min(3600.0, end - s)
        wall = start_wall + timedelta(seconds=s) if start_wall else None
        if hours is None or wall is None or wall.hour in hours:
            name = wall.strftime("%Y%m%d_%H%M") if wall else f"{stem}_{k:03d}"
            res.append(Chunk(uri, s, min(length, sample_min * 60) if sample_min else length, start_wall, out / name))
        s += 3600.0
        k += 1
    return res


def is_done(c: Chunk) -> bool:
    marker = c.out / "chunk.json"
    return (c.out / "summary.json").exists() and marker.exists() and \
        json.loads(marker.read_text(encoding="utf-8")) == c.key()


def run_chunk(c: Chunk, extra: list[str]) -> dict:
    if c.out.exists():
        shutil.rmtree(c.out)  # недоделанный прогон — начинаем кусок заново
    c.out.mkdir(parents=True)
    cmd = [sys.executable, "-m", "flow.cli", "run", c.uri, "--out", str(c.out), "--start", str(c.start_s), *extra]
    if c.duration_s is not None:
        cmd += ["--duration", str(c.duration_s)]
    if c.start_wall:
        cmd += ["--start-wall", c.start_wall.isoformat()]
    with open(c.out / "log.txt", "w", encoding="utf-8") as log:
        code = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
    if code != 0 or not (c.out / "summary.json").exists():
        raise RuntimeError(f"{c.out.name}: ошибка, подробности в {c.out / 'log.txt'}")
    (c.out / "chunk.json").write_text(json.dumps(c.key()), encoding="utf-8")
    return json.loads((c.out / "summary.json").read_text(encoding="utf-8"))


def gpu_available() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:  # noqa: BLE001
        return False


def parse_hours(text: str | None) -> set[int] | None:
    if not text:
        return None
    hours = set()
    for part in text.split(","):
        a, _, b = part.partition("-")
        hours.update(range(int(a), int(b or a) + 1))
    return hours


def plan(cam: Camera, source: str | None, data: Path, start_time: datetime | None, from_s: float,
         duration_s: float | None, hours: set[int] | None, sample_min: float) -> list[Chunk]:
    videos = data / "videos"
    if source is None:  # видео из списка камеры
        if not cam.meta.get("videos"):
            sys.exit(f"У камеры {cam.name} нет списка видео — укажите источник: flow analyze ВИДЕО --camera {cam.name}")
        chunks = []
        for v in cam.meta["videos"]:
            wall0 = datetime.fromisoformat(v["start_wall"]) if v.get("start_wall") else None
            need = [k for k in range(v.get("hours", 1))
                    if hours is None or wall0 is None or (wall0 + timedelta(hours=k)).hour in hours]
            if not need:
                continue
            path = videos / v["file"]
            found = next(iter(videos.glob(f"*{v['youtube']}*.mp4")), None) if v.get("youtube") else None
            if not path.exists() and found is not None:
                path = found
            if not path.exists():
                if not v.get("youtube"):
                    sys.exit(f"Нет файла {path}")
                download_youtube(v["youtube"], path)
            chunks += chunks_for(str(path), cam.runs_dir, wall0, 0.0, None, hours, sample_min, path.stem)
        return chunks
    m = YOUTUBE.search(source)
    if m:  # запись YouTube: качаем нужный кусок и считаем от его начала
        name = f"{cam.name}_{m.group(1)}" + (f"_{from_s:.0f}_{duration_s:.0f}" if duration_s else "") + ".mp4"
        path = download_youtube(m.group(1), videos / name, (from_s, duration_s) if duration_s else None)
        wall = start_time if duration_s else (start_time - timedelta(seconds=from_s) if start_time else None)
        return chunks_for(str(path), cam.runs_dir, wall, 0.0 if duration_s else from_s, duration_s, hours,
                          sample_min, path.stem)
    if Path(source).exists():
        return chunks_for(str(Path(source).resolve()), cam.runs_dir, start_time, from_s, duration_s, hours,
                          sample_min, Path(source).stem)
    # поток: время начала — сейчас
    wall = start_time or datetime.now().replace(microsecond=0)
    return [Chunk(source, 0.0, duration_s, wall, cam.runs_dir / wall.strftime("%Y%m%d_%H%M%S"))]


def finish(cam: Camera, scene: bool) -> None:
    """Разовые шаги камеры и агрегаты; каждый шаг, который не вышел, страницу не ломает."""
    from flow import report

    runs = cam.runs()
    if not runs:
        return
    todo = [d for d in runs if not (d / "classify.jsonl").exists()]
    if todo:
        say(f"Второй этап (коляски, кресла-коляски): {len(todo)} прогонов…")
        try:
            from flow.classify import classify_run, load_model

            model = load_model()
            for d in todo:
                classify_run(d, model)
        except Exception as e:  # noqa: BLE001
            say(f"  не получилось ({e}); статистика будет без колясок")
    if report.ensure_background(runs, cam.dir) is None:
        say("Фон без людей: видео недоступно, страница будет без фона")
    if scene and not cam.file("scene.png").exists():
        say("Карта сцены (Mask2Former, ~800 МБ весов при первом запуске)…")
        try:
            import cv2

            from flow.scene import save_scene

            say(f"  доли классов: {save_scene(cam.dir, cv2.imread(str(cam.file('background.jpg'))))}")
        except ImportError:
            say("  нужен пакет transformers: uv sync --extra scene")
    if not cam.file("calibration.json").exists():
        from flow.calibration import save_calibration

        try:
            save_calibration(cam.dir, runs)
            say("Автокалибровка: готово (метры и м/с)")
        except Exception as e:  # noqa: BLE001 — мало треков
            say(f"Автокалибровка не получилась ({e}); скорость будет без м/с")
    loc = cam.meta.get("location")
    if loc and not cam.file("weather.json").exists():
        from flow import weather

        days = sorted({datetime.fromisoformat(json.loads((d / "summary.json").read_text(encoding="utf-8"))["start_wall"]).date()
                       for d in runs if json.loads((d / "summary.json").read_text(encoding="utf-8")).get("start_wall")})
        days = [d for d in days if (date.today() - d).days < 92]
        if days:
            try:
                weather.save(cam.dir, loc, days)
                say("Погода по часам: готово")
            except Exception as e:  # noqa: BLE001 — нет интернета
                say(f"Погода не получилась ({e})")
    write_stats(cam)


def write_stats(cam: Camera, drawn_zones: bool = False) -> Path:
    from flow import report

    stats = report.compute(cam.runs(), cam.dir, drawn_zones)
    out = cam.file("stats.json")
    out.write_text(json.dumps(stats, ensure_ascii=False), encoding="utf-8")
    return out


def analyze(source: str | None, camera: str | None, data: Path, title: str | None = None,
            start_time: datetime | None = None, location: tuple[float, float] | None = None,
            timezone: str | None = None, from_s: float = 0.0, duration_s: float | None = None,
            hours: str | None = None, sample_min: float = 0.0, workers: int | None = None,
            scene: bool = False, order: str = "time", flow_args: list[str] | None = None) -> Camera:
    if source is None and camera is None:
        sys.exit("Укажите видео или ссылку: flow analyze ВИДЕО — или готовую камеру: flow analyze --camera kabukicho2")
    name = camera or re.sub(r"[^\w-]+", "_", Path(source).stem if Path(source).exists() else
                            (YOUTUBE.search(source).group(1) if YOUTUBE.search(source) else "stream")).strip("_").lower()
    defaults = {"title": title or name, "source": source}
    if location:
        defaults["location"] = {"lat": location[0], "lon": location[1], "tz": timezone or "auto"}
    cam = open_camera(data, name, defaults)
    if title and cam.meta.get("title") != title:
        cam.meta["title"] = title
        cam.save()
    gpu = gpu_available()
    workers = workers or (2 if gpu else 1)
    say(f"Камера: {cam.title}  ({cam.dir})")
    say(f"Устройство: {'видеокарта NVIDIA (CUDA)' if gpu else 'процессор'}; одновременно кусков: {workers}")

    chunks = plan(cam, source, data, start_time, from_s, duration_s, parse_hours(hours), sample_min)
    if order == "spread":
        chunks.sort(key=lambda c: SPREAD.index(c.wall.hour) if c.wall else 0)
    todo = [c for c in chunks if not is_done(c)]
    say(f"Кусков: {len(chunks)}, уже готово: {len(chunks) - len(todo)}, осталось: {len(todo)}")
    t0, done, failed = time.time(), 0, 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run_chunk, c, flow_args or []): c for c in todo}
        for f in as_completed(futures):
            c = futures[f]
            try:
                s = f.result()
                done += 1
                left = (time.time() - t0) / done * (len(todo) - done) / 60
                say(f"[{done + failed}/{len(todo)}] {c.out.name}: треков {s['tracks']}, "
                    f"{s['realtime_factor']}× реального времени, осталось ~{left:.0f} мин")
            except Exception as e:  # noqa: BLE001 — один упавший кусок не роняет остальные
                failed += 1
                say(f"[{done + failed}/{len(todo)}] {e}")
    if failed:
        say(f"С ошибкой: {failed} — запустите команду ещё раз")
    t_track = time.time() - t0
    finish(cam, scene)
    t_total = time.time() - t0
    say(f"\nГотово. Статистика: {cam.file('stats.json')}")
    if todo:
        video_s = sum(c.duration_s or 0 for c in todo)
        per_min = f" ({t_total / video_s:.1f} мин обработки на минуту видео)".replace(".", ",") if video_s else ""
        say(f"Время обработки: {minutes(t_total)} на {minutes(video_s)} видео{per_min}. "
            f"Распознавание и треки — {minutes(t_track)}, второй этап, калибровка и статистика — "
            f"{minutes(t_total - t_track)}.")
    say("Открыть приложение: uv run flow app")
    return cam
