"""Сутки камеры одной командой: скачать видео и обработать по часам.

    uv run python scripts/day.py --camera configs/cameras/kabukicho2 --data C:\\flow_data

- Список видео камеры (запись YouTube, время начала, сколько часов) — в `camera.json` камеры.
- Видео скачиваются в --data, если их там ещё нет; прерванная загрузка продолжается.
- Сутки режутся на часовые куски, каждый — отдельный прогон `flow run` в runs/<камера>/<ГГГГММДД_ЧЧММ>.
- Готовые куски пропускаются: если прогон прервался, просто запустите ту же команду ещё раз.
- На видеокарте NVIDIA по умолчанию считаются два куска одновременно, на процессоре — один.
- --sample-minutes 10 — только первые 10 минут каждого часа (профиль суток за меньшее время).
- В конце собирается страница для города: runs/<камера>/report.html.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path


@dataclass
class Chunk:
    wall: datetime  # реальное время начала куска
    video: Path
    start_s: float
    duration_s: float
    start_wall: datetime  # реальное время нулевой секунды файла
    out: Path


def find_video(data: Path, name: str, youtube_id: str) -> Path | None:
    """Наш файл или файл с id записи в имени (как качали раньше: …_<id>.mp4)."""
    for p in (data / name, *data.glob(f"*{youtube_id}*.mp4")):
        if p.exists():
            return p
    return None


def download(data: Path, name: str, youtube_id: str) -> Path:
    uv = shutil.which("uv")
    if uv is None:
        sys.exit("Не найден uv. Поставьте его по инструкции в docs/laptop.md и откройте терминал заново.")
    data.mkdir(parents=True, exist_ok=True)
    print(f"Скачиваю {name} (~13–16 ГБ, обычно 10–40 минут; прерванная загрузка продолжится)…", flush=True)
    cmd = [uv, "tool", "run", "--from", "yt-dlp[default,deno]", "yt-dlp", "-N", "8", "-f", "137",
           "-P", str(data), "-o", name, f"https://www.youtube.com/watch?v={youtube_id}"]
    if subprocess.run(cmd).returncode != 0:
        sys.exit(f"Не удалось скачать {name}. Запустите команду ещё раз; если не поможет — см. docs/laptop.md.")
    return data / name


def plan(camera: dict, data: Path, out: Path, hours: set[int], sample_min: float, allow_download: bool) -> list[Chunk]:
    chunks = []
    for v in camera["videos"]:
        wall0 = datetime.fromisoformat(v["start_wall"])
        starts = [k * 3600.0 for k in range(v["hours"]) if (wall0 + timedelta(hours=k)).hour in hours]
        if not starts:
            continue
        video = find_video(data, v["file"], v["youtube"])
        if video is None:
            if not allow_download:
                sys.exit(f"Нет файла {data / v['file']}, а скачивание выключено (--no-download).")
            video = download(data, v["file"], v["youtube"])
        for s in starts:
            wall = wall0 + timedelta(seconds=s)
            chunks.append(Chunk(wall, video, s, sample_min * 60 if sample_min else 3600.0, wall0,
                                out / wall.strftime("%Y%m%d_%H%M")))
    return chunks


# порядок «вразброс»: сначала часы, равномерно покрывающие день, потом остальные — если прогон прервать,
# готовые часы всё равно дают профиль суток
SPREAD = [12, 18, 8, 15, 21, 10, 17, 7, 13, 19, 23, 9, 14, 16, 20, 11, 22, 6, 0, 2, 4, 1, 3, 5]


def chunk_key(c: Chunk) -> dict:
    return {"video": c.video.name, "start_s": c.start_s, "duration_s": c.duration_s}


def is_done(c: Chunk) -> bool:
    """Готов, если прогон закончен и посчитан с теми же границами (не проба на минуту)."""
    marker = c.out / "chunk.json"
    return (c.out / "summary.json").exists() and marker.exists() and \
        json.loads(marker.read_text(encoding="utf-8")) == chunk_key(c)


def run_chunk(c: Chunk, extra: list[str]) -> dict:
    if c.out.exists():
        shutil.rmtree(c.out)  # недоделанный прогон: начинаем кусок заново
    c.out.mkdir(parents=True)
    cmd = [sys.executable, "-m", "flow.cli", "run", str(c.video), "--out", str(c.out),
           "--start", str(c.start_s), "--duration", str(c.duration_s),
           "--start-wall", c.start_wall.isoformat(), *extra]
    with open(c.out / "log.txt", "w", encoding="utf-8") as log:
        code = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
    summary = c.out / "summary.json"
    if code != 0 or not summary.exists():
        raise RuntimeError(f"{c.wall:%H:%M}: ошибка, подробности в {c.out / 'log.txt'}")
    (c.out / "chunk.json").write_text(json.dumps(chunk_key(c)), encoding="utf-8")
    return json.loads(summary.read_text(encoding="utf-8"))


def gpu_available() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:
        return False


def parse_hours(text: str) -> set[int]:
    hours = set()
    for part in text.split(","):
        a, _, b = part.partition("-")
        hours.update(range(int(a), int(b or a) + 1))
    return hours


def main(default_camera: str | None = None, default_out: str | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=Path, default=Path(default_camera) if default_camera else None,
                    required=default_camera is None, help="папка камеры в configs/cameras")
    ap.add_argument("--data", type=Path, required=True, help="папка с видео (сюда же скачаются)")
    ap.add_argument("--out", type=Path, default=None, help="куда писать прогоны; по умолчанию runs/<камера>")
    ap.add_argument("--hours", default="0-23", help="какие часы суток считать: 0-23, 7-10, 8,12,18")
    ap.add_argument("--sample-minutes", type=float, default=0, help="считать только первые N минут каждого часа")
    ap.add_argument("--workers", type=int, default=None, help="сколько часов считать одновременно")
    ap.add_argument("--no-download", action="store_true", help="не качать видео")
    ap.add_argument("--order", choices=("time", "spread"), default="time",
                    help="порядок часов: по времени или вразброс по суткам (полезно, если прогон могут прервать)")
    ap.add_argument("flow_args", nargs="*", help="доп. параметры для flow run (после --), например -- --fps 5")
    args = ap.parse_args()

    camera = json.loads((args.camera / "camera.json").read_text(encoding="utf-8"))
    out = args.out or Path(default_out or f"runs/{camera['name']}")
    gpu = gpu_available()
    workers = args.workers or (2 if gpu else 1)
    print(f"Камера: {camera.get('title', camera['name'])}", flush=True)
    print(f"Устройство: {'видеокарта NVIDIA (CUDA)' if gpu else 'процессор'}; одновременно часов: {workers}", flush=True)

    chunks = plan(camera, args.data, out, parse_hours(args.hours), args.sample_minutes, not args.no_download)
    if args.order == "spread":
        chunks.sort(key=lambda c: SPREAD.index(c.wall.hour))
    todo = [c for c in chunks if not is_done(c)]
    print(f"Часов всего: {len(chunks)}, уже готово: {len(chunks) - len(todo)}, осталось: {len(todo)}", flush=True)

    t0 = time.time()
    done = failed = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run_chunk, c, args.flow_args): c for c in todo}
        for f in as_completed(futures):
            c = futures[f]
            try:
                s = f.result()
                done += 1
                left = (time.time() - t0) / done * (len(todo) - done) / 60
                print(f"[{done + failed}/{len(todo)}] {c.wall:%d.%m %H:%M}: треков {s['tracks']}, "
                      f"скорость {s['realtime_factor']}× реального времени, осталось ~{left:.0f} мин", flush=True)
            except Exception as e:  # noqa: BLE001 — один упавший час не должен ронять остальные
                failed += 1
                print(f"[{done + failed}/{len(todo)}] {e}", flush=True)

    ready = [c for c in chunks if is_done(c)]
    print(f"\nГотово часов: {len(ready)} из {len(chunks)}"
          + (f", с ошибкой: {failed} — запустите команду ещё раз" if failed else ""), flush=True)
    if ready:
        from flow.report import build

        extras = [  # один раз на камеру; если не вышло — страница соберётся и без этого
            ("calibration.json", [sys.executable, "-m", "flow.cli", "calibrate", *[str(c.out) for c in ready],
                                  "--camera", str(args.camera)]),
            ("weather.json", [sys.executable, str(Path(__file__).parent / "weather.py"), "--camera", str(args.camera)]),
        ]
        for name, cmd in extras:
            if not (args.camera / name).exists():
                ok = subprocess.run(cmd, capture_output=True, text=True).returncode == 0
                print(f"{name}: {'готово' if ok else 'не получилось, страница будет без этого'}", flush=True)
        page = build([c.out for c in ready], out / "report.html", args.camera)
        print(f"Страница для города: {page.resolve()}")
    print(f"Результаты: {out.resolve()}")


if __name__ == "__main__":
    main()
