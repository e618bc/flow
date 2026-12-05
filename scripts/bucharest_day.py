"""Сутки камеры Бухареста (04.12.2026) одной командой: скачать видео и обработать по часам.

    uv run python scripts/bucharest_day.py --data C:\\flow_data

- Видео (2 файла по ~13 ГБ) скачиваются в --data, если их там ещё нет; прерванная загрузка продолжается.
- Сутки режутся на 24 часовых куска, каждый — отдельный прогон `flow run` в runs/bucharest_day/hHH.
- Готовые куски пропускаются: если прогон прервался, просто запустите ту же команду ещё раз.
- На видеокарте NVIDIA по умолчанию считаются два куска одновременно, на процессоре — один.
- --sample-minutes 10 — только первые 10 минут каждого часа (профиль суток за меньшее время).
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

VIDEOS = {  # файл → (запись YouTube, реальное время нулевой секунды файла, какие часы суток в нём)
    "victoriei_2026-12-04_0000.mp4": ("nfhbXC1XZTY", datetime(2026, 12, 4, 0, 0, 0), range(0, 12)),
    "victoriei_2026-12-04_1200.mp4": ("5MMJPzDV51I", datetime(2026, 12, 4, 12, 0, 27), range(12, 24)),
}


@dataclass
class Chunk:
    hour: int
    video: Path
    start_s: float
    duration_s: float
    start_wall: datetime
    out: Path


def find_video(data: Path, name: str, youtube_id: str) -> Path | None:
    """Наш файл или файл с id записи в имени (как качали раньше: victoriei_…_<id>.mp4)."""
    for p in (data / name, *data.glob(f"*{youtube_id}*.mp4")):
        if p.exists() and not p.name.endswith(".part"):
            return p
    return None


def download(data: Path, name: str, youtube_id: str) -> Path:
    uv = shutil.which("uv")
    if uv is None:
        sys.exit("Не найден uv. Поставьте его по инструкции в docs/laptop.md и откройте терминал заново.")
    data.mkdir(parents=True, exist_ok=True)
    print(f"Скачиваю {name} (~13 ГБ, обычно 10–30 минут; прерванная загрузка продолжится)…", flush=True)
    cmd = [uv, "tool", "run", "--from", "yt-dlp[default,deno]", "yt-dlp", "-N", "8", "-f", "137",
           "-P", str(data), "-o", name, f"https://www.youtube.com/watch?v={youtube_id}"]
    if subprocess.run(cmd).returncode != 0:
        sys.exit(f"Не удалось скачать {name}. Запустите команду ещё раз; если не поможет — см. docs/laptop.md.")
    return data / name


def plan(data: Path, out: Path, hours: list[int], sample_min: float, allow_download: bool) -> list[Chunk]:
    chunks = []
    for name, (youtube_id, wall0, file_hours) in VIDEOS.items():
        wanted = [h for h in hours if h in file_hours]
        if not wanted:
            continue
        video = find_video(data, name, youtube_id)
        if video is None:
            if not allow_download:
                sys.exit(f"Нет файла {data / name}, а скачивание выключено (--no-download).")
            video = download(data, name, youtube_id)
        for h in wanted:
            start = (h - file_hours.start) * 3600.0
            duration = sample_min * 60 if sample_min else 3600.0
            chunks.append(Chunk(h, video, start, duration, wall0, out / f"h{h:02d}"))
    return chunks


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
        raise RuntimeError(f"час {c.hour:02d}: ошибка, подробности в {c.out / 'log.txt'}")
    (c.out / "chunk.json").write_text(json.dumps(chunk_key(c)), encoding="utf-8")
    return json.loads(summary.read_text(encoding="utf-8"))


def gpu_available() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:
        return False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="папка с видео (сюда же скачаются)")
    ap.add_argument("--out", type=Path, default=Path("runs/bucharest_day"), help="куда писать прогоны")
    ap.add_argument("--hours", default="0-23", help="какие часы считать: 0-23, 7-10, 15")
    ap.add_argument("--sample-minutes", type=float, default=0, help="считать только первые N минут каждого часа")
    ap.add_argument("--workers", type=int, default=None, help="сколько часов считать одновременно")
    ap.add_argument("--no-download", action="store_true", help="не качать видео")
    ap.add_argument("flow_args", nargs="*", help="доп. параметры для flow run (после --), например -- --fps 5")
    args = ap.parse_args()

    a, _, b = args.hours.partition("-")
    hours = list(range(int(a), int(b or a) + 1))
    gpu = gpu_available()
    workers = args.workers or (2 if gpu else 1)
    print(f"Устройство: {'видеокарта NVIDIA (CUDA)' if gpu else 'процессор'}; одновременно часов: {workers}", flush=True)

    chunks = plan(args.data, args.out, hours, args.sample_minutes, not args.no_download)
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
                wall = (c.start_wall + timedelta(seconds=c.start_s)).strftime("%H:%M")
                print(f"[{done + failed}/{len(todo)}] {wall}: треков {s['tracks']}, "
                      f"скорость {s['realtime_factor']}× реального времени, осталось ~{left:.0f} мин", flush=True)
            except Exception as e:  # noqa: BLE001 — один упавший час не должен ронять остальные
                failed += 1
                print(f"[{done + failed}/{len(todo)}] {e}", flush=True)

    rows = []
    for c in chunks:
        if is_done(c):
            s = json.loads((c.out / "summary.json").read_text(encoding="utf-8"))
            rows.append({"hour": c.hour, "tracks": s["tracks"], "video_seconds": s["video_seconds"],
                         "realtime_factor": s["realtime_factor"], "device": s["device"], "detector": s["detector"]})
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "day_summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nЧас  Треков")
    for r in rows:
        print(f"{r['hour']:02d}   {r['tracks']}")
    print(f"\nГотово часов: {len(rows)} из {len(chunks)}" + (f", с ошибкой: {failed} — запустите команду ещё раз" if failed else ""))
    print(f"Результаты: {args.out.resolve()}")


if __name__ == "__main__":
    main()
