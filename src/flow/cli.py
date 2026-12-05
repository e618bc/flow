"""Командная строка системы анализа общественного трафика (команда flow).

Главное:
    flow analyze ВИДЕО_ИЛИ_ССЫЛКА   всё от видео до статистики (см. flow.analyze)
    flow app                        приложение статистики в браузере
    flow live ССЫЛКА                эфир для показа: живой поток с рамками и счётчиками

Отдельные шаги: run, classify, calibrate, stats, report, render, retrack.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

from flow.camera import default_data, list_cameras, load
from flow.pipeline import RunConfig, run
from flow.tracking import StitchConfig, TrackerConfig

# выбрано в экспериментах 001 и 004: YOLO26s на входе 1280 — самый полный по замеру и лучший глазами
DEFAULT_WEIGHTS = "weights/yolo26s.pt"
DEFAULT_IMGSZ = "736x1280"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="flow", description="Анонимная аналитика пешеходных потоков")
    sub = parser.add_subparsers(dest="command", required=True)

    dl = sub.add_parser("download", help="скачать тестовое видео (Токио, Кабукитё) и заранее подготовить модели")
    dl.add_argument("--minutes", type=int, default=20, choices=(20, 5), help="длина ролика: 20 (по умолчанию) или 5 минут")
    dl.add_argument("--youtube", action="store_true", help="взять тот же кусок из записи на YouTube, а не с GitHub")
    dl.add_argument("--day", action="store_true", help="вместо видео — готовая статистика 17 часов Кабукитё, посчитанная заранее")
    dl.add_argument("--data", type=Path, default=None, help="папка данных (по умолчанию data или $FLOW_DATA)")

    a = sub.add_parser("analyze", help="всё от видео до статистики: обработать, посчитать, собрать stats.json")
    a.add_argument("source", nargs="?", default=None,
                   help="видеофайл, ссылка на YouTube или поток (rtsp://…); без него — видео из списка камеры --camera")
    a.add_argument("--camera", default=None, help="имя камеры (папка в data/cameras); по умолчанию — из имени файла")
    a.add_argument("--title", default=None, help="название камеры для приложения: «Калининград, Ленинский пр.»")
    a.add_argument("--start-time", default=None, help="реальное время начала видео (или --from), 2026-12-04T12:00:00")
    a.add_argument("--location", default=None, help="координаты камеры ШИРОТА,ДОЛГОТА — для погоды по часам")
    a.add_argument("--timezone", default=None, help="часовой пояс для погоды, Europe/Kaliningrad")
    a.add_argument("--from", dest="from_s", type=float, default=0.0, help="с какой секунды видео начать")
    a.add_argument("--duration", type=float, default=None, help="сколько секунд обработать")
    a.add_argument("--hours", default=None, help="какие часы суток считать: 0-23, 7-10, 8,12,18")
    a.add_argument("--sample-minutes", type=float, default=0, help="считать только первые N минут каждого часа")
    a.add_argument("--workers", type=int, default=None, help="сколько кусков считать одновременно")
    a.add_argument("--scene", action="store_true", help="карта сцены (тротуар, дорога) — нужен uv sync --extra scene")
    a.add_argument("--order", choices=("time", "spread"), default="time", help="порядок часов: по времени или вразброс")
    a.add_argument("--data", type=Path, default=None, help="папка данных (по умолчанию data или $FLOW_DATA)")
    a.add_argument("flow_args", nargs="*", help="доп. параметры для flow run после --, например -- --fps 5")

    ap = sub.add_parser("app", help="приложение статистики в браузере: список камер → страница камеры")
    ap.add_argument("--data", type=Path, default=None, help="папка данных (по умолчанию data или $FLOW_DATA)")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true", help="не открывать браузер")
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 — открыть в локальную сеть (нужен пароль)")
    ap.add_argument("--password", default=None, help="пароль для входа (или переменная FLOW_APP_PASSWORD); имя — любое")

    st = sub.add_parser("stats", help="пересчитать stats.json камер (после новых прогонов или правки зон)")
    st.add_argument("cameras", nargs="*", help="имена камер; по умолчанию все")
    st.add_argument("--data", type=Path, default=None)
    st.add_argument("--drawn-zones", action="store_true", help="взять зоны, нарисованные в camera.json (по умолчанию — найденные автоматически)")

    p = sub.add_parser("run", help="обработать видеофайл или поток")
    p.add_argument("uri", help="путь к видео или адрес потока (rtsp://…)")
    p.add_argument("--out", type=Path, required=True, help="папка прогона")
    p.add_argument("--fps", type=float, default=5.0, help="сколько кадров в секунду анализировать")
    p.add_argument("--weights", default=DEFAULT_WEIGHTS, help="веса детектора; скачаются сами, если их нет")
    p.add_argument("--imgsz", default=DEFAULT_IMGSZ, help="вход детектора, ВЫСОТАxШИРИНА")
    p.add_argument("--start", type=float, default=0.0, help="с какой секунды начать")
    p.add_argument("--duration", type=float, default=None, help="сколько секунд обработать")
    p.add_argument("--start-wall", default=None, help="реальное время нулевой секунды файла, 2026-12-04T12:00:27; --start отсчитывается от него")
    p.add_argument("--render", action="store_true", help="записать overlay.mp4 для проверки")
    p.add_argument("--no-stitch", action="store_true", help="не сшивать оборванные треки")
    p.add_argument("--max-gap", type=float, default=StitchConfig.max_gap_s,
                   help="самый длинный сшиваемый разрыв, с (он же задержка выдачи трека)")
    p.add_argument("--tile", action="append", default=[], metavar="X1,Y1,X2,Y2",
                   help="доп. область кадра (доли 0…1) для мелких людей вдали; можно несколько")

    rt = sub.add_parser("retrack", help="пересчитать треки по сохранённым детекциям с текущими настройками")
    rt.add_argument("run_dirs", type=Path, nargs="+", help="папки прогонов или папка камеры целиком (runs/kabukicho2)")

    rp = sub.add_parser("report", help="страница для города: агрегаты по прогонам камеры (один HTML-файл)")
    rp.add_argument("run_dirs", type=Path, nargs="+", help="папки прогонов одной камеры или папка камеры целиком")
    rp.add_argument("--camera", type=Path, default=None, help="папка камеры в configs/cameras (название, карта сцены)")
    rp.add_argument("--out", type=Path, default=None, help="куда записать; по умолчанию report.html рядом с прогонами")

    cl = sub.add_parser("classify", help="второй этап по трекам: коляски, кресла-коляски, самокаты (YOLOE на вырезках)")
    cl.add_argument("run_dirs", type=Path, nargs="+", help="папки прогонов или папка камеры целиком")
    cl.add_argument("--review", type=Path, default=None, help="собрать страницу проверки человеком сюда (без пересчёта)")

    rn = sub.add_parser("render", help="видео для показа по готовому прогону: рамки, следы, зоны, головы пикселизованы")
    rn.add_argument("run", type=Path)
    rn.add_argument("--out", type=Path, required=True)
    rn.add_argument("--start", type=float, default=0.0, help="секунды от начала прогона")
    rn.add_argument("--duration", type=float, default=60.0)
    rn.add_argument("--camera", type=Path, default=None, help="папка камеры (data/cameras/ИМЯ) — нарисовать зоны, найденные по её статистике")
    rn.add_argument("--drawn-zones", action="store_true", help="зоны, нарисованные в camera.json")
    rn.add_argument("--width", type=int, default=1280)
    ca = sub.add_parser("calibrate", help="автокалибровка камеры по росту и скорости пешеходов: метры и м/с без разметки")
    ca.add_argument("run_dirs", type=Path, nargs="+", help="папки прогонов камеры или папка камеры целиком")
    ca.add_argument("--camera", type=Path, required=True, help="папка камеры (data/cameras/ИМЯ) — туда ляжет calibration.json")

    lv = sub.add_parser("live", help="живой поток в реальном времени: страница с картинкой и счётчиками (localhost)")
    lv.add_argument("uri", help="трансляция YouTube, rtsp://…, поток .m3u8, видеофайл (в темпе реального времени) или экран: screen, screen:2, screen:X,Y,W,H — окно браузера с трансляцией сайта")
    lv.add_argument("--camera", type=Path, default=None, help="папка камеры в папке данных (data/cameras/ИМЯ) — название и зоны, найденные по её статистике")
    lv.add_argument("--fps", type=float, default=5.0, help="сколько кадров в секунду анализировать (не больше)")
    lv.add_argument("--weights", default=DEFAULT_WEIGHTS, help="веса детектора; скачаются сами, если их нет")
    lv.add_argument("--imgsz", default=DEFAULT_IMGSZ, help="вход детектора, ВЫСОТАxШИРИНА или одна ширина")
    lv.add_argument("--port", type=int, default=8001, help="порт страницы")
    lv.add_argument("--drawn-zones", action="store_true", help="зоны, нарисованные в camera.json (по умолчанию — найденные автоматически, из stats.json камеры)")

    args = parser.parse_args(argv)
    for key in ("run_dirs",):  # папка камеры вместо списка часов: берём все прогоны внутри (на Windows * не раскрывается)
        if hasattr(args, key):
            expanded = []
            for d in getattr(args, key):
                expanded += [d] if (d / "summary.json").exists() else sorted(p.parent for p in d.glob("*/summary.json"))
            setattr(args, key, expanded)
    if args.command == "download":
        from flow.download import download

        if args.day:
            from flow.download import download_day

            download_day(args.data or default_data())
        else:
            download(args.data or default_data(), args.minutes, args.youtube)
        return
    if args.command == "analyze":
        from flow.analyze import analyze

        loc = tuple(float(v) for v in args.location.split(",")) if args.location else None
        analyze(args.source, args.camera, args.data or default_data(), args.title,
                datetime.fromisoformat(args.start_time) if args.start_time else None, loc, args.timezone,
                args.from_s, args.duration, args.hours, args.sample_minutes, args.workers, args.scene,
                args.order, args.flow_args)
        return
    if args.command == "stats":
        from flow.analyze import write_stats

        data = args.data or default_data()
        cams = [load(data / "cameras" / n) for n in args.cameras] if args.cameras else list_cameras(data)
        for cam in cams:
            if cam.runs():
                print(write_stats(cam, args.drawn_zones), flush=True)
        return
    if args.command == "app":
        from flow.app import serve

        serve(args.data or default_data(), args.port, open_browser=not args.no_browser, host=args.host,
              password=args.password or os.environ.get("FLOW_APP_PASSWORD"))
        return
    if args.command == "report":
        from flow.report import build as build_report

        out = args.out or args.run_dirs[0].parent / "report.html" if len(args.run_dirs) > 1 else args.out or args.run_dirs[0] / "report.html"
        print(build_report(args.run_dirs, out, args.camera))
    if args.command == "live":
        from flow.live import parse_imgsz, serve

        print(json.dumps(serve(args.uri, args.camera, args.fps, parse_imgsz(args.imgsz), args.weights, args.port,
                               drawn_zones=args.drawn_zones),
                         ensure_ascii=False, indent=2))
        return
    if args.command == "render":
        from flow.render import render_run

        zones = None
        if args.camera and not args.drawn_zones and (args.camera / "stats.json").exists():
            zones = json.loads((args.camera / "stats.json").read_text(encoding="utf-8")).get("zones")
        elif args.camera:
            zones = json.loads((args.camera / "camera.json").read_text(encoding="utf-8")).get("zones")
        print(render_run(args.run, args.out, args.start, args.duration, zones, args.width))
        return
    if args.command == "calibrate":
        from flow.calibration import save_calibration

        print(json.dumps(save_calibration(args.camera, args.run_dirs), ensure_ascii=False))
    if args.command == "classify":
        from flow.classify import classify_run, load_model, review_page

        if args.review:
            print(review_page(args.run_dirs, args.review))
        else:
            model = load_model()
            for d in args.run_dirs:
                if (d / "classify.jsonl").exists():
                    continue  # уже посчитан: прогоны можно добавлять и запускать снова
                print(json.dumps(classify_run(d, model), ensure_ascii=False), flush=True)
    if args.command == "retrack":
        from flow.replay import retrack_run

        for d in args.run_dirs:
            if (d / "summary.json").exists():
                print(json.dumps(retrack_run(d), ensure_ascii=False), flush=True)
    if args.command == "run":
        h, w = (int(v) for v in args.imgsz.lower().split("x"))
        cfg = RunConfig(
            uri=args.uri,
            out_dir=args.out,
            fps=args.fps,
            weights=args.weights,
            imgsz=(h, w),
            start_s=args.start,
            duration_s=args.duration,
            start_wall=datetime.fromisoformat(args.start_wall) if args.start_wall else None,
            render=args.render,
            tracker=TrackerConfig(fps=args.fps),
            stitch=StitchConfig(enabled=not args.no_stitch, max_gap_s=args.max_gap),
            tiles=[tuple(float(v) for v in t.split(",")) for t in args.tile],
        )
        print(json.dumps(run(cfg), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
