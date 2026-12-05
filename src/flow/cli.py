"""Командная строка: `flow run <видео или поток> --out runs/<имя>`."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from flow.pipeline import RunConfig, run

# выбрано в экспериментах 001 и 004: YOLO26s на входе 1280 — самый полный по замеру и лучший глазами
DEFAULT_WEIGHTS = "weights/yolo26s.pt"
DEFAULT_IMGSZ = "736x1280"
from flow.tracking import StitchConfig, TrackerConfig


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="flow", description="Анонимная аналитика пешеходных потоков")
    sub = parser.add_subparsers(dest="command", required=True)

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

    r = sub.add_parser("review", help="страница проверки прогона человеком (review.html)")
    r.add_argument("run_dir", type=Path, help="папка прогона")
    r.add_argument("--sample", type=int, default=60, help="сколько треков показать")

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
    rn.add_argument("--camera", type=Path, default=None, help="папка камеры — нарисовать зоны")
    rn.add_argument("--width", type=int, default=1280)
    ca = sub.add_parser("calibrate", help="автокалибровка камеры по росту и скорости пешеходов: метры и м/с без разметки")
    ca.add_argument("run_dirs", type=Path, nargs="+", help="папки прогонов камеры или папка камеры целиком")
    ca.add_argument("--camera", type=Path, required=True, help="папка камеры в configs/cameras — туда ляжет calibration.json")

    lv = sub.add_parser("live", help="живой поток в реальном времени: страница с картинкой и счётчиками (localhost)")
    lv.add_argument("uri", help="трансляция YouTube, rtsp://…, поток .m3u8 или видеофайл (читается в темпе реального времени)")
    lv.add_argument("--camera", type=Path, default=None, help="папка камеры в configs/cameras — название и зоны")
    lv.add_argument("--fps", type=float, default=5.0, help="сколько кадров в секунду анализировать (не больше)")
    lv.add_argument("--weights", default=DEFAULT_WEIGHTS, help="веса детектора; скачаются сами, если их нет")
    lv.add_argument("--imgsz", default=DEFAULT_IMGSZ, help="вход детектора, ВЫСОТАxШИРИНА или одна ширина")
    lv.add_argument("--port", type=int, default=8001, help="порт страницы")

    args = parser.parse_args(argv)
    for key in ("run_dirs",):  # папка камеры вместо списка часов: берём все прогоны внутри (на Windows * не раскрывается)
        if hasattr(args, key):
            expanded = []
            for d in getattr(args, key):
                expanded += [d] if (d / "summary.json").exists() else sorted(p.parent for p in d.glob("*/summary.json"))
            setattr(args, key, expanded)
    if args.command == "report":
        from flow.report import build as build_report

        out = args.out or args.run_dirs[0].parent / "report.html" if len(args.run_dirs) > 1 else args.out or args.run_dirs[0] / "report.html"
        print(build_report(args.run_dirs, out, args.camera))
    if args.command == "live":
        from flow.live import parse_imgsz, serve

        print(json.dumps(serve(args.uri, args.camera, args.fps, parse_imgsz(args.imgsz), args.weights, args.port),
                         ensure_ascii=False, indent=2))
        return
    if args.command == "render":
        from flow.render import render_run

        zones = None
        if args.camera:
            zones = json.loads((args.camera / "camera.json").read_text(encoding="utf-8")).get("zones")
        print(render_run(args.run, args.out, args.start, args.duration, zones, args.width))
        return
    if args.command == "calibrate":
        from flow.calibration import fit

        tracks, aspect = [], None
        for d in args.run_dirs:
            w, h = json.loads((d / "summary.json").read_text(encoding="utf-8"))["frame_size"]
            aspect = w / h
            tracks += [json.loads(x) for x in (d / "tracks.jsonl").read_text(encoding="utf-8").splitlines() if x]
        cal, rep = fit(tracks, aspect)
        out = {"calibration": cal.to_dict(), "check": rep, "runs": [d.name for d in args.run_dirs], "tracks": len(tracks)}
        (args.camera / "calibration.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps(out, ensure_ascii=False))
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
    if args.command == "review":
        from flow.review import build

        print(build(args.run_dir, sample=args.sample))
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
