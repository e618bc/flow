"""Страница «Что умеет Flow» (runs/features/index.html): по блоку на возможность — живой пример с наших видео,
что видим, кому нужно и цифра качества из экспериментов. Для показа и слайдов.

    uv run python scripts/ground_grid.py --camera configs/cameras/kabukicho2 \
        --runs runs/kabukicho2_sample/20261204_0800 runs/kabukicho2_sample/20261204_1200 \
        --frame runs/features/kab_frame.jpg --out runs/features/kab_grid.jpg
    uv run python scripts/features_page.py

Картинки страницы для города (потоки между зонами, профиль суток, входы) — снимки с готовых report.html
(нужен Firefox; без него эти блоки пропускаются).
"""

from __future__ import annotations

import base64
import json
import re
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

from flow.aggregate import FAR_H, find_stops, road_axis, road_crossing, road_mask
from flow.calibration import Calibration, track_speed
from flow.render import pixelate_head

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "features"
KAB, BUC = ROOT / "configs/cameras/kabukicho2", ROOT / "configs/cameras/bucharest_victoriei"
KAB_RUNS = sorted(p for p in (ROOT / "runs/kabukicho2_sample").glob("2026*") if (p / "summary.json").exists())
M20 = ROOT / "runs/m20"


def b64(img: np.ndarray, q: int = 84) -> str:
    return base64.b64encode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1]).decode()


def load_tracks(run: Path) -> list[dict]:
    return [json.loads(x) for x in (run / "tracks.jsonl").read_text(encoding="utf-8").splitlines() if x]


def counted(tracks: list[dict], mode: str = "walking") -> list[dict]:
    return [t for t in tracks if t.get("mode", "walking") == mode and max(p[3] for p in t["path"]) >= FAR_H]


def calibration(cam: Path) -> Calibration:
    c = json.loads((cam / "calibration.json").read_text(encoding="utf-8"))["calibration"]
    return Calibration(c["aspect"], c["F"], c["theta"], c["C"], c["person_m"])


def frame_at(run: Path, t: float) -> np.ndarray | None:
    s = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    cap = cv2.VideoCapture(s["uri"])
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
    ok, img = cap.read()
    return img if ok else None


def point_at(tr: dict, t: float) -> list[float] | None:
    p = min(tr["path"], key=lambda q: abs(q[0] - t))
    return p if abs(p[0] - t) <= 0.3 else None


def person_box(p: list[float], W: int, H: int) -> tuple[float, float, float, float]:
    h = p[3] * H
    return p[1] * W - 0.21 * h, p[2] * H - h, p[1] * W + 0.21 * h, p[2] * H


def crop_people(run: Path, t: float, people: list[tuple[list[float], tuple[int, int, int]]], side: int = 300,
                all_tracks: list[dict] | None = None) -> str | None:
    """Вырезка вокруг людей на кадре t: рамки цветами, головы всех видимых людей пикселизованы."""
    img = frame_at(run, t)
    if img is None:
        return None
    H, W = img.shape[:2]
    for tr in all_tracks or []:
        q = point_at(tr, t)
        if q is not None:
            pixelate_head(img, *person_box(q, W, H))
    boxes = [(person_box(p, W, H), c) for p, c in people]
    for (x1, y1, x2, y2), c in boxes:
        pixelate_head(img, x1, y1, x2, y2)
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), c, 3)
    xs = [v for (b, _) in boxes for v in (b[0], b[2])]
    ys = [v for (b, _) in boxes for v in (b[1], b[3])]
    hm = max(b[3] - b[1] for b, _ in boxes)
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    half = max(max(xs) - min(xs), max(ys) - min(ys), hm) * 0.75
    x1, y1, x2, y2 = int(max(0, cx - half)), int(max(0, cy - half)), int(min(W, cx + half)), int(min(H, cy + half))
    return b64(cv2.resize(img[y1:y2, x1:x2], (side, side)))


def background(cam: Path, run: Path | None = None) -> np.ndarray:
    bg = cam / "background.jpg"
    if bg.exists():
        return cv2.imread(str(bg))
    return frame_at(run, json.loads((run / "summary.json").read_text())["start_s"] + 5.0)


def dim(img: np.ndarray, k: float = 0.55) -> np.ndarray:
    return (img * k).astype(np.uint8)


# ---------- блоки ----------

def paths_picture(cam: Path, runs: list[Path]) -> tuple[str, int]:
    img = dim(background(cam, runs[0]), 0.45)
    H, W = img.shape[:2]
    alltr = [tr for r in runs for tr in counted(load_tracks(r)) if len(tr["path"]) >= 10]
    rng = np.random.default_rng(7)
    pick = rng.choice(len(alltr), min(700, len(alltr)), replace=False)
    layer = np.zeros(img.shape, np.float32)
    for i in pick:
        tr = alltr[i]
        pts = np.array([[p[1] * W, p[2] * H] for p in tr["path"]], np.int32)
        down = tr["disappear"]["y"] > tr["appear"]["y"]
        one = np.zeros(img.shape, np.uint8)
        cv2.polylines(one, [pts], False, (60, 200, 250) if down else (250, 170, 70), 2, cv2.LINE_AA)
        layer += one
    img = np.clip(img + np.clip(layer * 0.35, 0, 255), 0, 255).astype(np.uint8)
    return b64(cv2.resize(img, (1280, 720))), len(alltr)


def stops_picture(cam: Path, runs: list[Path]) -> tuple[str, int, float]:
    img = dim(background(cam, runs[0]), 0.5)
    H, W = img.shape[:2]
    stops = []
    for r in runs:
        for tr in counted(load_tracks(r)):
            stops += find_stops(tr["path"], W / H)
    heat = np.zeros((H // 4, W // 4), np.float32)
    for _, x, y, d in stops:
        heat[min(int(y * H / 4), H // 4 - 1), min(int(x * W / 4), W // 4 - 1)] += min(d, 300)
    heat = cv2.GaussianBlur(heat, (0, 0), 9)
    heat = cv2.resize(heat / max(float(np.quantile(heat[heat > 0], 0.995)), 1e-6), (W, H))
    heat = np.clip(heat, 0, 1)
    color = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    a = (np.clip(heat * 1.6, 0, 0.85))[..., None]
    img = (img * (1 - a) + color * a).astype(np.uint8)
    return b64(cv2.resize(img, (1280, 720))), len(stops), float(np.median([s[3] for s in stops]) if stops else 0)


def crossings_picture() -> tuple[str, int, int]:
    scene = cv2.imread(str(BUC / "scene.png"), cv2.IMREAD_UNCHANGED)
    road = road_mask(scene)
    cal = calibration(BUC)
    tracks = load_tracks(M20)
    s = json.loads((M20 / "summary.json").read_text())
    W, H = s["frame_size"]
    axis = road_axis(road, cal, W / H)
    img = dim(background(BUC, M20), 0.5)
    ih, iw = img.shape[:2]
    walk = counted(tracks)
    n = 0
    for tr in walk:
        sp = track_speed(tr["path"], cal)
        rc = road_crossing(tr["path"], road, axis, cal, W / H, sp)
        if rc is not None and rc[0] == 1:
            pts = np.array([[p[1] * iw, p[2] * ih] for p in tr["path"]], np.int32)
            cv2.polylines(img, [pts], False, (80, 80, 245), 3, cv2.LINE_AA)
            cv2.circle(img, (int(rc[1] * iw), int(rc[2] * ih)), 7, (80, 80, 245), -1, cv2.LINE_AA)
            n += 1
    return b64(cv2.resize(img, (1280, 720))), n, len(walk)


def strollers() -> list[str]:
    out = []
    for run, src, keep in ((M20, "classify_before013.jsonl", {70: "stroller", 222: "stroller", 343: "stroller"}),
                           (ROOT / "runs/kabukicho2_sample/20261204_1200", "classify_before013.jsonl", {556: "wheelchair"})):
        f = run / src
        if not f.exists():
            continue
        for r in map(json.loads, f.read_text(encoding="utf-8").splitlines()):
            cls = keep.get(r["track_id"])
            if not cls or cls not in r["crops"]:
                continue
            name = r["crops"][cls]
            img = cv2.imread(str(run / "crops" / name))
            box = next((b for c in r["raw"] if c["crop"] == name for b in c["boxes"] if b[0] == cls), None)
            if img is None:
                continue
            S = img.shape[0]
            # голова человека в вырезке: верхняя часть по центру — пикселизуем
            pixelate_head(img, 0.3 * S, 0.12 * S, 0.7 * S, 0.9 * S)
            if box:
                cv2.rectangle(img, (int(box[2] * S), int(box[3] * S)), (int(box[4] * S), int(box[5] * S)), (60, 200, 250), 3)
            out.append(b64(cv2.resize(img, (300, 300))))
    return out


def riders() -> list[str]:
    out = []
    for run in (M20, ROOT / "runs/kabukicho2_sample/20261204_1200"):
        tracks = load_tracks(run)
        for mode in ("bicycle", "motorcycle"):
            cal = calibration(BUC if run == M20 else KAB)
            fast = [t for t in counted(tracks, mode) if (track_speed(t["path"], cal) or 0.0) >= 2.5]
            cand = sorted(fast, key=lambda t: -max(p[3] for p in t["path"]))[:3]
            for tr in cand[:1 if run != M20 else 2]:
                p = max(tr["path"], key=lambda q: q[3] if q[1] > 0.05 and q[1] < 0.95 and q[2] < 0.97 else 0)
                img = crop_people(run, p[0], [(p, (60, 200, 250))], all_tracks=tracks)
                if img:
                    out.append(img)
    return out[:4]


def groups() -> list[str]:
    pairs = {p["key"]: p for p in json.loads((ROOT / "runs/groups_check/pairs.json").read_text(encoding="utf-8"))}
    ans = json.loads((ROOT / "experiments/011_groups/answers.json").read_text(encoding="utf-8"))["answers"]
    runs = {"bucharest_victoriei": ROOT / "runs/m20", "kabukicho2": ROOT / "runs/kabukicho2_sample/20261204_1200"}
    out = []
    for k, v in ans.items():
        p = pairs.get(k)
        if v != 1 or not p or p["kind"] != "found":
            continue
        run = runs[p["cam"]]
        f = run / "tracks_run.jsonl"
        tracks = load_tracks(run) if not f.exists() else [json.loads(x) for x in f.read_text().splitlines() if x]
        by = {t["track_id"]: t for t in tracks}
        a, b = by.get(p["a"]), by.get(p["b"])
        if not a or not b:
            continue
        t = p["times"][1]
        pa, pb = point_at(a, t), point_at(b, t)
        if pa is None or pb is None:
            continue
        img = crop_people(run, t, [(pa, (60, 200, 250)), (pb, (250, 170, 70))], all_tracks=tracks)
        if img:
            out.append(img)
        if len(out) >= 4:
            break
    return out


def vehicles() -> list[str]:
    page = (ROOT / "runs/vehicles_check/index.html").read_text(encoding="utf-8")
    items = json.loads(re.search(r"const ITEMS = (\[.*?\]), KEY", page, re.S).group(1))
    ans = json.loads((ROOT / "experiments/013_people_in_vehicles/answers.json").read_text(encoding="utf-8"))["answers"]
    good = [it["img"] for it in items if ans.get(it["key"]) == 1]
    return good[:4]


def speed_stats(cam: Path, runs: list[Path]) -> tuple[float, float, int]:
    cal = calibration(cam)
    c = json.loads((cam / "calibration.json").read_text(encoding="utf-8"))
    min_h = c.get("check", {}).get("segments_min_h", 0.10)
    v = [s for r in runs for tr in counted(load_tracks(r)) if (s := track_speed(tr["path"], cal, min_h)) is not None]
    v = np.array(v)
    return float(np.median(v)), float((v < 1.0).mean()), len(v)


def report_shots() -> dict[str, str]:
    """Снимки страницы для города Кабукитё: карта с потоками, профиль суток, входы."""
    ff = shutil.which("firefox")
    rep = ROOT / "runs/kabukicho2_sample/report.html"
    if not ff or not rep.exists():
        return {}
    shot = OUT / "report_kab.png"
    prof = ROOT / "runs/tmp/ffprof"
    prof.mkdir(parents=True, exist_ok=True)
    subprocess.run([ff, "--headless", "--no-remote", "--profile", str(prof), "--window-size=1920,1750",
                    "--screenshot", str(shot), rep.as_uri()], capture_output=True, timeout=120)
    img = cv2.imread(str(shot))
    if img is None:
        return {}
    crops = json.loads((ROOT / "scripts/features_crops.json").read_text()) if (ROOT / "scripts/features_crops.json").exists() else {}
    return {k: b64(img[y1:y2, x1:x2], 90) for k, (x1, y1, x2, y2) in crops.items()}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    kab_cal = json.loads((KAB / "calibration.json").read_text(encoding="utf-8"))["check"]
    paths, n_paths = paths_picture(KAB, KAB_RUNS)
    stops, n_stops, stop_med = stops_picture(KAB, KAB_RUNS)
    cross, n_cross, n_walk = crossings_picture()
    sp_med, sp_slow, sp_n = speed_stats(KAB, KAB_RUNS)
    grid = OUT / "kab_grid.jpg"
    shots = report_shots()
    hours = len(KAB_RUNS)

    def imgs(lst, w=300):
        return "".join(f'<img src="data:image/jpeg;base64,{x}" style="width:{w}px">' for x in lst)

    def block(title, what, who, quality, body):
        return (f'<section><div class="txt"><h2>{title}</h2><p>{what}</p><p class="who"><b>Кому:</b> {who}</p>'
                f'<p class="q"><b>Качество:</b> {quality}</p></div><div class="viz">{body}</div></section>')

    def big(x):
        return f'<img src="data:image/jpeg;base64,{x}" class="wide">'

    blocks = [
        block("Анонимные треки", "Каждый человек — номер, пока он в кадре одной камеры: где появился, где исчез, сколько был, где задерживался. Обрывы за деревьями и людьми сшиваются по времени, месту и движению (+N у номера). Головы пикселизованы, лица и внешность не хранятся.",
              "всем службам — это основа всех чисел ниже", "ручной подсчёт пересечений: Кабукитё полнота 80%, точность 97%; Бухарест 88% и 100%",
              '<video src="../showcase/kabukicho_1200.mp4" controls muted loop autoplay class="wide"></video>'),
        block("Все пути за день", f"700 случайных путей из {n_paths} учтённых пешеходов Кабукитё за {hours} выборочных часов. Жёлтые — идут к камере, синие — от камеры. Сразу видно, где ходят, а где нет.",
              "благоустройство: где люди срезают и где нужна дорожка; транспорт: куда идёт поток", "только люди, которых видели не мельче 6% кадра; обрывки вдали отброшены", big(paths)),
    ]
    if "flows" in shots:
        blocks.append(block("Откуда и куда", "Зоны камеры нарисованы один раз: концы улицы, двери, края кадра. Каждый трек — маршрут «из зоны в зону»; толщина стрелки — число людей.",
                            "транспорт: где нужна остановка и переход; торговля: откуда приходят покупатели", f"маршрут целиком (вход и выход в зонах) — у большинства треков; остальное — обрывы, показаны отдельно", big(shots["flows"])))
    def mid(x):
        return f'<img src="data:image/jpeg;base64,{x}" style="width:640px">'

    if "profile" in shots:
        blocks.append(block("Профиль суток, погода и свет", "Интенсивность по часам, направления «туда — обратно», погода по часам из архива Open-Meteo и тёмное время суток на одном графике.",
                            "транспорт и ГИБДД: часы пик; ЖКХ: когда убирать; безопасность: поток в темноте", "погода — фактические данные по координатам камеры", mid(shots["profile"])))
    if "doors" in shots:
        blocks.append(block("Входы в здания", "Сколько прошло мимо входа и сколько зашло — по трекам, которые кончаются или начинаются у двери.",
                            "торговля и аренда: привлекательность места; туризм", "оценка: вход засчитывается по концу трека у двери", mid(shots["doors"])))
    blocks += [
        block("Метры без разметки", f"Камера сама понимает метры: высота {kab_cal['camera']['height_m']} м и наклон {kab_cal['camera']['tilt_deg']:.0f}° найдены по росту прохожих, ручная разметка не нужна. Сетка — квадраты 1×1 м на земле. Скорость ходьбы — медиана {sp_med:.2f} м/с по {sp_n} пешеходам; медленнее 1 м/с — {sp_slow:.0%}.",
              "ГИБДД: длительность зелёного сигнала по медленным пешеходам; благоустройство: плотность на квадратный метр, ширина тротуара", "на синтетических камерах ошибка до 3%; на настоящих 1,18 и 1,25 м/с при норме 1,2–1,4 — оценка ±15%",
              big(b64(cv2.resize(cv2.imread(str(grid)), (1280, 720)))) if grid.exists() else ""),
        block("Где задерживаются", f"Остановки дольше 5 с: {n_stops}, медиана {stop_med:.0f} с. Чем ярче, тем дольше там стоят в сумме. Витрины, вход в кинотеатр, ожидание у перехода.",
              "благоустройство: скамейки и навесы; торговля: витрины, которые останавливают", "остановка — человек не выходит из круга в полроста", big(stops)),
        block("Детские коляски и кресла-коляски", "Второй этап по трекам: увеличенная вырезка человека проходит через открытую модель YOLOE с текстовыми классами. Считаем объект «коляска», а не человека.",
              "доступная среда: где нужны съезды и пандусы; благоустройство", "проверка человеком: коляски 5 из 5 верно, кресло-коляска 1 из 1 при пороге 0,5; самокаты пока не выдаём (14%)",
              imgs(strollers(), 220)),
        block("Велосипеды и мотоциклы", "Человек на велосипеде или мотоцикле — не пешеход: отделяем курьеров и велосипедистов по объекту под человеком.",
              "транспорт: нужна ли велодорожка; ГИБДД: мотоциклы на тротуаре", "по объекту детектора рядом с человеком", imgs(riders(), 220)),
        block("Компании и одиночки", "Двое «вместе», если идут рядом (до 1,5 м) в одном темпе не меньше 4 с. Расстояния — в метрах по автокалибровке, без внешности.",
              "благоустройство: группы занимают 1,5–2 м тротуара; торговля и туризм", "проверка человеком 60 пар: точность 96%, полнота 88%", imgs(groups(), 220)),
        block("Переходы проезжей части", f"Пешеход пересёк дорогу поперёк её оси — не по зебре. Бухарест, 20 минут: {n_cross} переходов посреди квартала из {n_walk} пешеходов. Карта сцены (тротуар, дорога) — модель Mask2Former, один раз на камеру.",
              "ГИБДД: где нужен переход, светофор или ограждение", "проезжая часть считается только вблизи (человек не мельче 8% кадра) — вдали карта сцены неточна", big(cross)),
        block("Люди в машинах — не пешеходы", "Водитель и пассажиры видны через стекло, детектор находит их как людей. Отсеиваем: рамка внутри машины, ступней не видно, голова ниже крыши.",
              "всем — чтобы пробка не превращалась в толпу пешеходов", "проверка человеком 64 случаев: 49 из 49 верно отсеянных сохранены, ошибок 15 → 2", imgs(vehicles(), 220)),
    ]
    font = {k: base64.b64encode((ROOT / f"src/flow/assets/manrope-{k}.woff2").read_bytes()).decode() for k in ("latin", "cyrillic")}
    html = f"""<!doctype html><html lang="ru"><head><meta charset="utf-8"><title>Flow — что умеет</title><style>
@font-face{{font-family:Manrope;font-weight:200 800;src:url(data:font/woff2;base64,{font["latin"]}) format("woff2");unicode-range:U+0000-00FF,U+2000-206F}}
@font-face{{font-family:Manrope;font-weight:200 800;src:url(data:font/woff2;base64,{font["cyrillic"]}) format("woff2");unicode-range:U+0400-045F}}
*{{box-sizing:border-box;margin:0;padding:0;border:0;border-radius:0}}
body{{background:#09090b;color:#fafafa;font-family:Manrope,system-ui,sans-serif;font-size:14px;padding:20px 24px}}
h1{{font-size:22px;font-weight:800}}.lead{{color:#a1a1aa;margin:4px 0 16px;max-width:1100px}}
section{{background:#18181b;margin-bottom:2px;display:grid;grid-template-columns:360px 1fr;gap:20px;padding:16px}}
h2{{font-size:17px;font-weight:800;margin-bottom:8px}}p{{color:#d4d4d8;line-height:1.5;margin-bottom:8px}}
.who,.q{{color:#a1a1aa;font-size:13px}}.who b,.q b{{color:#fafafa;font-weight:700}}
.viz{{display:flex;flex-wrap:wrap;gap:2px;align-items:flex-start}}.wide{{width:100%;max-width:1280px;display:block}}
</style></head><body><h1>Flow — что видит камера</h1>
<div class="lead">Анонимная аналитика пешеходных потоков по обычной уличной камере. Ниже — каждая возможность на наших видео (Токио, Кабукитё — главная камера; Бухарест — сложный случай с деревьями) и её качество по замерам. Наружу уходят только агрегаты.</div>
{"".join(blocks)}</body></html>"""
    (OUT / "index.html").write_text(html, encoding="utf-8")
    print(OUT / "index.html")


if __name__ == "__main__":
    main()
