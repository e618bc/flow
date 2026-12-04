"""Эксперимент 002: насколько хорошо готовые модели сегментации размечают статичную сцену камеры.

Шаги:
1. Готовим входные кадры: медианный фон (убирает людей и машины) или одиночный кадр.
2. Прогоняем модели сегментации на процессоре, переводим их классы в 7 классов сцены, меряем время.
3. Рисуем полноразмерные наложения (в тяжёлую папку) и лёгкий report.html (в папку эксперимента).

Запуск (Linux):
    HF_HOME=/data/datasets/models/hf_cache python run.py
Запуск (Windows, PowerShell):
    $env:HF_HOME="D:/hf_cache"; python run.py --data-root D:/datasets --out-dir D:/flow_runs/002_scene_segmentation
"""

from __future__ import annotations

import argparse
import base64
import gc
import io
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

# --- Пути по умолчанию (меняются аргументами командной строки) ---
DATA_ROOT = Path("/data/datasets")
VIDEO = DATA_ROOT / "videos/bucharest_2026-12-04/victoriei_2026-12-04_1200_5MMJPzDV51I.mp4"
OUT_DIR = DATA_ROOT / "flow_runs/002_scene_segmentation"
REPORT_DIR = Path(__file__).resolve().parent

REPORT_WIDTH = 960  # ширина картинок и масок в отчёте
STORE_MAX_WIDTH = 1920  # входные кадры больше этой ширины уменьшаем
NUM_THREADS = 6  # физические ядра Ryzen 5 5500

# --- Классы сцены: (имя, подпись, цвет RGB) ---
SCENE_CLASSES = [
    ("other", "прочее", (150, 150, 150)),
    ("road", "дорога", (150, 60, 220)),
    ("walkable", "тротуар / пешеходная зона", (255, 190, 0)),
    ("building", "здание / фасад", (230, 50, 50)),
    ("door", "дверь / вход", (0, 230, 255)),
    ("vegetation", "растительность", (40, 200, 60)),
    ("vehicle", "транспорт", (40, 90, 255)),
]
SCENE_INDEX = {name: i for i, (name, _, _) in enumerate(SCENE_CLASSES)}

# Классы ADE20K (имя из config.id2label) -> класс сцены. Всё, чего нет в таблице, — other.
ADE_TO_SCENE = {
    "road": "road", "dirt track": "road", "runway": "road",
    "sidewalk": "walkable", "floor": "walkable", "path": "walkable",
    "stairs": "walkable", "stairway": "walkable", "step": "walkable",
    "building": "building", "house": "building", "skyscraper": "building", "wall": "building",
    "hovel": "building", "tower": "building", "windowpane": "building", "column": "building",
    "booth": "building", "awning": "building", "canopy": "building", "trade name": "building",
    "door": "door", "screen door": "door",
    "tree": "vegetation", "grass": "vegetation", "plant": "vegetation", "flower": "vegetation",
    "palm": "vegetation", "field": "vegetation",
    "car": "vehicle", "bus": "vehicle", "truck": "vehicle", "van": "vehicle",
    "minibike": "vehicle", "bicycle": "vehicle",
}
# Классы Cityscapes -> класс сцены. Двери в Cityscapes нет.
CITYSCAPES_TO_SCENE = {
    "road": "road", "sidewalk": "walkable", "building": "building", "wall": "building",
    "vegetation": "vegetation", "terrain": "vegetation",
    "car": "vehicle", "truck": "vehicle", "bus": "vehicle", "train": "vehicle",
    "motorcycle": "vehicle", "bicycle": "vehicle",
}

# --- Модели ---
MODELS = {
    "segformer_b5_ade": {
        "title": "SegFormer-B5 (ADE20K)",
        "repo": "nvidia/segformer-b5-finetuned-ade-640-640",
        "kind": "segformer",
        "short_side": 640,
        "mapping": ADE_TO_SCENE,
    },
    "mask2former_swinl_ade": {
        "title": "Mask2Former Swin-L (ADE20K)",
        "repo": "facebook/mask2former-swin-large-ade-semantic",
        "kind": "mask2former",
        "short_side": 640,
        "mapping": ADE_TO_SCENE,
    },
    "mask2former_swins_ade": {
        "title": "Mask2Former Swin-S (ADE20K)",
        "repo": "facebook/mask2former-swin-small-ade-semantic",
        "kind": "mask2former",
        "short_side": 512,
        "mapping": ADE_TO_SCENE,
    },
    "segformer_b5_cityscapes": {
        "title": "SegFormer-B5 (Cityscapes)",
        "repo": "nvidia/segformer-b5-finetuned-cityscapes-1024-1024",
        "kind": "segformer",
        "short_side": 1024,
        "mapping": CITYSCAPES_TO_SCENE,
    },
}

# --- Камеры: id, источник, чем интересна ---
# frames_median: медиана кадров из папки frames/cam<N>/ за указанный час всех дней
# still: одиночный кадр
# video_median: медиана кадров из видео за интервал (секунды от начала файла)
CAMERAS = [
    {"id": "174", "source": "frames_median", "folder": "frames/cam174", "hour": "12",
     "why": "киоски и витрины с дверями, тротуар, дорога"},
    {"id": "385", "source": "frames_median", "folder": "frames/cam385", "hour": "12",
     "why": "фасад с магазинами, широкий тротуар, остановка"},
    {"id": "321", "source": "frames_median", "folder": "frames/cam321", "hour": "12",
     "why": "зебра, тротуары, здания"},
    {"id": "375", "source": "frames_median", "folder": "frames/cam375", "hour": "12",
     "why": "перекрёсток с зебрами, киоск, широкий тротуар"},
    {"id": "388", "source": "frames_median", "folder": "frames/cam388", "hour": "12",
     "why": "газоны, плиточные дорожки, зебра"},
    {"id": "1532", "source": "frames_median", "folder": "frames/cam1532", "hour": "12",
     "why": "фасады, стоянка, тротуар"},
    {"id": "393", "source": "still", "file": "part1_survey/393_2026_10_30_18_00_27.jpeg",
     "why": "набережная: плиточная площадь, газон, вода"},
    {"id": "394", "source": "still", "file": "part1_survey/394_2026_10_31_18_00_27.jpeg",
     "why": "площадь у воды: плитка, газоны, лестница"},
    {"id": "18", "source": "still", "file": "part1_survey/18_2026_11_05_06_00_27.jpeg",
     "why": "газон, плиточные дорожки, зебра, дорога"},
    {"id": "317", "source": "still", "file": "part1_survey/317_2026_11_07_12_00_27.jpeg",
     "why": "плиточная площадь у входа в парк, киоск"},
    {"id": "135_night", "source": "still", "file": "frames/cam135/135_2026_10_26_22_00_27.jpeg",
     "why": "ночь: дорога, тротуар, фары"},
    {"id": "449_night", "source": "still", "file": "frames/cam449/449_2026_10_26_22_00_27.jpeg",
     "why": "ночь: освещённая площадь, зебра"},
    {"id": "bucharest", "source": "video_median", "start_s": 3600, "end_s": 7200, "count": 41,
     "why": "основная демо-камера (Бухарест, Calea Victoriei), 13:00–14:00"},
]


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# ---------------------------------------------------------------- входные кадры


def fit_width(img: Image.Image, max_width: int) -> Image.Image:
    if img.width <= max_width:
        return img
    h = round(img.height * max_width / img.width)
    return img.resize((max_width, h), Image.Resampling.LANCZOS)


def median_image(images: list[Image.Image]) -> Image.Image:
    size = images[0].size
    stack = np.stack([np.asarray(im) for im in images if im.size == size])
    return Image.fromarray(np.median(stack, axis=0).round().astype(np.uint8))


def grab_video_frames(video: Path, start_s: float, end_s: float, count: int) -> list[Image.Image]:
    frames = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, t in enumerate(np.linspace(start_s, end_s, count)):
            out = Path(tmp) / f"{i:03d}.jpg"
            subprocess.run(
                ["ffmpeg", "-v", "error", "-ss", f"{t:.2f}", "-i", str(video),
                 "-frames:v", "1", "-q:v", "2", "-y", str(out)],
                check=True,
            )
            frames.append(fit_width(Image.open(out).convert("RGB"), STORE_MAX_WIDTH))
    return frames


def prepare_input(cam: dict, data_root: Path, video: Path, inputs_dir: Path) -> tuple[Path, str]:
    """Возвращает путь к входному кадру и описание, как он получен."""
    out = inputs_dir / f"{cam['id']}.jpg"
    if cam["source"] == "frames_median":
        files = sorted((data_root / cam["folder"]).glob(f"*_{cam['hour']}_00_27.jpeg"))
        note = f"медиана {len(files)} кадров ({cam['hour']}:00, разные дни)"
        if not out.exists():
            images = [fit_width(Image.open(f).convert("RGB"), STORE_MAX_WIDTH) for f in files]
            median_image(images).save(out, quality=92)
    elif cam["source"] == "still":
        note = f"одиночный кадр {Path(cam['file']).name}"
        if not out.exists():
            fit_width(Image.open(data_root / cam["file"]).convert("RGB"), STORE_MAX_WIDTH).save(out, quality=92)
    elif cam["source"] == "video_median":
        note = f"медиана {cam['count']} кадров видео, {cam['start_s']}–{cam['end_s']} с от начала файла"
        if not out.exists():
            frames = grab_video_frames(video, cam["start_s"], cam["end_s"], cam["count"])
            median_image(frames).save(out, quality=92)
    else:
        raise ValueError(cam["source"])
    return out, note


# ---------------------------------------------------------------- модели


def report_size(img: Image.Image) -> tuple[int, int]:
    return REPORT_WIDTH, round(img.height * REPORT_WIDTH / img.width)


def to_tensor(img: Image.Image, short_side: int):
    """Уменьшаем по короткой стороне с сохранением пропорций (кратно 32), нормализуем как ImageNet."""
    import torch

    scale = short_side / min(img.size)
    w = max(32, round(img.width * scale / 32) * 32)
    h = max(32, round(img.height * scale / 32) * 32)
    arr = np.asarray(img.resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    arr = (arr - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    return torch.from_numpy(arr.transpose(2, 0, 1).copy()).unsqueeze(0)


class Segmenter:
    def __init__(self, spec: dict):
        import torch

        self.spec = spec
        if spec["kind"] == "segformer":
            from transformers import SegformerForSemanticSegmentation

            self.model = SegformerForSemanticSegmentation.from_pretrained(spec["repo"])
        else:
            from transformers import Mask2FormerForUniversalSegmentation

            self.model = Mask2FormerForUniversalSegmentation.from_pretrained(spec["repo"])
        self.model.eval()
        labels = self.model.config.id2label
        self.labels = [labels[i].strip() for i in range(len(labels))]
        lut = np.zeros(len(self.labels), np.uint8)
        for i, name in enumerate(self.labels):
            lut[i] = SCENE_INDEX[spec["mapping"].get(name, "other")]
        self.lut = lut
        self.torch = torch

    def predict(self, img: Image.Image, out_hw: tuple[int, int]) -> np.ndarray:
        """Карта классов модели размером out_hw (высота, ширина)."""
        torch = self.torch
        F = torch.nn.functional
        x = to_tensor(img, self.spec["short_side"])
        with torch.inference_mode():
            if self.spec["kind"] == "segformer":
                logits = self.model(pixel_values=x).logits
                logits = F.interpolate(logits, size=out_hw, mode="bilinear", align_corners=False)
                return logits[0].argmax(0).numpy().astype(np.uint8)
            out = self.model(pixel_values=x)
            # Семантика Mask2Former: сумма по запросам p(класс) * p(маска); последний класс — «пусто».
            cls = out.class_queries_logits[0].softmax(-1)[:, :-1]
            masks = F.interpolate(out.masks_queries_logits, size=out_hw, mode="bilinear", align_corners=False)
            masks = masks[0].sigmoid()
            seg = torch.einsum("qc,qhw->chw", cls, masks)
            return seg.argmax(0).numpy().astype(np.uint8)


def mask_stats(scene: np.ndarray, raw: np.ndarray, labels: list[str]) -> tuple[dict, dict]:
    """Доли пикселей по классам сцены и самые частые исходные классы модели."""
    counts = np.bincount(scene.ravel(), minlength=len(SCENE_CLASSES)) / scene.size
    raw_counts = np.bincount(raw.ravel(), minlength=len(labels)) / raw.size
    top = np.argsort(raw_counts)[::-1][:8]
    shares = {c[0]: round(float(v), 4) for c, v in zip(SCENE_CLASSES, counts)}
    raw_top = {labels[i]: round(float(raw_counts[i]), 4) for i in top if raw_counts[i] > 0.005}
    return shares, raw_top


def finish_entry(entry: dict) -> dict:
    times = list(entry["times_s"].values())
    if times:
        entry["time_median_s"] = round(float(np.median(times)), 2)
        entry["time_min_s"] = round(min(times), 2)
        entry["time_max_s"] = round(max(times), 2)
    return entry


def run_models(model_names: list[str], inputs: list[dict], out_dir: Path, results: dict, results_path: Path) -> None:
    import torch

    torch.set_num_threads(NUM_THREADS)
    for name in model_names:
        spec = MODELS[name]
        log(f"модель {name}: загрузка")
        t0 = time.perf_counter()
        seg = Segmenter(spec)
        load_s = time.perf_counter() - t0
        mask_dir = out_dir / "masks" / name
        mask_dir.mkdir(parents=True, exist_ok=True)
        first = Image.open(inputs[0]["path"]).convert("RGB")
        seg.predict(first, (64, 64))  # прогрев, в замер не входит
        entry = {"title": spec["title"], "repo": spec["repo"], "short_side": spec["short_side"],
                 "load_s": round(load_s, 1), "times_s": {}, "shares": {}, "raw_top": {}}
        for item in inputs:
            img = Image.open(item["path"]).convert("RGB")
            w, h = report_size(img)
            t0 = time.perf_counter()
            raw = seg.predict(img, (h, w))
            dt = time.perf_counter() - t0
            scene = seg.lut[raw]
            Image.fromarray(raw).save(mask_dir / f"{item['id']}_raw.png")
            Image.fromarray(scene).save(mask_dir / f"{item['id']}_scene.png")
            entry["times_s"][item["id"]] = round(dt, 2)
            entry["shares"][item["id"]], entry["raw_top"][item["id"]] = mask_stats(scene, raw, seg.labels)
            log(f"  {name} {item['id']}: {dt:.1f} с")
        # Средняя загрузка процессора за минуту: если другие задачи занимали ядра, замер времени завышен.
        entry["loadavg_1m"] = round(os.getloadavg()[0], 1) if hasattr(os, "getloadavg") else None
        results["models"][name] = finish_entry(entry)
        # Сохраняем после каждой модели, чтобы падение на следующей не стёрло замеры.
        results_path.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
        del seg
        gc.collect()


def recover_from_masks(name: str, inputs: list[dict], out_dir: Path) -> dict | None:
    """Собирает запись модели по готовым маскам и строкам времени из run.log (без запуска модели).

    Нужно, если прогон упал после того, как маски модели уже записаны, а results.json — ещё нет.
    """
    import re

    from transformers import AutoConfig

    spec = MODELS[name]
    mask_dir = out_dir / "masks" / name
    if not all((mask_dir / f"{item['id']}_scene.png").exists() for item in inputs):
        return None
    labels_map = AutoConfig.from_pretrained(spec["repo"]).id2label
    labels = [labels_map[i].strip() for i in range(len(labels_map))]
    times = {}
    log_path = out_dir / "run.log"
    if log_path.exists():
        pattern = re.compile(rf"^\S+\s+{name} (\S+): ([\d.]+) с$")
        for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
            m = pattern.match(line)
            if m:
                times[m.group(1)] = float(m.group(2))  # последний прогон перекрывает предыдущие
    entry = {"title": spec["title"], "repo": spec["repo"], "short_side": spec["short_side"],
             "load_s": None, "loadavg_1m": None, "times_s": {}, "shares": {}, "raw_top": {},
             "recovered_from": "masks + run.log"}
    for item in inputs:
        scene = np.asarray(Image.open(mask_dir / f"{item['id']}_scene.png"))
        raw = np.asarray(Image.open(mask_dir / f"{item['id']}_raw.png"))
        entry["shares"][item["id"]], entry["raw_top"][item["id"]] = mask_stats(scene, raw, labels)
        if item["id"] in times:
            entry["times_s"][item["id"]] = times[item["id"]]
    return finish_entry(entry)


# ---------------------------------------------------------------- наложения и отчёт

PALETTE = np.array([c for _, _, c in SCENE_CLASSES], np.uint8)


def contour_mask(scene: np.ndarray) -> np.ndarray:
    edge = np.zeros(scene.shape, bool)
    edge[:, :-1] |= scene[:, :-1] != scene[:, 1:]
    edge[:-1, :] |= scene[:-1, :] != scene[1:, :]
    return edge


def render_overlay(img: Image.Image, scene: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Полупрозрачная заливка классов + тонкие контуры; класс other не закрашиваем."""
    scene_img = Image.fromarray(scene).resize(img.size, Image.Resampling.NEAREST)
    scene = np.asarray(scene_img)
    base = np.asarray(img, np.float32)
    color = PALETTE[scene].astype(np.float32)
    a = np.where(scene == SCENE_INDEX["other"], 0.0, alpha)[..., None]
    out = base * (1 - a) + color * a
    edge = contour_mask(scene)
    out[edge] = color[edge]
    return Image.fromarray(out.round().astype(np.uint8))


def agreement(a: np.ndarray, b: np.ndarray) -> float:
    return float((a == b).mean())


def png_data_uri(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def render_all(model_names: list[str], inputs: list[dict], out_dir: Path, report_dir: Path, results: dict) -> None:
    img_dir = report_dir / "img"
    img_dir.mkdir(parents=True, exist_ok=True)
    reference = "mask2former_swinl_ade"
    report_cams = []
    for item in inputs:
        img = Image.open(item["path"]).convert("RGB")
        small = img.resize(report_size(img), Image.Resampling.LANCZOS)
        small.save(img_dir / f"{item['id']}.jpg", quality=80, optimize=True)
        cam = {"id": item["id"], "why": item["why"], "note": item["note"],
               "img": f"img/{item['id']}.jpg", "w": small.width, "h": small.height, "models": []}
        scenes = {}
        for name in model_names:
            scene = np.asarray(Image.open(out_dir / "masks" / name / f"{item['id']}_scene.png"))
            scenes[name] = scene
            ov_dir = out_dir / "overlays" / name
            ov_dir.mkdir(parents=True, exist_ok=True)
            render_overlay(img, scene).save(ov_dir / f"{item['id']}.jpg", quality=90)
            m = results["models"][name]
            cam["models"].append({
                "name": name, "title": m["title"], "time_s": m["times_s"].get(item["id"]),
                "shares": m["shares"][item["id"]], "raw_top": m["raw_top"][item["id"]],
                # значения 0, 30, 60, ... — чтобы браузер не исказил индексы классов
                "mask": png_data_uri((scene * 30).astype(np.uint8)),
            })
        if reference in scenes:
            for name in model_names:
                if name != reference:
                    results["agreement"].setdefault(name, {})[item["id"]] = round(
                        agreement(scenes[name], scenes[reference]), 3)
        report_cams.append(cam)
    write_html(report_dir / "report.html", report_cams, results, model_names)


HTML_TEMPLATE = """<!doctype html>
<html lang="ru"><head><meta charset="utf-8">
<title>002 — карта сцены: сравнение моделей сегментации</title>
<style>
body{font:14px/1.4 system-ui,sans-serif;margin:0;background:#1b1b1b;color:#eee}
header{position:sticky;top:0;z-index:5;background:#111;border-bottom:1px solid #444;padding:8px 14px}
header h1{font-size:17px;margin:0 0 6px}
.legend label{display:inline-flex;align-items:center;gap:4px;margin-right:12px;cursor:pointer;white-space:nowrap}
.sw{display:inline-block;width:14px;height:14px;border:1px solid #000}
main{padding:10px 14px}
section{margin:0 0 28px;border-top:2px solid #444;padding-top:8px}
section h2{font-size:16px;margin:4px 0}
.why{color:#bbb}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(360px,1fr));gap:10px;margin-top:6px}
figure{margin:0;background:#262626;padding:6px;border-radius:4px}
figure.big{grid-column:1/-1}
.stack{position:relative;cursor:zoom-in;line-height:0}
figure.big .stack{cursor:zoom-out}
.stack img,.stack canvas{width:100%;display:block}
.stack canvas{position:absolute;left:0;top:0;height:100%}
figcaption{margin-top:4px}
.bar{display:flex;height:10px;margin:4px 0;border:1px solid #000}
.bar span{display:block;height:100%}
.vote label{margin-right:10px;cursor:pointer}
.vote.yes{outline:2px solid #3c3}.vote.no{outline:2px solid #e33}
.small{color:#aaa;font-size:12px}
table{border-collapse:collapse;margin:6px 0}
td,th{border:1px solid #555;padding:3px 8px;text-align:right}
th:first-child,td:first-child{text-align:left}
input[type=text]{width:60%;background:#333;color:#eee;border:1px solid #555;padding:3px}
button{font:inherit;padding:4px 10px;cursor:pointer}
textarea{width:100%;height:120px;background:#333;color:#eee}
</style></head><body>
<header>
<h1>Эксперимент 002 — карта сцены неподвижной камеры: какая модель годится</h1>
<div class="legend" id="legend"></div>
<div style="margin-top:6px">Прозрачность заливки <input type="range" id="alpha" min="0" max="100" value="45">
<label><input type="checkbox" id="edges" checked> контуры</label>
&nbsp;&nbsp;<button id="copy">Скопировать результаты текстом</button> <span id="copied" class="small"></span>
&nbsp;<span class="small">Клик по картинке — увеличить. Отметки сохраняются в браузере.</span></div>
</header>
<main>
<p>Для каждой камеры: слева исходный кадр (для неподвижных камер — медиана многих кадров, чтобы убрать людей и машины),
дальше — та же сцена, размеченная разными моделями. Отметьте для каждой модели «годится» или «нет»:
годится — если дорогу, тротуар/пешеходную зону, здания и входы можно брать как карту сцены почти без ручной правки.
Время — замер на процессоре Ryzen 5 5500 (6 потоков), один кадр.</p>
<div id="summary"></div>
<div id="cams"></div>
<h2>Результаты текстом</h2>
<textarea id="out" readonly></textarea>
</main>
<script>
const CLASSES = __CLASSES__;
const CAMS = __CAMS__;
const SUMMARY = __SUMMARY__;
const TIME_NOTE = __TIME_NOTE__;
const STORE = "flow002_votes_v1";
const votes = JSON.parse(localStorage.getItem(STORE) || "{}");
const enabled = CLASSES.map(c => c.name !== "other");
let alpha = 0.45, edges = true;
const views = [];

function esc(s){return String(s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;","\\"":"&quot;"}[c]));}
function save(){localStorage.setItem(STORE, JSON.stringify(votes)); document.getElementById("out").value = resultsText();}

function buildLegend(){
  const el = document.getElementById("legend");
  CLASSES.forEach((c,i)=>{
    const l = document.createElement("label");
    l.innerHTML = `<input type="checkbox" ${enabled[i]?"checked":""}><span class="sw" style="background:rgb(${c.color})"></span>${esc(c.label)}`;
    l.querySelector("input").onchange = e => {enabled[i] = e.target.checked; redrawAll();};
    el.appendChild(l);
  });
  document.getElementById("alpha").oninput = e => {alpha = e.target.value/100; redrawAll();};
  document.getElementById("edges").onchange = e => {edges = e.target.checked; redrawAll();};
}

function buildSummary(){
  let h = "<table><tr><th>Модель</th><th>Время на кадр, с (медиана)</th><th>мин–макс</th><th>Загрузка, с</th><th>Входное разрешение (короткая сторона)</th><th>Средняя загрузка ЦП за 1 мин во время замера</th><th>Совпадение с Mask2Former Swin-L (медиана по камерам)</th></tr>";
  SUMMARY.forEach(m => {
    h += `<tr><td>${esc(m.title)}</td><td>${m.time_median_s ?? "—"}</td><td>${m.time_min_s ?? "—"}–${m.time_max_s ?? "—"}</td><td>${m.load_s ?? "—"}</td><td>${m.short_side}</td><td>${m.loadavg_1m ?? "—"}</td><td>${m.agreement ?? "—"}</td></tr>`;
  });
  document.getElementById("summary").innerHTML = h + "</table>" + (TIME_NOTE ? `<p class="small">${esc(TIME_NOTE)}</p>` : "");
}

function shareBar(shares){
  return '<div class="bar">' + CLASSES.map(c => {
    const v = shares[c.name] || 0;
    return v > 0 ? `<span title="${esc(c.label)}: ${(v*100).toFixed(1)}%" style="width:${v*100}%;background:rgb(${c.color})"></span>` : "";
  }).join("") + "</div>";
}

function shareText(shares){
  return CLASSES.filter(c=>c.name!=="other" && (shares[c.name]||0) >= 0.005)
    .map(c=>`${c.label} ${(shares[c.name]*100).toFixed(0)}%`).join(", ");
}

function makeFigure(cam, m){
  const fig = document.createElement("figure");
  const stack = document.createElement("div");
  stack.className = "stack";
  const img = document.createElement("img");
  img.src = cam.img; img.loading = "lazy";
  stack.appendChild(img);
  stack.onclick = () => fig.classList.toggle("big");
  fig.appendChild(stack);
  const cap = document.createElement("figcaption");
  if (!m){
    cap.innerHTML = `<b>Исходный кадр</b><div class="small">${esc(cam.note)}</div>`;
    fig.appendChild(cap);
    return fig;
  }
  const canvas = document.createElement("canvas");
  canvas.width = cam.w; canvas.height = cam.h;
  stack.appendChild(canvas);
  const key = cam.id + "|" + m.name;
  const v = votes[key] || "";
  const raw = Object.entries(m.raw_top).map(([k,x])=>`${k} ${(x*100).toFixed(0)}%`).join(", ");
  cap.innerHTML = `<b>${esc(m.title)}</b> — ${m.time_s ?? "?"} с/кадр${shareBar(m.shares)}
    <div class="small">${esc(shareText(m.shares))}</div>
    <div class="small" title="Самые частые исходные классы модели">классы модели: ${esc(raw)}</div>
    <div class="vote ${v==="годится"?"yes":v==="нет"?"no":""}">
      <label><input type="radio" name="${esc(key)}" value="годится" ${v==="годится"?"checked":""}> годится</label>
      <label><input type="radio" name="${esc(key)}" value="нет" ${v==="нет"?"checked":""}> нет</label></div>`;
  cap.querySelectorAll("input[type=radio]").forEach(r => r.onchange = e => {
    votes[key] = e.target.value; save();
    const box = cap.querySelector(".vote");
    box.classList.toggle("yes", e.target.value==="годится"); box.classList.toggle("no", e.target.value==="нет");
  });
  fig.appendChild(cap);
  const mimg = new Image();
  mimg.onload = () => {
    const off = document.createElement("canvas");
    off.width = cam.w; off.height = cam.h;
    const octx = off.getContext("2d");
    octx.drawImage(mimg, 0, 0, cam.w, cam.h);
    const d = octx.getImageData(0, 0, cam.w, cam.h).data;
    const cls = new Uint8Array(cam.w*cam.h);
    for (let i=0;i<cls.length;i++) cls[i] = Math.round(d[i*4]/30);
    const view = {canvas, cls, w: cam.w, h: cam.h};
    views.push(view); draw(view);
  };
  mimg.src = m.mask;
  return fig;
}

function draw(v){
  const ctx = v.canvas.getContext("2d");
  const out = ctx.createImageData(v.w, v.h);
  const o = out.data, c = v.cls, w = v.w, h = v.h;
  const a = Math.round(alpha*255);
  for (let y=0;y<h;y++) for (let x=0;x<w;x++){
    const i = y*w+x, k = c[i];
    if (!enabled[k]) continue;
    const col = CLASSES[k].color;
    let edge = false;
    if (edges){
      edge = (x+1<w && c[i+1]!==k) || (x>0 && c[i-1]!==k) || (y+1<h && c[i+w]!==k) || (y>0 && c[i-w]!==k);
    }
    o[i*4]=col[0]; o[i*4+1]=col[1]; o[i*4+2]=col[2]; o[i*4+3] = edge ? 255 : a;
  }
  ctx.putImageData(out, 0, 0);
}
function redrawAll(){views.forEach(draw);}

function buildCams(){
  const root = document.getElementById("cams");
  CAMS.forEach(cam => {
    const sec = document.createElement("section");
    const ckey = cam.id + "|comment";
    sec.innerHTML = `<h2>Камера ${esc(cam.id)}</h2><div class="why">${esc(cam.why)}</div>
      <div>Комментарий: <input type="text" value="${esc(votes[ckey]||"")}" placeholder="что не так, что важно"></div>`;
    sec.querySelector("input[type=text]").oninput = e => {votes[ckey] = e.target.value; save();};
    const grid = document.createElement("div");
    grid.className = "grid";
    grid.appendChild(makeFigure(cam, null));
    cam.models.forEach(m => grid.appendChild(makeFigure(cam, m)));
    sec.appendChild(grid);
    root.appendChild(sec);
  });
}

function resultsText(){
  const lines = ["Эксперимент 002, оценки «годится / нет»:"];
  CAMS.forEach(cam => {
    const parts = cam.models.map(m => `${m.name}=${votes[cam.id+"|"+m.name] || "?"}`);
    const comment = votes[cam.id+"|comment"];
    lines.push(`камера ${cam.id}: ${parts.join(", ")}${comment ? " // " + comment : ""}`);
  });
  return lines.join("\\n");
}

document.getElementById("copy").onclick = async () => {
  const t = resultsText();
  document.getElementById("out").value = t;
  try { await navigator.clipboard.writeText(t); document.getElementById("copied").textContent = "скопировано"; }
  catch(e) { const ta = document.getElementById("out"); ta.select(); document.execCommand("copy");
    document.getElementById("copied").textContent = "скопировано (или выделите текст внизу страницы)"; }
};

buildLegend(); buildSummary(); buildCams(); document.getElementById("out").value = resultsText();
</script>
</body></html>
"""


def write_html(path: Path, cams: list[dict], results: dict, model_names: list[str]) -> None:
    classes = [{"name": n, "label": label, "color": list(c)} for n, label, c in SCENE_CLASSES]
    summary = []
    for name in model_names:
        m = results["models"][name]
        agr = results["agreement"].get(name)
        summary.append({
            "title": m["title"], "short_side": m["short_side"], "load_s": m.get("load_s"),
            "time_median_s": m.get("time_median_s"), "time_min_s": m.get("time_min_s"),
            "time_max_s": m.get("time_max_s"), "loadavg_1m": m.get("loadavg_1m"),
            "agreement": f"{np.median(list(agr.values())) * 100:.0f}%" if agr else None,
        })
    page = (HTML_TEMPLATE
            .replace("__CLASSES__", json.dumps(classes, ensure_ascii=False))
            .replace("__CAMS__", json.dumps(cams, ensure_ascii=False))
            .replace("__SUMMARY__", json.dumps(summary, ensure_ascii=False))
            .replace("__TIME_NOTE__", json.dumps(results.get("time_note"), ensure_ascii=False)))
    path.write_text(page, encoding="utf-8")
    log(f"отчёт: {path} ({path.stat().st_size / 1e6:.2f} МБ)")


# ---------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", type=Path, default=DATA_ROOT, help="папка датасета хакатона")
    ap.add_argument("--video", type=Path, default=VIDEO, help="видео Бухареста (для медианного фона)")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR, help="тяжёлые результаты (не в git)")
    ap.add_argument("--report-dir", type=Path, default=REPORT_DIR, help="куда положить report.html и картинки")
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--cameras", nargs="+", default=None, help="id камер (по умолчанию все)")
    ap.add_argument("--render-only", action="store_true", help="не запускать модели, взять готовые маски и results.json")
    ap.add_argument("--time-note", default=None, help="пояснение к замерам времени для отчёта (например, о фоновой нагрузке)")
    args = ap.parse_args()

    inputs_dir = args.out_dir / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    cams = [c for c in CAMERAS if args.cameras is None or c["id"] in args.cameras]
    inputs = []
    for cam in cams:
        ready = (inputs_dir / f"{cam['id']}.jpg").exists()
        if cam["source"] == "video_median" and not args.video.exists() and not ready:
            log(f"нет видео {args.video}, камеру {cam['id']} пропускаем")
            continue
        path, note = prepare_input(cam, args.data_root, args.video, inputs_dir)
        inputs.append({"id": cam["id"], "why": cam["why"], "note": note, "path": path})
        log(f"вход {cam['id']}: {note}")

    results_path = args.out_dir / "results.json"
    results = json.loads(results_path.read_text(encoding="utf-8")) if results_path.exists() else {}
    results.setdefault("models", {})
    results["agreement"] = {}
    results["scene_classes"] = {n: label for n, label, _ in SCENE_CLASSES}
    results["mapping"] = {"ade20k": ADE_TO_SCENE, "cityscapes": CITYSCAPES_TO_SCENE}
    if args.time_note is not None:
        results["time_note"] = args.time_note
    if not args.render_only:
        run_models(args.models, inputs, args.out_dir, results, results_path)
    models = []
    for name in args.models:
        if name not in results["models"]:
            entry = recover_from_masks(name, inputs, args.out_dir)
            if entry is None:
                log(f"модель {name}: нет масок для всех камер, в отчёт не попадает")
                continue
            log(f"модель {name}: запись собрана по готовым маскам и run.log")
            results["models"][name] = entry
        models.append(name)
    render_all(models, inputs, args.out_dir, args.report_dir, results)
    results_path.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    shutil.copy(results_path, args.report_dir / "results.json")


if __name__ == "__main__":
    main()
