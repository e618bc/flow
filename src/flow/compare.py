"""Сравнение вариантов глазами: одни и те же куски видео, обработанные разными вариантами, рядом.

Для каждого куска и варианта пишется ролик с наложением (рамки, номера, хвосты треков, признаки,
точки появления и исчезновения), и страница `index.html`: ролики куска идут синхронно, под ними —
выбор лучшего и поле для замечаний. Ответы хранятся в браузере, кнопка копирует их текстом.

Детекции кэшируются по (веса, вход, нарезка) и куску: варианты, которые отличаются только
трекингом или сшиванием, не прогоняют детектор заново.
"""

from __future__ import annotations

import html
import itertools
import json
import shutil
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import cv2

from flow.detection import Detections, Detector
from flow.pipeline import track_frame
from flow.render import OverlayPainter, VideoWriter
from flow.sources import read_frames
from flow.tracking import PersonTracker, StitchConfig, TrackerConfig


@dataclass
class Variant:
    key: str  # короткое имя для файлов, латиницей
    label: str  # подпись на странице
    weights: str = "weights/yolo26s.pt"
    imgsz: tuple[int, int] = (736, 1280)
    tiles: list[tuple[float, float, float, float]] = field(default_factory=list)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    stitch: StitchConfig = field(default_factory=StitchConfig)


@dataclass
class Clip:
    key: str
    start_s: float  # от начала файла
    duration_s: float
    note: str = ""  # на что смотреть


@dataclass
class Comparison:
    key: str
    title: str
    question: str  # что решаем этим сравнением
    variants: list[Variant]
    clips: list[Clip]


class _Detections:
    def __init__(self) -> None:
        self.detectors: dict[tuple, Detector] = {}
        self.cache: dict[tuple, list[tuple[float, Detections]]] = {}

    def get(self, v: Variant, clip: Clip, t: float, image) -> Detections:
        dkey = (v.weights, v.imgsz, tuple(v.tiles))
        if dkey not in self.detectors:
            self.detectors[dkey] = Detector(v.weights, imgsz=v.imgsz, tiles=v.tiles or None)
        frames = self.cache.setdefault((dkey, clip.key), [])
        for ft, d in frames:
            if abs(ft - t) < 1e-6:
                return d
        d = self.detectors[dkey](image)
        frames.append((t, d))
        return d


WARMUP_S = 6.0  # трекер начинает раньше куска, чтобы люди в начале не «появлялись» посреди кадра


def render_clip(uri: str, clip: Clip, v: Variant, out: Path, fps: float, start_wall: datetime | None,
                dets: _Detections, out_width: int = 960, display_fps: float = 15.0) -> dict:
    """Ролик одного куска одним вариантом; возвращает счётчики для подписи.

    Анализ (детектор и трекер) — с частотой `fps`, как в рабочем конвейере. Видео рисуется чаще,
    `display_fps`, чтобы не дёргалось: кадры между кадрами анализа ждут следующего анализа,
    и рамки на них интерполируются. Задержка только при отрисовке, на трекинг она не влияет.
    """
    every = max(1, round(display_fps / fps))
    warmup = min(WARMUP_S, clip.start_s)
    frames = read_frames(uri, fps * every, clip.start_s - warmup, clip.duration_s + warmup, start_wall)
    first = next(frames, None)
    if first is None:
        return {"tracks": 0, "stitched": 0, "raw_tracks": 0}
    h, w = first.image.shape[:2]
    tracker = PersonTracker(w, h, TrackerConfig(**{**v.tracker.__dict__, "fps": fps}), v.stitch)
    painter = OverlayPainter(w, out_width, step_s=1.0 / fps)
    writer = VideoWriter(out, fps * every)
    poster = out.with_suffix(".jpg")
    poster.unlink(missing_ok=True)
    finished = 0
    pending = []  # кадры между анализами, ждут следующего кадра анализа

    def flush() -> None:
        active = list(tracker.active.values())
        for f in pending:
            if f.t < clip.start_s - 1e-6:  # прогрев: трекер работает, кадры не пишем
                continue
            clock = f.wall_time.strftime("%H:%M:%S") if f.wall_time else f"{f.t:7.1f} s"
            caption = f"{clock}   active: {len(tracker.active)}   stitched: {tracker.stats['stitched']}"
            img = painter.draw(f.image, f.t, active, caption)
            if not poster.exists():  # картинка до загрузки ролика: страница не грузит все видео сразу
                cv2.imwrite(str(poster), img, [cv2.IMWRITE_JPEG_QUALITY, 80])
            writer.write(img)
        pending.clear()

    for i, frame in enumerate(itertools.chain([first], frames)):
        pending.append(frame)
        if i % every == 0:
            done = track_frame(tracker, frame.t, dets.get(v, clip, frame.t, frame.image))
            if frame.t >= clip.start_s - 1e-6:
                finished += len(done)
            painter.finished(done)
            flush()
    flush()
    writer.close()
    return {"tracks": finished + len(tracker.active), "stitched": tracker.stats["stitched"],
            "raw_tracks": tracker.stats["raw_tracks"]}


def build(uri: str, comparisons: list[Comparison], out_dir: Path, fps: float = 5.0,
          start_wall: datetime | None = None) -> Path:
    # собираем во временной папке и подменяем целиком: открытая страница не увидит недописанных роликов
    final_dir, out_dir = out_dir, out_dir.with_name(out_dir.name + ".building")
    shutil.rmtree(out_dir, ignore_errors=True)
    (out_dir / "clips").mkdir(parents=True)
    dets = _Detections()
    stats: dict[str, dict] = {}
    for comp in comparisons:
        for clip in comp.clips:
            for v in comp.variants:
                name = f"{comp.key}__{clip.key}__{v.key}.mp4"
                print(f"{name} …", flush=True)
                stats[name] = render_clip(uri, clip, v, out_dir / "clips" / name, fps, start_wall, dets)
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    (out_dir / "index.html").write_text(_page(comparisons, stats, start_wall), encoding="utf-8")
    shutil.rmtree(final_dir, ignore_errors=True)
    out_dir.rename(final_dir)
    return final_dir / "index.html"


def _page(comparisons: list[Comparison], stats: dict, start_wall: datetime | None) -> str:
    esc = html.escape
    sections = []
    for comp in comparisons:
        n = len(comp.variants)
        rows = []
        for clip in comp.clips:
            qid = f"{comp.key}__{clip.key}"
            when = ""
            if start_wall is not None:
                when = (start_wall + timedelta(seconds=clip.start_s)).strftime("%H:%M:%S") + ", "
            vids = "".join(
                f'<figure><figcaption><b>{"ABCDEFG"[i]}</b>. {esc(v.label)}<br><small>треков: '
                f'{stats[f"{qid}__{v.key}.mp4"]["tracks"]}, сшиваний: {stats[f"{qid}__{v.key}.mp4"]["stitched"]}</small>'
                f'</figcaption><video src="clips/{qid}__{v.key}.mp4" poster="clips/{qid}__{v.key}.jpg" muted playsinline preload="none"></video></figure>'
                for i, v in enumerate(comp.variants)
            )
            choices = "".join(
                f'<label><input type="radio" name="{qid}" value="{v.key}"> {"ABCDEFG"[i]} лучше</label>'
                for i, v in enumerate(comp.variants)
            ) + (f'<label><input type="radio" name="{qid}" value="same"> одинаково</label>'
                 f'<label><input type="radio" name="{qid}" value="all_bad"> все плохо</label>')
            rows.append(
                f'<div class="clip" data-q="{qid}"><h3>Кусок {esc(clip.key)}: {when}{clip.duration_s:.0f} с'
                f'{" — " + esc(clip.note) if clip.note else ""}</h3>'
                f'<div class="ctl"><button class="play">▶ играть вместе</button> <button class="back">⟲ −3 с</button> '
                f'<button class="restart">⏮ сначала</button> скорость <select class="rate"><option>0.5</option>'
                f'<option selected>1</option><option>2</option></select> <span class="time"></span></div>'
                f'<div class="row n{n}">{vids}</div>'
                f'<div class="opts">{choices}</div>'
                f'<textarea placeholder="Что хорошо, что плохо (номер трека, время, где на кадре)"></textarea></div>'
            )
        sections.append(f'<section><h2>{esc(comp.title)}</h2><p class="q">{esc(comp.question)}</p>{"".join(rows)}</section>')

    legend = ("Рамка и номер — человек; «+N» после номера — трек сшит N раз; цветная линия — путь за последние 3 с; "
              "зелёная точка — где человек появился, красная — где исчез (видны 8 с); bike, moto, dog, umbr, bag, case — "
              "признаки трека (велосипед, мотоцикл, собака, зонт, рюкзак или сумка, чемодан). Вверху кадра — часы камеры, "
              "сколько треков сейчас и сколько всего сшиваний.")
    return f"""<!doctype html><meta charset="utf-8"><title>Сравнение вариантов</title>
<style>
body{{font-family:sans-serif;margin:16px;max-width:1900px}} section{{margin-bottom:40px}}
.q{{background:#f4f4f8;padding:8px;border-radius:6px}} .clip{{border:1px solid #ddd;border-radius:6px;padding:8px;margin:12px 0}}
.clip.done{{background:#f3faf3}} .row{{display:grid;gap:8px}} .row.n2{{grid-template-columns:1fr 1fr}} .row.n3{{grid-template-columns:1fr 1fr 1fr}}
figure{{margin:0}} video{{width:100%;background:#000}} figcaption{{font-size:14px;margin-bottom:4px}}
.opts label{{margin-right:16px}} textarea{{width:100%;height:48px;margin-top:6px}} .ctl{{margin:6px 0}} .time{{color:#666;margin-left:8px}}
#bar{{position:sticky;top:0;background:#fff;padding:8px 0;border-bottom:1px solid #ddd;z-index:2}} h3{{margin:4px 0}}
</style>
<h1>Сравнение вариантов</h1>
<p>{legend}</p>
<p>Для каждого куска: «играть вместе» запускает ролики синхронно; клик по ролику — пауза. Отметь, какой вариант лучше, и
напиши, что заметил. Всё сохраняется в браузере; в конце нажми «скопировать ответы» и вставь в чат.</p>
<div id="bar"><span id="count"></span> <button onclick="copyAnswers()">скопировать ответы</button></div>
{"".join(sections)}
<script>
const KEY = "compare-" + location.pathname;
const saved = JSON.parse(localStorage.getItem(KEY) || "{{}}");
const players = [];
function save() {{ localStorage.setItem(KEY, JSON.stringify(saved)); refresh(); }}
function refresh() {{
  const all = document.querySelectorAll('.clip');
  let n = 0;
  all.forEach(c => {{ const a = saved[c.dataset.q] || {{}}; const done = !!(a.choice || a.comment); c.classList.toggle('done', done); if (done) n++; }});
  document.getElementById('count').textContent = `отмечено ${{n}} из ${{all.length}}`;
}}
document.querySelectorAll('.clip').forEach(c => {{
  const q = c.dataset.q, a = saved[q] = saved[q] || {{}};
  const vids = [...c.querySelectorAll('video')];
  c.querySelectorAll('input[type=radio]').forEach(r => {{
    if (a.choice === r.value) r.checked = true;
    r.addEventListener('change', () => {{ a.choice = r.value; save(); }});
  }});
  const ta = c.querySelector('textarea');
  ta.value = a.comment || '';
  ta.addEventListener('input', () => {{ a.comment = ta.value; save(); }});
  const btn = c.querySelector('.play'), time = c.querySelector('.time');
  // подгоняем ролики к первому только при заметном расхождении и не чаще раза в секунду:
  // частая перемотка и есть главный источник тормозов
  let lastSync = 0;
  const sync = (force) => {{
    const now = performance.now();
    if (!force && now - lastSync < 1000) return;
    lastSync = now;
    const t = vids[0].currentTime;
    vids.slice(1).forEach(v => {{ if (Math.abs(v.currentTime - t) > (force ? 0.05 : 0.3)) v.currentTime = t; }});
  }};
  const play = () => {{
    players.forEach(p => {{ if (p !== c) p.pauseAll(); }});  // играет только один кусок
    sync(true); vids.forEach(v => v.play()); btn.textContent = '⏸ пауза';
  }};
  const pause = () => {{ vids.forEach(v => v.pause()); btn.textContent = '▶ играть вместе'; }};
  c.pauseAll = pause;
  players.push(c);
  btn.onclick = () => vids[0].paused ? play() : pause();
  vids.forEach(v => v.onclick = () => vids[0].paused ? play() : pause());
  const seek = t => {{ vids.forEach(v => v.currentTime = t); }};
  c.querySelector('.back').onclick = () => seek(Math.max(0, vids[0].currentTime - 3));
  c.querySelector('.restart').onclick = () => seek(0);
  c.querySelector('.rate').onchange = e => vids.forEach(v => v.playbackRate = +e.target.value);
  vids[0].addEventListener('timeupdate', () => {{ time.textContent = vids[0].currentTime.toFixed(1) + ' с'; if (!vids[0].paused) sync(false); }});
  vids[0].addEventListener('ended', pause);
}});
for (const k of Object.keys(saved)) if (!document.querySelector(`.clip[data-q="${{k}}"]`)) delete saved[k];
function copyAnswers() {{
  navigator.clipboard.writeText(JSON.stringify(saved, null, 1));
  alert('Скопировано — вставь в чат');
}}
refresh();
</script>"""
