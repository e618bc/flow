"""Живой поток: анализ камеры в реальном времени и локальная страница с картинкой и счётчиками.

    uv run flow live https://www.youtube.com/watch?v=… --camera configs/cameras/kabukicho2
    uv run flow live rtsp://камера/поток
    uv run flow live запись.mp4 --camera configs/cameras/bucharest_victoriei

Страница — http://localhost:8001: кадр с разметкой (рамки и номера треков, следы, зоны камеры, головы
пикселизованы), рядом счётчики раз в секунду. Отставать нельзя: поток чтения держит только последний кадр,
обработка берёт его, лишние кадры пропускаются. Файл читается с темпом реального времени, как камера.
Трансляцию YouTube открываем через yt-dlp, поток HLS (.m3u8) качаем сами (см. HlsStream).
"""

from __future__ import annotations

import base64
import contextlib
import gzip
import io
import json
import math
import queue
import shutil
import subprocess
import threading
import time
import traceback
import urllib.request
from collections import Counter, deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

import cv2
import numpy as np

from flow.aggregate import FAR_H, Zones
from flow.pipeline import MIN_TRACK_POINTS, track_frame, track_record
from flow.render import OverlayPainter, draw_zones
from flow.sources import is_screen, read_frames, screen_frames
from flow.tracking import PersonTracker, StitchConfig, Track, TrackerConfig

ASSETS = Path(__file__).parent / "assets"
YTDLP_FORMAT = "best[height<=1080]/bestvideo[height<=1080]"  # у трансляций YouTube только видео без звука
SAMPLE_X = 2  # поток чтения выдаёт кадры вдвое чаще анализа: обработка берёт самый свежий
STATS_WINDOW_S = 10.0  # кадры в секунду и задержка — за последние столько секунд
STALE_S = 5.0  # кадр, опоздавший к своему времени больше этого, — хвост зависшего потока, не показываем
NO_FRAMES_S = 3.0  # дольше без кадров — на странице «нет новых кадров»
OUT_WIDTH = 1280
JPEG_QUALITY = 80


def parse_imgsz(text: str) -> tuple[int, int]:
    """Вход детектора: «ВЫСОТАxШИРИНА», как у `flow run`, или одна ширина — высота под кадр 16:9, кратная 32."""
    parts = [int(v) for v in text.lower().split("x")]
    if len(parts) == 2:
        return parts[0], parts[1]
    w = parts[0]
    return math.ceil(w * 9 / 16 / 32) * 32, w


def is_youtube(uri: str) -> bool:
    host = urlparse(uri).netloc.lower()
    return host.endswith("youtube.com") or host.endswith("youtu.be")


def is_hls(uri: str) -> bool:
    u = urlparse(uri)
    return u.scheme in ("http", "https") and u.path.lower().endswith(".m3u8")


def source_label(uri: str) -> str:
    """Подпись источника на странице: без логина и пароля из адреса камеры."""
    u = urlparse(uri)
    if is_youtube(uri):
        return "YouTube, прямая трансляция"
    if u.scheme in ("rtsp", "rtsps", "http", "https", "rtmp", "srt", "udp"):
        return f"{u.scheme}://{u.hostname or ''}"
    return Path(uri).name


def resolve_youtube(uri: str) -> str:
    """Прямая ссылка на поток трансляции (yt-dlp запускаем через uv, как scripts/day.py)."""
    uv = shutil.which("uv")
    if uv is None:
        raise RuntimeError("не найден uv: он нужен, чтобы запустить yt-dlp")
    cmd = [uv, "tool", "run", "--from", "yt-dlp[default,deno]", "yt-dlp", "-g", "-f", YTDLP_FORMAT, uri]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    urls = [line.strip() for line in out.stdout.splitlines() if line.strip().startswith("http")]
    if out.returncode != 0 or not urls:
        raise RuntimeError("yt-dlp не дал ссылку: " + (out.stderr.strip().splitlines() or ["?"])[-1])
    return urls[0]


# --- HLS: плейлист и куски качаем сами ---


@dataclass
class Segment:
    seq: int
    url: str
    duration: float
    wall: float | None  # реальное время начала куска (EXT-X-PROGRAM-DATE-TIME), секунды эпохи


@dataclass
class Playlist:
    segments: list[Segment] = field(default_factory=list)
    variants: list[tuple[int, int, str]] = field(default_factory=list)  # главный плейлист: (высота, битрейт, адрес)
    target: float = 2.0
    ended: bool = False
    init: str | None = None  # EXT-X-MAP: начало потока fMP4


def _attrs(text: str) -> dict[str, str]:
    out, key, val, quoted, cur = {}, "", "", False, ""
    for ch in text + ",":
        if ch == '"':
            quoted = not quoted
        elif ch == "=" and not quoted and not key:
            key, cur = cur, ""
        elif ch == "," and not quoted:
            if key:
                out[key.strip()] = cur.strip()
            key, cur = "", ""
        else:
            cur += ch
    return out


def parse_playlist(text: str, base: str) -> Playlist:
    pl = Playlist()
    seq, wall, dur, variant = 0, None, None, None
    for line in (s.strip() for s in text.splitlines()):
        if not line:
            continue
        if line.startswith("#EXT-X-MEDIA-SEQUENCE:"):
            seq = int(line.split(":", 1)[1])
        elif line.startswith("#EXT-X-TARGETDURATION:"):
            pl.target = float(line.split(":", 1)[1])
        elif line.startswith("#EXT-X-PROGRAM-DATE-TIME:"):
            wall = datetime.fromisoformat(line.split(":", 1)[1].replace("Z", "+00:00")).timestamp()
        elif line.startswith("#EXTINF:"):
            dur = float(line[8:].split(",")[0])
        elif line.startswith("#EXT-X-STREAM-INF:"):
            variant = _attrs(line.split(":", 1)[1])
        elif line.startswith("#EXT-X-MAP:"):
            pl.init = urljoin(base, _attrs(line.split(":", 1)[1]).get("URI", ""))
        elif line.startswith("#EXT-X-ENDLIST"):
            pl.ended = True
        elif not line.startswith("#"):
            url = urljoin(base, line)
            if variant is not None:
                height = int(variant.get("RESOLUTION", "0x0").lower().split("x")[-1] or 0)
                pl.variants.append((height, int(variant.get("BANDWIDTH", 0)), url))
                variant = None
                continue
            d = dur if dur is not None else pl.target
            pl.segments.append(Segment(seq, url, d, wall))
            seq += 1
            wall = wall + d if wall is not None else None
            dur = None
    return pl


def pick_variant(variants: list[tuple[int, int, str]], max_height: int = 1080) -> str:
    """Лучший вариант не выше max_height; если все выше — самый маленький."""
    fit = [v for v in variants if v[0] <= max_height]
    return max(fit)[2] if fit else min(variants)[2]


def _get(url: str, timeout: float = 8.0) -> bytes:
    # плейлист трансляции YouTube хранит весь эфир (до часа, мегабайты), сжатый — в 70 раз меньше
    req = urllib.request.Request(url, headers={"User-Agent": "flow-live", "Accept-Encoding": "gzip"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = r.read()
        return gzip.decompress(data) if r.headers.get("Content-Encoding") == "gzip" else data


class HlsStream(io.RawIOBase):
    """Живой поток HLS: плейлист и куски качаем сами и отдаём PyAV одной лентой (MPEG-TS).

    Зачем сами: TLS внутри PyAV (gnutls) ищет сертификаты по пути CentOS и на других Linux не открывает
    https-куски; к тому же так известно реальное время каждого куска (EXT-X-PROGRAM-DATE-TIME), и видна
    задержка от камеры. Куски качаются параллельно, декодеру отдаются по порядку. Начинаем в `start_s` секундах
    от живого края; если загрузка или декодирование отстали больше чем на `max_behind_s`, куски пропускаем
    и прыгаем к живому краю — очередь не копится.
    """

    def __init__(self, url: str, start_s: float = 3.0, max_behind_s: float = 6.0, timeout: float = 10.0,
                 workers: int = 4):
        super().__init__()
        self.url, self.start_s, self.max_behind_s, self.timeout = url, start_s, max_behind_s, timeout
        self.chunks: queue.Queue[tuple[bytes, float | None, float] | None] = queue.Queue()  # скачанные, по порядку
        self.inflight: queue.Queue[tuple[Segment, Future] | None] = queue.Queue()  # поставленные на загрузку
        self.buf = memoryview(b"")
        self.reading_wall: float | None = None  # реальное время куска, который сейчас читает декодер
        self.skipped_s = 0.0
        self.error: str | None = None
        self._eof = False  # конец отдан декодеру: дальше сразу 0, без нового ожидания
        self._stop = threading.Event()
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="hls-get")
        threading.Thread(target=self._fetch, daemon=True, name="hls-playlist").start()
        threading.Thread(target=self._deliver, daemon=True, name="hls-deliver").start()

    def readable(self) -> bool:
        return True

    def readinto(self, b) -> int:
        while not len(self.buf):
            if self._stop.is_set() or self._eof:
                return 0
            self._drop_backlog()
            try:
                item = self.chunks.get(timeout=self.timeout)
            except queue.Empty:
                item = None
                self.error = self.error or f"нет данных {self.timeout:.0f} с"
            if item is None:
                self._eof = True
                return 0
            self.buf, self.reading_wall = memoryview(item[0]), item[1]
        n = min(len(b), len(self.buf))
        b[:n] = self.buf[:n]
        self.buf = self.buf[n:]
        return n

    def _drop_backlog(self) -> None:
        """Декодер не успевает за сетью: старые куски выбрасываем, оставляем последние start_s секунд."""
        with self.chunks.mutex:
            q = self.chunks.queue
            total = sum(c[2] for c in q if c is not None)
            if total <= self.max_behind_s:
                return
            while q and q[0] is not None and total - q[0][2] >= self.start_s:
                total -= q[0][2]
                self.skipped_s += q.popleft()[2]

    def close(self) -> None:
        self._stop.set()
        self._pool.shutdown(wait=False, cancel_futures=True)
        super().close()

    def _fetch(self) -> None:
        """Плейлист: перечитываем и ставим новые куски на загрузку, не дожидаясь, пока скачаются прежние."""
        url, next_seq, init_sent = self.url, None, False
        fresh = time.monotonic()  # когда в плейлисте последний раз появился новый кусок
        try:
            while not self._stop.is_set():
                t0 = time.monotonic()
                pl = parse_playlist(_get(url).decode("utf-8", "replace"), url)
                if pl.variants:
                    url = pick_variant(pl.variants)
                    continue
                if pl.init and not init_sent:
                    self.inflight.put((Segment(-1, pl.init, 0.0, None), self._pool.submit(_get, pl.init)))
                    init_sent = True
                segs = pl.segments
                if next_seq is None and segs:
                    next_seq = segs[0].seq if pl.ended else live_start(segs, self.start_s)
                new = [s for s in segs if next_seq is not None and s.seq >= next_seq]
                if sum(s.duration for s in new) > self.max_behind_s + self.start_s:  # отстали от живого края
                    keep = live_start(new, self.start_s)
                    self.skipped_s += sum(s.duration for s in new if s.seq < keep)
                    new = [s for s in new if s.seq >= keep]
                for s in new:
                    while self.inflight.qsize() > 8 and not self._stop.is_set():  # запись целиком — не всё сразу
                        self._stop.wait(0.2)
                    if self._stop.is_set():
                        return
                    self.inflight.put((s, self._pool.submit(_get, s.url)))
                    next_seq = s.seq + 1
                if pl.ended and (not segs or next_seq is None or next_seq > segs[-1].seq):
                    break
                if new:
                    fresh = t0
                elif t0 - fresh > max(8.0, 4 * pl.target):  # эфир встал или сервер отдаёт старый плейлист
                    raise TimeoutError(f"плейлист не обновляется {t0 - fresh:.0f} с")
                wait = max(pl.target, 1.0) if new else pl.target / 2
                self._stop.wait(max(0.0, wait - (time.monotonic() - t0)))
        except Exception as e:  # сеть, устаревшая ссылка — источник переподключится
            self.error = f"плейлист: {type(e).__name__}: {e}"
        finally:
            self.inflight.put(None)

    def _deliver(self) -> None:
        """Скачанные куски — декодеру строго по порядку; загрузка отстала от живого края — лишние пропускаем."""
        fails = 0
        while not self._stop.is_set():
            item = self.inflight.get()
            if item is None:
                break
            s, fut = item
            if s.duration > 0 and self.inflight.qsize() * s.duration > self.max_behind_s:
                fut.cancel()
                self.skipped_s += s.duration
                continue
            try:
                data = fut.result(timeout=self.timeout)
            except Exception as e:  # кусок не скачался — пропускаем; пять подряд — переподключение
                self.error = f"кусок {s.seq}: {type(e).__name__}: {e}"
                self.skipped_s += s.duration
                fails += 1
                if fails >= 5:
                    self._stop.set()
                    break
                continue
            fails = 0
            self.chunks.put((data, s.wall, s.duration))
        self.chunks.put(None)


def live_start(segs: list[Segment], start_s: float) -> int:
    """Номер куска, с которого до живого края остаётся не меньше start_s секунд."""
    acc, i = 0.0, len(segs)
    while i > 0 and acc < start_s:
        i -= 1
        acc += segs[i].duration
    return segs[i].seq if segs else 0


# --- темп реального времени и «только последний кадр» ---


class PlayoutClock:
    """Время показа кадров источника по их меткам: темп реального времени, как у камеры.

    Кадр с меткой t показывается в anchor_now + (t − anchor_t). Если источник отстал больше чем на
    `max_behind` (сеть, медленное декодирование), отсчёт начинается заново от текущего момента — догоняем живой
    поток, а не копим очередь. Метки пошли назад или вперёд дальше `max_ahead` (переподключение, пропуск
    кусков) — тоже заново, `epoch` растёт. Выдаваемое время не убывает.
    """

    def __init__(self, max_behind: float = 2.0, max_ahead: float = 1.0):
        self.max_behind, self.max_ahead = max_behind, max_ahead
        self.anchor: tuple[float, float] | None = None
        self.last_t = -math.inf
        self.last_due = -math.inf
        self.epoch = 0  # растёт, когда метки источника скачут
        self.resyncs = 0  # сколько раз догоняли, отстав
        self.late = 0.0  # насколько опоздал последний кадр к своему времени, с

    def due(self, t: float, now: float) -> float:
        d = None if self.anchor is None else self.anchor[1] + t - self.anchor[0]
        self.late = 0.0 if d is None else max(0.0, now - d)
        if d is None or t < self.last_t - 1e-6 or d - now > self.max_ahead:
            self.anchor, d = (t, now), now
            self.epoch += 1
        elif now - d > self.max_behind:
            self.anchor, d = (t, now), now
            self.resyncs += 1
        d = max(d, self.last_due)
        self.last_t, self.last_due = t, d
        return d


class Latest:
    """Последнее значение и его номер. Писатель заменяет, читатель ждёт значения новее своего номера."""

    def __init__(self):
        self._cond = threading.Condition()
        self.seq = 0
        self.value: Any = None

    def put(self, value: Any) -> None:
        with self._cond:
            self.value = value
            self.seq += 1
            self._cond.notify_all()

    def wait_newer(self, seq: int, timeout: float) -> tuple[int, Any]:
        with self._cond:
            self._cond.wait_for(lambda: self.seq > seq, timeout)
            return self.seq, self.value


@dataclass
class Captured:
    image: np.ndarray  # BGR
    due: float  # time.monotonic() момента кадра в живом потоке
    capture: float | None  # реальное время съёмки (секунды эпохи), если источник его сообщает


class FrameSource:
    """Поток чтения: открывает источник, выдаёт кадры с темпом реального времени в `latest`, переподключается."""

    def __init__(self, uri: str, sample_fps: float):
        self.uri, self.sample_fps = uri, sample_fps
        self.is_file = Path(uri).exists() and not is_screen(uri)
        self.latest = Latest()
        self.status = "подключение к источнику"
        self.finished = threading.Event()
        self.stop = threading.Event()
        self.reconnects = 0
        self.resyncs = 0
        self.stale = 0  # кадры, опоздавшие больше STALE_S (хвост зависшего потока), — не показываем
        self.hls_skipped_s = 0.0
        self.last_frame = time.monotonic()  # когда пришёл последний кадр
        self.error: str | None = None  # причина последнего обрыва
        self._thread = threading.Thread(target=self._run, daemon=True, name="source")

    def start(self) -> None:
        self._thread.start()

    def _open(self) -> str | HlsStream:
        if is_screen(self.uri):
            return self.uri
        url = resolve_youtube(self.uri) if is_youtube(self.uri) else self.uri
        return HlsStream(url) if is_hls(url) else url

    def _run(self) -> None:
        delay = 1.0
        while not self.stop.is_set():
            got, self.error = 0, None
            try:
                self.status = "подключение к источнику"
                got = self._read_once()
                if self.is_file:
                    self.status = "запись закончилась"
                    break
                self.status = f"поток прервался ({self.error or 'конец потока'}), переподключаюсь"[:300]
            except Exception as e:
                self.status = f"ошибка источника, переподключаюсь: {type(e).__name__}: {e}"[:300]
                if self.is_file:
                    break
            print(f"источник: {self.status}", flush=True)
            delay = 1.0 if got > 0 else min(delay * 2, 30.0)
            self.reconnects += 1
            self.stop.wait(delay)
        self.finished.set()

    def _read_once(self) -> int:
        src = self._open()
        hls = src if isinstance(src, HlsStream) else None
        clock = PlayoutClock()
        cap_anchor, epoch, n = None, -1, 0
        try:
            reader = screen_frames(src, self.sample_fps) if is_screen(src) else read_frames(src, self.sample_fps)
            with contextlib.closing(reader) as frames:
                for f in frames:
                    if self.stop.is_set():
                        break
                    now = time.monotonic()
                    due = clock.due(f.t, now)
                    if clock.late > STALE_S:  # кадр из прошлого (поток стоял) — живым его не выдаём
                        self.stale += 1
                        continue
                    while (wait := due - time.monotonic()) > 0 and not self.stop.is_set():
                        time.sleep(min(wait, 0.2))
                    capture = None
                    if hls is not None:
                        if clock.epoch != epoch:  # метки скакнули — привязка к реальному времени заново
                            epoch, cap_anchor = clock.epoch, (f.t, hls.reading_wall)
                        if cap_anchor[1] is not None:
                            capture = cap_anchor[1] + f.t - cap_anchor[0]
                        self.hls_skipped_s = hls.skipped_s
                    self.latest.put(Captured(f.image, due, capture))
                    self.last_frame = time.monotonic()
                    if n == 0:
                        self.status = "идёт"
                    n += 1
                    self.resyncs = clock.resyncs
        finally:
            if hls is not None:
                self.error = hls.error
                hls.close()
        return n


# --- счётчики сеанса ---


class LiveStats:
    """Счётчики сеанса. Наружу — только числа: сколько людей, потоки между зонами, скорость обработки."""

    def __init__(self, zones: list[dict] | None = None, window_s: float = STATS_WINDOW_S):
        """zones — нарисованные (с многоугольниками) или найденные автоматически (центры x, y из stats.json)."""
        self.zones = None
        if zones and all(z.get("polygon") for z in zones):
            self.zones = Zones(zones, [])
        elif zones:
            self.zones = Zones([], [])
            self.zones.centers = np.array([[z["x"], z["y"]] for z in zones])
            self.zones.zones = [{"id": z["id"], "name": z["name"], "kind": "edge", "polygon": None} for z in zones]
        self.window_s = window_s
        self.lock = threading.Lock()
        self.started_wall = datetime.now()
        self.started_mono = time.monotonic()
        self.frames = 0
        self.skipped = 0  # кадры чтения, которые обработка не успела взять
        self.in_frame = 0
        self.passed = 0  # законченные треки людей (как в отчёте: хотя бы раз не мельче FAR_H)
        self.far = 0  # обрывки вдали — не считаем
        self.flows: Counter = Counter()  # (зона появления, зона исчезновения) → людей
        self.breaks = 0  # начались или кончились вне зон (обрыв за помехой)
        self.recent: deque = deque()  # (момент выдачи, задержка обработки, задержка от съёмки, время детектора)

    def track(self, rec: dict) -> None:
        with self.lock:
            if max(p[3] for p in rec["path"]) < FAR_H:
                self.far += 1
                return
            self.passed += 1
            if self.zones is not None:
                a, d = self.zones.classify(rec["appear"]), self.zones.classify(rec["disappear"])
                if a >= 0 and d >= 0:
                    self.flows[(a, d)] += 1
                else:
                    self.breaks += 1

    def frame(self, published: float, due: float, capture_lag: float | None, in_frame: int, skipped: int,
              detect_s: float = 0.0) -> None:
        with self.lock:
            self.frames += 1
            self.skipped += skipped
            self.in_frame = in_frame
            self.recent.append((published, published - due, capture_lag, detect_s))
            while self.recent and self.recent[0][0] < published - self.window_s:
                self.recent.popleft()

    def snapshot(self, now: float | None = None) -> dict:
        now = time.monotonic() if now is None else now
        with self.lock:
            rec = [r for r in self.recent if r[0] >= now - self.window_s]
            span = min(self.window_s, now - self.started_mono)
            lags = [r[2] for r in rec if r[2] is not None]
            zones = self.zones.zones if self.zones is not None else []
            flows = [{"from": zones[a]["id"], "from_name": zones[a]["name"], "to": zones[b]["id"],
                      "to_name": zones[b]["name"], "n": n} for (a, b), n in self.flows.most_common()]
            return {
                "started": self.started_wall.isoformat(timespec="seconds"),
                "uptime_s": round(now - self.started_mono, 1),
                "in_frame": self.in_frame if rec else 0,
                "passed": self.passed,
                "far_fragments": self.far,
                "fps": round(len(rec) / span, 2) if span > 0 else 0.0,
                "latency_s": round(float(np.mean([r[1] for r in rec])), 3) if rec else None,
                "latency_max_s": round(max(r[1] for r in rec), 3) if rec else None,
                "live_lag_s": round(float(np.mean(lags)), 2) if lags else None,
                "detect_ms": round(1000 * float(np.mean([r[3] for r in rec]))) if rec else None,
                "frames": self.frames,
                "skipped": self.skipped,
                "zones": [{"id": z["id"], "name": z["name"]} for z in zones],
                "flows": flows,
                "breaks": self.breaks,
            }


# --- сеанс: детектор, трекер, наложение ---


def resolve_camera(camera: Path | None) -> Path | None:
    """Папка камеры: как задана; если в ней нет camera.json — камера с тем же именем в папке данных
    (data/cameras/ИМЯ), затем готовые настройки (configs/cameras/ИМЯ). Не нашлась — эфир без названия и зон."""
    if camera is None:
        return None
    from flow.camera import PRESETS, default_data

    for c in (camera, default_data() / "cameras" / camera.name, PRESETS / camera.name):
        if (c / "camera.json").exists():
            if c != camera:
                print(f"Камера: {c}", flush=True)
            if not (c / "stats.json").exists():
                print("У камеры ещё нет статистики (stats.json) — эфир без зон и потоков между ними. "
                      "Зоны появятся после flow analyze по этой камере.", flush=True)
            return c
    print(f"Папка камеры не найдена: {camera} — эфир без названия и зон.", flush=True)
    return None


def draw_zone_marks(img: np.ndarray, zones: list[dict]) -> None:
    """Зоны, найденные автоматически: буква в центре зоны (многоугольников у них нет)."""
    H, W = img.shape[:2]
    for z in zones:
        x, y = int(z["x"] * W), int(z["y"] * H)
        cv2.rectangle(img, (x - 16, y - 18), (x + 16, y + 14), (250, 250, 250), -1)
        cv2.putText(img, z["id"], (x - 10, y + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (11, 9, 9), 2, cv2.LINE_AA)


class LiveSession:
    def __init__(self, uri: str, camera: Path | None, fps: float, imgsz: tuple[int, int], weights: str,
                 drawn_zones: bool = False):
        from flow.detection import Detector

        camera = resolve_camera(camera)
        cam = json.loads((camera / "camera.json").read_text(encoding="utf-8")) if camera else {}
        self.title = cam.get("title") or (camera.name if camera else "")
        # зоны по умолчанию — те, что система сама нашла по этой камере (stats.json папки данных); нарисованные — по флагу
        stats = camera / "stats.json" if camera else None
        if drawn_zones:
            self.zones: list[dict] = cam.get("zones") or []
        elif stats is not None and stats.exists():
            self.zones = [z for z in json.loads(stats.read_text(encoding="utf-8")).get("zones", []) if z.get("x") is not None]
        else:
            self.zones = []
        self.fps = fps
        self.uri = uri
        self.detector = Detector(weights, imgsz=imgsz)
        self.source = FrameSource(uri, fps * SAMPLE_X)
        self.stats = LiveStats(self.zones)
        self.jpeg = Latest()
        self.tracker: PersonTracker | None = None
        self.painter: OverlayPainter | None = None
        self.size = (0, 0)
        self.stitch = StitchConfig()
        self.stop = threading.Event()

    def info(self) -> dict:
        s = self.source
        status, idle = s.status, time.monotonic() - s.last_frame
        if status == "идёт" and idle > NO_FRAMES_S:
            status = f"нет новых кадров {idle:.0f} с"
        return {"title": self.title, "source": source_label(self.uri), "status": status, "is_file": s.is_file,
                "detector": self.detector.name, "device": self.detector.device, "target_fps": self.fps,
                "frame_size": list(self.size), "reconnects": s.reconnects, "resyncs": s.resyncs, "stale": s.stale,
                "hls_skipped_s": round(s.hls_skipped_s, 1), "max_gap_s": self.stitch.max_gap_s}

    def snapshot(self) -> dict:
        return {**self.stats.snapshot(), **self.info()}

    def _finish(self, done: list[Track]) -> None:
        if self.painter is not None:
            self.painter.finished(done)
        w, h = self.size
        for tr in done:
            if len(tr.points) >= MIN_TRACK_POINTS:
                self.stats.track(track_record(tr, w, h, self.stitch.edge_margin))

    def run(self) -> None:
        """Обработка: берёт самый свежий кадр, не чаще fps раз в секунду."""
        self.source.start()
        mono0 = self.stats.started_mono
        step = 1.0 / self.fps
        seq, last_due = 0, -math.inf
        while not self.stop.is_set():
            new_seq, item = self.source.latest.wait_newer(seq, 0.5)
            if new_seq == seq:
                if self.source.finished.is_set():
                    break
                continue
            skipped, seq = new_seq - seq - 1, new_seq
            if item.due < last_due + step - 0.02:
                continue  # чаще заданного fps не анализируем: ждём следующий кадр
            last_due = item.due
            try:
                self._process(item, item.due - mono0, skipped)
            except Exception:  # один сбойный кадр не должен останавливать показ
                traceback.print_exc()
        if self.tracker is not None:
            self._finish(self.tracker.flush())

    def _process(self, item: Captured, t: float, skipped: int) -> None:
        img = item.image
        h, w = img.shape[:2]
        if (w, h) != self.size:  # первый кадр или поток сменил размер — трекер заново
            if self.tracker is not None:
                self._finish(self.tracker.flush())
            self.size = (w, h)
            self.tracker = PersonTracker(w, h, TrackerConfig(fps=self.fps), self.stitch)
            self.painter = OverlayPainter(w, min(OUT_WIDTH, w))
        t0 = time.perf_counter()
        dets = self.detector(img)
        detect_s = time.perf_counter() - t0
        self._finish(track_frame(self.tracker, t, dets))
        active = list(self.tracker.active.values())
        visible = sum(1 for tr in active if tr.last.t == t)
        if self.zones and all(z.get("polygon") for z in self.zones):
            draw_zones(img, self.zones)  # кадр больше никому не нужен — рисуем прямо на нём
        elif self.zones:
            draw_zone_marks(img, self.zones)
        clock = datetime.fromtimestamp(self.stats.started_wall.timestamp() + t).strftime("%H:%M:%S")
        out = self.painter.draw(img, t, active, clock)
        jpg = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])[1].tobytes()
        self.jpeg.put(jpg)
        lag = time.time() - item.capture if item.capture is not None else None
        self.stats.frame(time.monotonic(), item.due, lag, visible, skipped, detect_s)


# --- веб-страница ---


def mjpeg_part(jpeg: bytes) -> bytes:
    return b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n"


def page(session: LiveSession) -> bytes:
    fonts = {k: base64.b64encode((ASSETS / f"manrope-{k}.woff2").read_bytes()).decode() for k in ("latin", "cyrillic")}
    html = (PAGE.replace("__STATS__", json.dumps(session.snapshot(), ensure_ascii=False))
            .replace("__FONT_LATIN__", fonts["latin"]).replace("__FONT_CYRILLIC__", fonts["cyrillic"]))
    return html.encode("utf-8")


class _Handler(BaseHTTPRequestHandler):
    server: _Server

    def log_message(self, *args) -> None:  # тишина в консоли: запросы раз в секунду
        pass

    def _send(self, body: bytes, ctype: str, code: int = 200) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        s = self.server.session
        path = urlparse(self.path).path
        try:
            if path == "/":
                self._send(page(s), "text/html; charset=utf-8")
            elif path == "/stats.json":
                self._send(json.dumps(s.snapshot(), ensure_ascii=False).encode(), "application/json; charset=utf-8")
            elif path == "/frame.jpg":
                jpg = s.jpeg.value
                if jpg:
                    self._send(jpg, "image/jpeg")
                else:
                    self._send("кадра ещё нет".encode(), "text/plain; charset=utf-8", 503)
            elif path == "/stream.mjpg":
                self._stream(s)
            else:
                self._send("нет такой страницы".encode(), "text/plain; charset=utf-8", 404)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _stream(self, s: LiveSession) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        seq = 0
        while not s.stop.is_set():
            new, jpg = s.jpeg.wait_newer(seq, 1.0)
            if new == seq or jpg is None:
                continue
            seq = new  # медленный клиент получает только свежие кадры, очередь не копится
            self.wfile.write(mjpeg_part(jpg))
            self.wfile.flush()


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    session: LiveSession


def serve(uri: str, camera: Path | None, fps: float, imgsz: tuple[int, int], weights: str,
          port: int = 8001, host: str = "127.0.0.1", drawn_zones: bool = False) -> dict:
    server = _Server((host, port), _Handler)  # порт занят — ошибка сразу, до загрузки детектора
    session = LiveSession(uri, camera, fps, imgsz, weights, drawn_zones)
    server.session = session
    threading.Thread(target=server.serve_forever, daemon=True, name="http").start()
    print(f"Страница: http://localhost:{port}   источник: {source_label(uri)}   остановить: Ctrl+C", flush=True)
    worker = threading.Thread(target=session.run, daemon=True, name="process")
    worker.start()
    try:
        while True:
            time.sleep(10)
            snap = session.snapshot()
            print(f"{datetime.now():%H:%M:%S}  {snap['status']}  кадр/с {snap['fps']}  задержка {snap['latency_s']} с"
                  f"  от съёмки {snap['live_lag_s'] if snap['live_lag_s'] is not None else '—'} с  в кадре {snap['in_frame']}  прошли {snap['passed']}", flush=True)
    except KeyboardInterrupt:
        pass
    session.stop.set()
    session.source.stop.set()
    worker.join(timeout=5)
    server.shutdown()
    return session.snapshot()


PAGE = r"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Система анализа общественного трафика: живой поток</title>
<style>
@font-face{font-family:Manrope;font-weight:200 800;font-display:block;src:url(data:font/woff2;base64,__FONT_LATIN__) format("woff2");unicode-range:U+0000-00FF,U+0131,U+0152-0153,U+02BB-02BC,U+02C6,U+02DA,U+02DC,U+2000-206F,U+2074,U+20AC,U+2122,U+2191,U+2193,U+2212,U+2215,U+FEFF,U+FFFD}
@font-face{font-family:Manrope;font-weight:200 800;font-display:block;src:url(data:font/woff2;base64,__FONT_CYRILLIC__) format("woff2");unicode-range:U+0301,U+0400-045F,U+0490-0491,U+04B0-04B1,U+2116}
:root{--z950:#09090b;--z900:#18181b;--z800:#27272a;--z500:#71717a;--z400:#a1a1aa;--z300:#d4d4d8;--z50:#fafafa;--live:#4ade80;--warn:#fbbf24}
*{box-sizing:border-box;margin:0;padding:0;border:0;border-radius:0}
html,body{background:var(--z950);color:var(--z50);font-family:Manrope,system-ui,sans-serif;font-size:13px;line-height:1.4;-webkit-font-smoothing:antialiased}
.wrap{padding:14px 18px;display:grid;grid-template-rows:auto 1fr;gap:12px;height:100vh}
header{display:flex;align-items:baseline;gap:18px}
.brand{font-weight:800;font-size:20px;letter-spacing:-.02em}
.cam{font-size:15px;font-weight:600}
.sub{color:var(--z400)}
#status{margin-left:auto;font-weight:600;color:var(--z400)}
#status.on{color:var(--live)}#status.warn{color:var(--warn)}
main{display:grid;grid-template-columns:minmax(0,1fr) 340px;gap:2px;min-height:0}
.view{display:flex;align-items:flex-start;justify-content:center;min-height:0}
.view img{display:block;max-width:100%;max-height:calc(100vh - 70px);object-fit:contain}
aside{display:grid;gap:2px;align-content:start;overflow:auto}
.kpi{background:var(--z900);padding:12px 14px}
.kpi .v{font-size:34px;font-weight:700;letter-spacing:-.02em;font-variant-numeric:tabular-nums;line-height:1.1}
.kpi .l{color:var(--z300);margin-top:3px}
.kpi .n{color:var(--z500);font-size:11px;margin-top:2px}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:2px}
.pair .v{font-size:26px}
.panel{background:var(--z900);padding:12px 14px}
.panel h3{font-size:11px;font-weight:600;color:var(--z300);margin-bottom:8px;text-transform:uppercase;letter-spacing:.06em}
.flow{display:grid;grid-template-columns:minmax(0,1fr) auto;gap:0 10px;padding:6px 0;align-items:center}
.flow+.flow{border-top:2px solid var(--z950)}
.flow .n{font-size:18px;font-weight:700;font-variant-numeric:tabular-nums;grid-row:span 2}
.leg{white-space:nowrap;overflow:hidden;text-overflow:ellipsis;color:var(--z400);font-size:12px}
.leg b{color:var(--z500);font-weight:500;display:inline-block;width:16px}
.z{display:inline-block;min-width:16px;text-align:center;background:var(--z50);color:var(--z950);font-weight:800;margin-right:6px;font-size:11px}
.zn{color:var(--z500);font-size:11px}
.meta{color:var(--z500);font-size:11px;background:var(--z900);padding:10px 14px}
.empty{color:var(--z500)}
</style></head><body><div class="wrap">
<header><div class="brand">Система анализа общественного трафика</div><div class="cam" id="title"></div><div class="sub" id="source"></div><div id="status"></div></header>
<main>
<div class="view"><img id="video" src="/frame.jpg" alt="кадр камеры с разметкой"></div>
<aside>
<div class="kpi"><div class="v" id="in_frame">0</div><div class="l">людей в кадре сейчас</div></div>
<div class="kpi"><div class="v" id="passed">0</div><div class="l">прошли с начала сеанса</div><div class="n" id="passed_note"></div></div>
<div class="pair">
<div class="kpi"><div class="v" id="fps">0</div><div class="l">кадров в секунду анализа</div><div class="n" id="fps_note"></div></div>
<div class="kpi"><div class="v" id="latency">0</div><div class="l">задержка обработки, с</div><div class="n" id="latency_note"></div></div>
</div>
<div class="kpi"><div class="v" id="started"></div><div class="l">начало сеанса</div><div class="n" id="uptime"></div></div>
<div class="panel" id="flows_panel"><h3>Потоки между зонами</h3><div id="flows"></div></div>
<div class="meta" id="meta"></div>
</aside>
</main></div>
<script>
const $ = id => document.getElementById(id);
const num = (v, d = 0) => v == null ? "нет" : Number(v).toLocaleString("ru-RU", {minimumFractionDigits: d, maximumFractionDigits: d});
const dur = s => { s = Math.floor(s); const h = Math.floor(s / 3600), m = Math.floor(s % 3600 / 60);
  return h ? `${h} ч ${m} мин` : m ? `${m} мин ${s % 60} с` : `${s} с`; };
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
function show(d) {
  $("title").textContent = d.title || "Камера";
  $("source").textContent = d.source;
  const st = $("status");
  st.textContent = d.status === "идёт" ? (d.is_file ? "запись в темпе реального времени" : "в эфире") : d.status;
  st.className = d.status === "идёт" ? "on" : "warn";
  $("in_frame").textContent = num(d.in_frame);
  $("passed").textContent = num(d.passed);
  $("passed_note").textContent = `засчитываем через ${num(d.max_gap_s)} с после ухода из кадра`;
  $("fps").textContent = num(d.fps, 1);
  $("fps_note").textContent = `не больше ${num(d.target_fps)}`;
  $("latency").textContent = d.latency_s == null ? "нет" : num(d.latency_s, 2);
  $("latency_note").textContent = d.live_lag_s != null ? `от съёмки ${num(d.live_lag_s, 1)} с с доставкой YouTube` : "";
  const t0 = new Date(d.started);
  $("started").textContent = t0.toLocaleTimeString("ru-RU");
  $("uptime").textContent = `${t0.toLocaleDateString("ru-RU")}, идёт ${dur(d.uptime_s)}`;
  const fp = $("flows_panel");
  fp.style.display = d.zones.length ? "" : "none";
  if (d.zones.length) {
    const rows = d.flows.slice(0, 5).map(f => `<div class="flow">` +
      `<div class="leg"><b>из</b><span class="z">${esc(f.from)}</span>${esc(f.from_name)}</div><div class="n">${num(f.n)}</div>` +
      `<div class="leg"><b>в</b><span class="z">${esc(f.to)}</span>${esc(f.to_name)}</div></div>`).join("");
    $("flows").innerHTML = d.flows.length
      ? rows + `<div class="zn" style="margin-top:6px">ещё ${num(d.breaks)} человек появились или пропали вне зон</div>`
      : `<div class="empty">пока никто не прошёл из зоны в зону</div>`;
  }
  const size = d.frame_size[0] ? `кадр ${d.frame_size[0]}×${d.frame_size[1]}` : "";
  $("meta").textContent = [`детектор ${d.detector}, ${d.device === "cuda" ? "видеокарта" : "процессор"}` +
    (d.detect_ms != null ? `, ${num(d.detect_ms)} мс на кадр` : ""), size,
    `обработано кадров ${num(d.frames)}, пропущено ради реального времени ${num(d.skipped)}`,
    d.reconnects ? `переподключений ${num(d.reconnects)}` : ""].filter(Boolean).join("; ");
}
show(__STATS__);
async function poll() {
  try { show(await (await fetch("/stats.json", {cache: "no-store"})).json()); } catch (e) { $("status").textContent = "нет связи с сервером"; $("status").className = "warn"; }
}
setInterval(poll, 1000);
const video = $("video");
function stream() { video.src = "/stream.mjpg?" + Date.now(); }
video.onerror = () => setTimeout(stream, 2000);
window.addEventListener("load", () => setTimeout(stream, 300));
</script></body></html>
"""
