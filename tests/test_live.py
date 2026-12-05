"""Живой поток: темп реального времени, «только последний кадр», плейлист HLS, счётчики сеанса."""

import threading
from pathlib import Path

from flow.live import (
    HlsStream,
    Latest,
    LiveStats,
    PlayoutClock,
    Segment,
    live_start,
    mjpeg_part,
    parse_imgsz,
    parse_playlist,
    pick_variant,
    source_label,
)


def test_imgsz_like_run_or_single_width():
    assert parse_imgsz("736x1280") == (736, 1280)
    assert parse_imgsz("640") == (384, 640)  # 16:9, кратно 32 — как готовые экспорты OpenVINO
    assert parse_imgsz("1280") == (736, 1280)


def test_clock_paces_frames_by_their_timestamps():
    c = PlayoutClock()
    assert c.due(100.0, now=50.0) == 50.0
    assert c.due(100.5, now=50.1) == 50.5  # кадр на полсекунды позже — и показать на полсекунды позже
    assert c.due(101.0, now=50.6) == 51.0
    assert c.resyncs == 0 and c.epoch == 1


def test_clock_catches_up_instead_of_falling_behind():
    c = PlayoutClock(max_behind=2.0)
    c.due(0.0, now=0.0)
    assert c.due(1.0, now=1.5) == 1.0  # отстали на 0,5 с — терпим
    assert c.due(2.0, now=5.0) == 5.0  # отстали на 3 с — отсчёт заново от текущего момента
    assert c.resyncs == 1
    assert c.due(2.5, now=5.1) == 5.5


def test_clock_restarts_on_jumps_and_never_goes_back():
    c = PlayoutClock(max_ahead=1.0)
    c.due(10.0, now=0.0)
    d = c.due(5.0, now=0.2)  # метки пошли назад: переподключение
    assert d == 0.2 and c.epoch == 2
    d2 = c.due(50.0, now=0.3)  # пропущенные куски: метки прыгнули вперёд — не ждём 45 с
    assert d2 == 0.3 and c.epoch == 3
    assert c.due(50.0, now=0.3) >= d2


def test_clock_reports_how_late_a_frame_is():
    c = PlayoutClock(max_behind=2.0)
    c.due(0.0, now=0.0)
    c.due(1.0, now=1.3)
    assert abs(c.late - 0.3) < 1e-9
    c.due(2.0, now=40.0)  # поток стоял: кадр опоздал на 38 с — живым его не показывают
    assert abs(c.late - 38.0) < 1e-9
    c.due(2.2, now=40.2)
    assert c.late < 1e-9


def test_hls_stream_ends_once_and_keeps_the_reason():
    hls = HlsStream("http://127.0.0.1:9/live.m3u8", timeout=5.0)  # порт закрыт: соединение отклонено сразу
    buf = bytearray(16)
    assert hls.readinto(buf) == 0
    assert hls.error and "плейлист" in hls.error
    assert hls.readinto(buf) == 0  # после конца — сразу конец, без нового ожидания
    hls.close()


def test_latest_keeps_only_newest_value():
    slot = Latest()
    for i in range(5):
        slot.put(i)
    seq, value = slot.wait_newer(0, timeout=0.01)
    assert (seq, value) == (5, 4)  # промежуточные кадры пропущены, номер показывает сколько
    assert slot.wait_newer(5, timeout=0.01) == (5, 4)  # нового нет — тот же номер по таймауту


def test_latest_wakes_waiting_reader():
    slot = Latest()
    got = []
    t = threading.Thread(target=lambda: got.append(slot.wait_newer(0, timeout=2.0)))
    t.start()
    slot.put("frame")
    t.join(1.0)
    assert got == [(1, "frame")]


MASTER = """#EXTM3U
#EXT-X-STREAM-INF:BANDWIDTH=800000,RESOLUTION=640x360
low/index.m3u8
#EXT-X-STREAM-INF:BANDWIDTH=4500000,RESOLUTION=1920x1080
hd/index.m3u8
#EXT-X-STREAM-INF:BANDWIDTH=9000000,RESOLUTION=3840x2160
uhd/index.m3u8
"""

MEDIA = """#EXTM3U
#EXT-X-VERSION:3
#EXT-X-TARGETDURATION:1
#EXT-X-MEDIA-SEQUENCE:40
#EXT-X-PROGRAM-DATE-TIME:2026-12-05T09:00:05.000+00:00
#EXTINF:0.7,
seg40.ts
#EXTINF:1.0,
https://cdn.example/seg41.ts
#EXTINF:1.0,
seg42.ts
"""


def test_master_playlist_picks_best_variant_up_to_1080p():
    pl = parse_playlist(MASTER, "https://cam.example/live/master.m3u8")
    assert not pl.segments and len(pl.variants) == 3
    assert pick_variant(pl.variants) == "https://cam.example/live/hd/index.m3u8"


def test_media_playlist_segments_with_real_time():
    pl = parse_playlist(MEDIA, "https://cam.example/live/index.m3u8")
    assert [s.seq for s in pl.segments] == [40, 41, 42]
    assert pl.segments[0].url == "https://cam.example/live/seg40.ts"
    assert pl.segments[1].url == "https://cdn.example/seg41.ts"
    t0 = pl.segments[0].wall
    assert abs(pl.segments[1].wall - t0 - 0.7) < 1e-6 and abs(pl.segments[2].wall - t0 - 1.7) < 1e-6
    assert pl.target == 1.0 and not pl.ended


def test_live_start_leaves_a_few_seconds_before_the_edge():
    segs = [Segment(i, f"s{i}", 1.0, None) for i in range(10, 20)]
    assert live_start(segs, 3.0) == 17
    assert live_start(segs[:2], 3.0) == 10  # короче буфера — с начала
    assert live_start([], 3.0) == 0


def test_source_label_hides_camera_password():
    assert source_label("rtsp://admin:secret@10.0.0.5:554/stream1") == "rtsp://10.0.0.5"
    assert "secret" not in source_label("http://u:secret@cam.example/live.m3u8")
    assert source_label("/data/video/clip.mp4") == "clip.mp4"


def test_mjpeg_part_is_framed():
    part = mjpeg_part(b"\xff\xd8abc\xff\xd9")
    assert part.startswith(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: 7\r\n\r\n\xff\xd8")
    assert part.endswith(b"\xff\xd9\r\n")


ZONES = [
    {"id": "A", "name": "дальний конец", "polygon": [[0.0, 0.0], [1.0, 0.0], [1.0, 0.2], [0.0, 0.2]]},
    {"id": "S", "name": "к камере", "polygon": [[0.0, 0.9], [1.0, 0.9], [1.0, 1.0], [0.0, 1.0]]},
]


def _rec(a, d, h=0.2):
    end = lambda p: {"x": p[0], "y": p[1], "h": h, "at_edge": False}  # noqa: E731
    return {"appear": end(a), "disappear": end(d), "path": [[0.0, a[0], a[1], h], [1.0, d[0], d[1], h]]}


def test_stats_count_people_and_zone_flows():
    s = LiveStats(ZONES)
    s.track(_rec((0.5, 0.1), (0.5, 0.95)))  # из A к камере
    s.track(_rec((0.5, 0.1), (0.5, 0.95)))
    s.track(_rec((0.5, 0.95), (0.5, 0.1)))  # обратно
    s.track(_rec((0.5, 0.5), (0.5, 0.95)))  # появился посреди кадра — обрыв, не поток
    s.track(_rec((0.5, 0.1), (0.5, 0.95), h=0.03))  # мелкий обрывок вдали — не считаем
    snap = s.snapshot()
    assert snap["passed"] == 4 and snap["far_fragments"] == 1 and snap["breaks"] == 1
    assert [(f["from"], f["to"], f["n"]) for f in snap["flows"]] == [("A", "S", 2), ("S", "A", 1)]


def test_stats_fps_and_latency_over_recent_window():
    s = LiveStats(window_s=10.0)
    s.started_mono = 0.0
    for i in range(50):  # 5 кадров в секунду, обработка 0,3 с
        s.frame(published=10.0 + i * 0.2 + 0.3, due=10.0 + i * 0.2, capture_lag=None, in_frame=3, skipped=1)
    snap = s.snapshot(now=20.1)
    assert abs(snap["fps"] - 5.0) < 0.15
    assert abs(snap["latency_s"] - 0.3) < 1e-6 and snap["live_lag_s"] is None
    assert snap["in_frame"] == 3 and snap["frames"] == 50 and snap["skipped"] == 50
    assert s.snapshot(now=60.0)["fps"] == 0.0  # обработка встала — так и показываем


def test_resolve_camera_falls_back_to_preset_by_name(tmp_path, monkeypatch):
    from flow.live import resolve_camera

    monkeypatch.setenv("FLOW_DATA", str(tmp_path / "data"))
    c = resolve_camera(Path("data/cameras/kabukicho2_missing"))
    assert c is None
    c = resolve_camera(tmp_path / "nowhere" / "kabukicho2")
    assert c is not None and (c / "camera.json").exists()


def test_screen_source_spec():
    import pytest

    from flow.sources import is_screen, parse_screen

    assert is_screen("screen") and is_screen("screen:0,100,960,540") and not is_screen("screens.mp4")
    assert parse_screen("screen") == (1, None)
    assert parse_screen("screen:2") == (2, None)
    assert parse_screen("screen:0, 100, 960, 540") == (1, (0, 100, 960, 540))
    with pytest.raises(ValueError):
        parse_screen("screen:1,2,3")
