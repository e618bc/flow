"""Сквозной прогон конвейера на крошечном искусственном видео: проверяет, что всё запускается
(декодирование, детектор, трекер, запись результатов) — в том числе на Windows в CI."""

import json

import av
import numpy as np

from flow.pipeline import RunConfig, run


def make_video(path, seconds=3, fps=10, w=640, h=360):
    with av.open(str(path), mode="w") as out:
        stream = out.add_stream("mpeg4", rate=fps)
        stream.width, stream.height, stream.pix_fmt = w, h, "yuv420p"
        for i in range(seconds * fps):
            img = np.full((h, w, 3), 90, np.uint8)
            x = 50 + i * 15
            img[150:300, x : x + 50] = (40, 40, 200)
            for packet in stream.encode(av.VideoFrame.from_ndarray(img, format="bgr24")):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)


def test_pipeline_runs_end_to_end(tmp_path):
    video = tmp_path / "synthetic.mp4"
    make_video(video)
    summary = run(RunConfig(uri=str(video), out_dir=tmp_path / "run", fps=5, weights="weights/yolo11n.pt", render=True))
    assert summary["frames"] >= 14
    for name in ("tracks.jsonl", "detections.parquet", "summary.json", "overlay.mp4"):
        assert (tmp_path / "run" / name).exists()
    assert json.loads((tmp_path / "run" / "summary.json").read_text(encoding="utf-8"))["frames"] == summary["frames"]
