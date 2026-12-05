"""Эксперимент 006: ручной подсчёт пересечений линии (эксперимент 005) для каждого варианта трекера.

Запуск: uv run python experiments/006_tracker/count_check.py runs/m20 experiments/005_count_check/answers_bucharest_0273.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from flow.replay import load_person_frames, retrack
from flow.tracking import StitchConfig

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "005_count_check"))
from compare import crossings, match  # noqa: E402
from compare_trackers import VARIANTS  # noqa: E402

run_dir, answers = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
frames, (W, H) = load_person_frames(run_dir)
meta = answers["meta"]
t0, t1 = meta["start_s"], meta["start_s"] + meta["duration_s"]
window = [(t, d) for t, d in frames if t0 - 30 <= t <= t1 + 30]  # с запасом: трекеру нужно «разогнаться»
human = sorted((m["t"], m["d"]) for m in answers["marks"])
for name, tcfg in VARIANTS.items():
    tcfg.fps = summary["fps"]
    tracks = [{"path": [[p.t, p.foot[0] / W, p.foot[1] / H, p.h / H] for p in tr.points]}
              for tr in retrack(window, (W, H), tcfg, StitchConfig()) if len(tr.points) >= 3]
    ours = crossings(tracks, tuple(meta["line"]), t0, t1)
    hits = match(human, ours)
    print(f"{name}: человек {len(human)}, наши {len(ours)}, совпало {hits}, "
          f"полнота {hits / len(human):.0%}, точность {hits / max(len(ours), 1):.0%}")
