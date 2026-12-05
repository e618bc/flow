"""Эксперимент 009: точность второго этапа по отметкам человека, по классам и порогам.

    uv run python experiments/009_second_stage/compare.py answers.json

answers.json — скопировано со страницы проверки ({"check": "classify", "answers": {ключ: 1/0}, "conf": {ключ: уверенность}}).
Ключ — «прогон:трек:класс».
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

d = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
answers, conf = d["answers"], d["conf"]
for cls in ("stroller", "wheelchair", "kick scooter"):
    marked = sorted(((conf[k], v) for k, v in answers.items() if k.endswith(":" + cls) and k in conf), reverse=True)
    if not marked:
        continue
    print(cls)
    for thr in (0.05, 0.1, 0.2, 0.3, 0.5):
        sel = [v for c, v in marked if c >= thr]
        if sel:
            print(f"  порог {thr}: срабатываний {len(sel)}, верно {sum(sel)}, точность {sum(sel) / len(sel):.0%}")
