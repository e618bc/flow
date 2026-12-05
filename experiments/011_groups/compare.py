"""Эксперимент 011: точность и полнота правила «вместе» по отметкам человека.

    uv run python experiments/011_groups/compare.py runs/groups_check/pairs.json answers.json

answers.json — то, что скопировано со страницы проверки ({"check": "groups", "answers": {ключ: 1/0/2}}).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

pairs = {p["key"]: p for p in json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))}
answers = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))["answers"]
for cam in sorted({p["cam"] for p in pairs.values()}) + ["все"]:
    sel = [(pairs[k], v) for k, v in answers.items() if k in pairs and v in (0, 1) and (cam == "все" or pairs[k]["cam"] == cam)]
    tp = sum(1 for p, v in sel if p["kind"] == "found" and v == 1)
    fp = sum(1 for p, v in sel if p["kind"] == "found" and v == 0)
    fn = sum(1 for p, v in sel if p["kind"] == "almost" and v == 1)
    tn = sum(1 for p, v in sel if p["kind"] == "almost" and v == 0)
    unclear = sum(1 for k, v in answers.items() if k in pairs and v == 2 and (cam == "все" or pairs[k]["cam"] == cam))
    print(f"{cam}: найдено правилом — вместе {tp}, не вместе {fp} (точность {tp / max(tp + fp, 1):.0%}); "
          f"«почти» — вместе {fn}, не вместе {tn} (пропущено правилом {fn} из {tp + fn}); непонятно {unclear}")
