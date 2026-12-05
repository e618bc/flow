"""Погода и свет по часам для камеры: температура, осадки, облачность, день или ночь, восход и закат.

Источник — Open-Meteo (бесплатно, без ключа; в запрос уходят только координаты места камеры).
Страница камеры затемняет ночные часы на графике и подписывает температуру и осадки.
"""

from __future__ import annotations

import json
import urllib.request
from datetime import date
from pathlib import Path

API = "https://api.open-meteo.com/v1/forecast"


def fetch(location: dict, days: list[date]) -> dict:
    """location: {"lat", "lon", "tz"}; days — даты записи (не старше 92 дней)."""
    past = (date.today() - min(days)).days + 1
    url = (f"{API}?latitude={location['lat']}&longitude={location['lon']}&timezone={location.get('tz', 'auto')}"
           f"&hourly=temperature_2m,precipitation,cloud_cover,is_day&daily=sunrise,sunset"
           f"&past_days={min(max(past, 1), 92)}&forecast_days=1")
    with urllib.request.urlopen(url, timeout=30) as r:
        raw = json.loads(r.read().decode())
    keep = {d.isoformat() for d in days}
    h, d = raw["hourly"], raw["daily"]
    hourly = [{"time": t, "temp": h["temperature_2m"][i], "precip": h["precipitation"][i],
               "cloud": h["cloud_cover"][i], "is_day": h["is_day"][i]}
              for i, t in enumerate(h["time"]) if t[:10] in keep]
    daily = [{"date": t, "sunrise": d["sunrise"][i], "sunset": d["sunset"][i]} for i, t in enumerate(d["time"]) if t in keep]
    return {"source": "Open-Meteo", "location": location, "hourly": hourly, "daily": daily}


def save(camera_dir: Path, location: dict, days: list[date]) -> Path:
    out = camera_dir / "weather.json"
    out.write_text(json.dumps(fetch(location, days), ensure_ascii=False, indent=1), encoding="utf-8")
    return out
