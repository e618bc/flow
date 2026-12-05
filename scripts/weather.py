"""Погода и свет по часам для камеры: температура, осадки, облачность, день или ночь, восход и закат.

    uv run python scripts/weather.py --camera configs/cameras/kabukicho2

Источник — Open-Meteo (бесплатно, без ключа; в запрос уходят только координаты места камеры).
Даты — по списку видео в camera.json. Результат — weather.json в папке камеры; страница для города
затемняет ночные часы на графике интенсивности и подписывает температуру и осадки.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from datetime import date, datetime, timedelta
from pathlib import Path

API = "https://api.open-meteo.com/v1/forecast"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=Path, required=True)
    args = ap.parse_args()
    cam = json.loads((args.camera / "camera.json").read_text(encoding="utf-8"))
    loc = cam["location"]
    days = sorted({(datetime.fromisoformat(v["start_wall"]) + timedelta(hours=h)).date()
                   for v in cam["videos"] for h in range(v["hours"])})
    past = (date.today() - days[0]).days + 1
    url = (f"{API}?latitude={loc['lat']}&longitude={loc['lon']}&timezone={loc['tz']}"
           f"&hourly=temperature_2m,precipitation,cloud_cover,is_day&daily=sunrise,sunset"
           f"&past_days={min(max(past, 1), 92)}&forecast_days=1")
    with urllib.request.urlopen(url, timeout=30) as r:
        raw = json.loads(r.read().decode())
    keep = {d.isoformat() for d in days}
    h = raw["hourly"]
    hourly = [{"time": t, "temp": h["temperature_2m"][i], "precip": h["precipitation"][i],
               "cloud": h["cloud_cover"][i], "is_day": h["is_day"][i]}
              for i, t in enumerate(h["time"]) if t[:10] in keep]
    d = raw["daily"]
    daily = [{"date": t, "sunrise": d["sunrise"][i], "sunset": d["sunset"][i]} for i, t in enumerate(d["time"]) if t in keep]
    out = {"source": "Open-Meteo", "location": loc, "hourly": hourly, "daily": daily}
    (args.camera / "weather.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    temps = [x["temp"] for x in hourly]
    print(f"{args.camera / 'weather.json'}: {len(hourly)} часов, {min(temps)}…{max(temps)} °C, "
          f"осадков {sum(x['precip'] for x in hourly):.1f} мм; {daily}")


if __name__ == "__main__":
    main()
