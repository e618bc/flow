"""Сутки камеры Бухареста — то же, что `scripts/day.py --camera configs/cameras/bucharest_victoriei`.

    uv run python scripts/bucharest_day.py --data C:\\flow_data
"""

from day import main

if __name__ == "__main__":
    main(default_camera="configs/cameras/bucharest_victoriei", default_out="runs/bucharest_day")
