# Данные

## Сутки уличной камеры: Бухарест, Calea Victoriei, пятница 04.12.2026

Неподвижная камера над улицей: широкий тротуар, вход в кафе, летняя веранда, проезжая часть с велополосой. Экранные часы в углу кадра. Часовой пояс Бухареста зимой — UTC+2, как в Калининграде.

Источник — архив круглосуточной трансляции на YouTube, канал режет её на куски по 12 часов.

| Файл | Запись | Время (UTC+2) |
|---|---|---|
| `victoriei_2026-12-04_0000_nfhbXC1XZTY.mp4` | [nfhbXC1XZTY](https://www.youtube.com/watch?v=nfhbXC1XZTY) | 00:00–11:52 |
| `victoriei_2026-12-04_1200_5MMJPzDV51I.mp4` | [5MMJPzDV51I](https://www.youtube.com/watch?v=5MMJPzDV51I) | 12:00–23:55 |

Между кусками пропуск около 8 минут. Формат: 1920×1080, 30 кадров/с, H.264, без звука, около 12 ГБ на файл.

Локально (у разработчика на Linux) файлы лежат в `/data/datasets/videos/bucharest_2026-12-04/`.

## Как скачать

Качаем программой [yt-dlp](https://github.com/yt-dlp/yt-dlp). Отдельно её ставить не нужно: команда `uvx` из [uv](https://docs.astral.sh/uv/) (он уже стоит, если делали `uv sync` по README) сама скачает yt-dlp вместе с `deno` — без него YouTube не отдаёт видео. Команды одинаковые для Windows (PowerShell) и Linux, меняются только пути.

Видео держим вне папки проекта: в примерах это `C:\flow_data` на Windows (на Linux — `/data/datasets/videos/…`).

### Вариант 1: только 20 минут для проверки (рекомендуется для начала)

Кусок 15:00–15:20, на нём проверяем треки. Около 380 МБ, качается примерно 10–15 минут (оценка: проба на 10 секундах шла в 1,5 раза быстрее реального времени).

Для вырезания куска нужен `ffmpeg`. На Windows один раз:

```powershell
winget install --id Gyan.FFmpeg -e
```

Закрыть и снова открыть PowerShell. Потом:

```powershell
uvx --from "yt-dlp[default,deno]" yt-dlp -f 137 --download-sections "*3:00:00-3:20:00" -P C:\flow_data -o "victoriei_1500_20min.mp4" "https://www.youtube.com/watch?v=5MMJPzDV51I"
```

`*3:00:00-3:20:00` — с какого по какое место записи. Запись начинается в 12:00:27, поэтому кусок начинается в 15:00:27 по часам камеры.

### Вариант 2: целые 12 часов

Около 13 ГБ на файл; ffmpeg не нужен. У нас оба файла скачались примерно за 20 минут (замер, `-N 8` — 8 параллельных загрузок).

```powershell
uvx --from "yt-dlp[default,deno]" yt-dlp -N 8 -f 137 -P C:\flow_data -o "victoriei_2026-12-04_1200.mp4" "https://www.youtube.com/watch?v=5MMJPzDV51I"
uvx --from "yt-dlp[default,deno]" yt-dlp -N 8 -f 137 -P C:\flow_data -o "victoriei_2026-12-04_0000.mp4" "https://www.youtube.com/watch?v=nfhbXC1XZTY"
```

`-f 137` — формат 1920×1080 H.264 без звука. Если YouTube ответит, что формата нет, уберите `-f 137`: yt-dlp выберет лучший сам, но тогда для склейки понадобится ffmpeg.

## Как обработать на Windows

Из папки проекта в PowerShell. 20-минутный кусок:

```powershell
uv run flow run C:\flow_data\victoriei_1500_20min.mp4 --out runs\victoriei_1500 --weights weights\yolo26s.pt --imgsz 736x1280 --start-wall 2026-12-04T15:00:27 --render
uv run python -m flow.validation.review runs\victoriei_1500
```

Тот же кусок из целого 12-часового файла — без вырезания, через `--start` (секунд от начала файла) и `--duration`:

```powershell
uv run flow run C:\flow_data\victoriei_2026-12-04_1200.mp4 --start 10800 --duration 1200 --out runs\victoriei_1500 --weights weights\yolo26s.pt --imgsz 736x1280 --start-wall 2026-12-04T12:00:27 --render
```

Что получится в `runs\victoriei_1500`:
- `overlay.mp4` — видео с рамками, номерами и хвостами треков, зелёные точки — где человек появился, красные — где исчез;
- `review.html` — страница проверки треков (открыть в браузере);
- `tracks.jsonl` — треки, `detections.parquet` — все детекции, `summary.json` — сводка и скорость.

`--start-wall` — реальное время начала **файла** (его нулевой секунды), чтобы статистика шла по часам суток; `--start` от него отсчитывается. Для 20-минутного куска — `2026-12-04T15:00:27`, для целых файлов — `2026-12-04T12:00:27` (файл 1200) и `2026-12-04T00:00:00` (файл 0000).

Веса `weights\yolo26s.pt` скачаются сами при первом запуске. На видеокарте NVIDIA считается через CUDA автоматически.
