# Ноутбук с видеокартой: посчитать сутки видео

Инструкция для Windows-ноутбука с видеокартой NVIDIA (у нас RTX 5070). Итог — треки людей за сутки по часам и страница для города. Две камеры, обе — записи 4 декабря 2026:

1. **Токио, Кабукитё** (`configs/cameras/kabukicho2`) — главная для показа: пешеходная улица без деревьев. Считаем первой.
2. **Бухарест, Calea Victoriei** (`configs/cameras/bucharest_victoriei`) — улица с деревьями, сложный случай.

Команды вводятся в **PowerShell** (Пуск → набрать «PowerShell» → открыть).

**Сколько времени на одну камеру** (оценка, на ноутбуке ещё не мерили): загрузка видео — 20–60 минут (зависит от интернета), счёт — 2–4 часа. Подготовка (шаги 1–5) — один раз, 20–40 минут.

**Место на диске:** около 70 ГБ на обе камеры (видео ~32 ГБ на камеру, окружение 4 ГБ, результаты до 1 ГБ).

## 1. Драйвер видеокарты

```powershell
nvidia-smi
```

В верхней строке — `Driver Version`. Для RTX 50-й серии нужна **570 или новее**. Если старее или команда не найдена — обновить драйвер через NVIDIA App или с [nvidia.com/drivers](https://www.nvidia.com/drivers), перезагрузить ноутбук.

## 2. uv — ставит Python и всё остальное

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**Закрыть PowerShell и открыть заново.** Проверка: `uv --version` печатает версию.

## 3. Проект

Репозиторий закрытый: нужен аккаунт GitHub, приглашённый в `e618bc/flow` (приглашение приходит на почту, его надо принять).

**Через git (лучше — потом можно обновляться одной командой `git pull`):**

```powershell
winget install --id Git.Git -e
```

Закрыть и открыть PowerShell, затем:

```powershell
git clone https://github.com/e618bc/flow C:\flow
cd C:\flow
```

При первом обращении откроется окно входа в GitHub — войти тем аккаунтом, который приглашён.

**Без git:** на [github.com/e618bc/flow](https://github.com/e618bc/flow), войдя в аккаунт, нажать **Code → Download ZIP**, распаковать в `C:\flow` (чтобы внутри `C:\flow` сразу лежали `README.md`, `src`, `scripts`), затем `cd C:\flow`.

## 4. Окружение

```powershell
uv sync
```

В первый раз скачивает около 3–4 ГБ (PyTorch с CUDA), 5–15 минут.

Проверить, что видна видеокарта:

```powershell
uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Должно быть `True NVIDIA GeForce RTX 5070 …`. Если `False` — драйвер (шаг 1).

## 5. Чтобы ноутбук не уснул

Подключить зарядку и **не закрывать крышку**. Отключить сон от сети:

```powershell
powercfg /change standby-timeout-ac 0
powercfg /change hibernate-timeout-ac 0
```

Вернуть потом: те же команды с числом минут вместо `0`, например `30`.

## 6. Проба на одной минуте

```powershell
uv run python scripts/day.py --camera configs/cameras/kabukicho2 --data C:\flow_data --out runs\test --hours 12 --sample-minutes 1
```

Скачает дневной файл Кабукитё (~16 ГБ, дальше он пригодится) и посчитает минуту 12:00–12:01. Проверить в выводе:
- `Устройство: видеокарта NVIDIA (CUDA)` — если написано «процессор», значит видеокарта не подхватилась (шаг 4);
- `скорость N× реального времени` — ожидаем больше 3.

Первый запуск сам скачает веса нейросети (~20 МБ).

## 7. Сутки Кабукитё, потом Бухарест

```powershell
uv run python scripts/day.py --camera configs/cameras/kabukicho2 --data C:\flow_data
```

Скачает второй файл и посчитает все 24 часа, по два часа одновременно. По ходу печатает строки вида `[5/24] 04.12 10:00: треков 812, скорость 9.5× реального времени, осталось ~95 мин`. В конце соберёт страницу `runs\kabukicho2\report.html` — открыть в браузере.

Когда закончится — то же для Бухареста:

```powershell
uv run python scripts/day.py --camera configs/cameras/bucharest_victoriei --data C:\flow_data
```

**Если прервалось** (ошибка, перезагрузка, закрыли окно) — запустить ту же команду ещё раз: готовые часы пропускаются, недоделанный час начинается заново, недокачанное видео докачивается.

Если видеокарте не хватает памяти (`CUDA out of memory` в `log.txt` часа) — добавить `--workers 1`.

**Если код обновился** (команда написала в чат): `git pull`, затем та же команда. Готовые часы пересчитывать не нужно — треки пересчитываются из сохранённых детекций командой `uv run flow retrack runs\kabukicho2` за минуты, страница — `uv run flow report runs\kabukicho2 --camera configs\cameras\kabukicho2 --out runs\kabukicho2\report.html`.

### 7а. После суток — по желанию, если есть время (на видеокарте — минуты)

Сначала `git pull` (новые команды появились ночью 05.12). Для каждой камеры, пример — Кабукитё:

```powershell
uv run flow retrack runs\kabukicho2
uv run flow calibrate runs\kabukicho2 --camera configs\cameras\kabukicho2
uv run flow classify runs\kabukicho2
uv run flow report runs\kabukicho2 --camera configs\cameras\kabukicho2 --out runs\kabukicho2\report.html
```

- `retrack` — пересчитать треки текущими настройками по сохранённым детекциям (без видео);
- `calibrate` — метры и скорость ходьбы по самим пешеходам, пишет `configs\cameras\kabukicho2\calibration.json` (`day.py` после `git pull` делает это сам в конце, если файла нет; погоду — тоже);
- `classify` — детские коляски, кресла-коляски, самокаты на вырезках треков (нужно видео в `C:\flow_data`; веса YOLOE скачаются сами). Можно пропустить;
- `report` — страница для города со скоростью, группами, входами в здания и погодой.

Если какая-то команда упала — не страшно: прислать `runs\…` как в шаге 8, досчитаем у себя.

## 8. Отправить результаты

```powershell
Compress-Archive runs\kabukicho2 kabukicho2.zip
Compress-Archive runs\bucharest_victoriei bucharest.zip
```

Архив — до нескольких сотен МБ на камеру. Отправить команде (Telegram, Google Диск). Видео пересылать не нужно.

Что внутри: по папке на час (`20261204_0600` …): `tracks.jsonl` — треки, `detections.parquet` — все детекции (по ним можно пересчитать трекинг без видео), `summary.json` — сводка и скорость, `log.txt` — лог; `report.html` — страница для города.

## Если что-то пошло не так

| Что видно | Что делать |
|---|---|
| `uv` не найден | закрыть и заново открыть PowerShell после шага 2 |
| `torch.cuda.is_available()` — `False` | обновить драйвер NVIDIA (шаг 1), перезагрузить |
| yt-dlp: `Sign in to confirm you're not a bot` | подождать 10–15 минут или сменить сеть (например, раздать интернет с телефона), запустить снова |
| yt-dlp: `Requested format is not available` | скачать вручную без `-f 137` (нужен ffmpeg: `winget install --id Gyan.FFmpeg -e`): `uvx --from "yt-dlp[default,deno]" yt-dlp -P C:\flow_data -o "<имя файла>" --merge-output-format mp4 "https://www.youtube.com/watch?v=<запись>"` — имена файлов и записи есть в `camera.json` камеры |
| час упал с ошибкой | открыть `log.txt` в папке этого часа, прислать последние строки команде; остальные часы считаются дальше |

Подробнее про видео — [data.md](data.md).
