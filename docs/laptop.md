# Ноутбук с видеокартой: посчитать сутки видео

Инструкция для Windows-ноутбука с видеокартой NVIDIA (у нас RTX 5070). Итог — треки людей за сутки 04.12.2026 с камеры Бухареста, по часам. Команды вводятся в **PowerShell** (Пуск → набрать «PowerShell» → открыть).

**Сколько времени** (оценка, на ноутбуке ещё не мерили):
- подготовка — 20–40 минут;
- загрузка видео — 20–60 минут, зависит от интернета;
- счёт — 2–4 часа.

**Место на диске:** около 35 ГБ: видео 27 ГБ, окружение 4 ГБ, результаты до 0,5 ГБ.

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
uv run python scripts/bucharest_day.py --data C:\flow_data --out runs\test --hours 15 --sample-minutes 1
```

Скачает второй файл суток (~13 ГБ, дальше он пригодится) и посчитает минуту 15:00–15:01. Проверить в выводе:
- `Устройство: видеокарта NVIDIA (CUDA)` — если написано «процессор», значит видеокарта не подхватилась (шаг 4);
- `скорость N× реального времени` — ожидаем больше 3.

Первый запуск сам скачает веса нейросети (~20 МБ).

## 7. Сутки целиком

```powershell
uv run python scripts/bucharest_day.py --data C:\flow_data
```

Скачает первый файл и посчитает все 24 часа, по два часа одновременно. По ходу печатает строки вида `[5/24] 07:00: треков 412, скорость 9.5× реального времени, осталось ~95 мин`.

**Если прервалось** (ошибка, перезагрузка, закрыли окно) — запустить ту же команду ещё раз: готовые часы пропускаются, недоделанный час начинается заново, недокачанное видео докачивается.

Если видеокарте не хватает памяти (`CUDA out of memory` в `runs\bucharest_day\hNN\log.txt`) — добавить `--workers 1`.

## 8. Отправить результаты

```powershell
Compress-Archive runs\bucharest_day bucharest_day.zip
```

Архив — до нескольких сотен МБ. Отправить команде (Telegram, Google Диск). Видео пересылать не нужно.

Что внутри: по папке на час (`h00` … `h23`): `tracks.jsonl` — треки, `detections.parquet` — все детекции (по ним можно пересчитать трекинг без видео), `summary.json` — сводка и скорость, `log.txt` — лог. В `day_summary.json` — число треков по часам.

## Если что-то пошло не так

| Что видно | Что делать |
|---|---|
| `uv` не найден | закрыть и заново открыть PowerShell после шага 2 |
| `torch.cuda.is_available()` — `False` | обновить драйвер NVIDIA (шаг 1), перезагрузить |
| yt-dlp: `Sign in to confirm you're not a bot` | подождать 10–15 минут или сменить сеть (например, раздать интернет с телефона), запустить снова |
| yt-dlp: `Requested format is not available` | скачать вручную без `-f 137` (нужен ffmpeg: `winget install --id Gyan.FFmpeg -e`): `uvx --from "yt-dlp[default,deno]" yt-dlp -P C:\flow_data -o "victoriei_2026-12-04_0000.mp4" --merge-output-format mp4 "https://www.youtube.com/watch?v=nfhbXC1XZTY"` (второй файл — `victoriei_2026-12-04_1200.mp4`, запись `5MMJPzDV51I`) |
| час упал с ошибкой | открыть `runs\bucharest_day\hNN\log.txt`, прислать последние строки команде; остальные часы считаются дальше |

Подробнее про видео — [data.md](data.md).
