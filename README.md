<div align="center">

<h1>Буква в букву</h1>

<p><b>Побуквенные тайминги для текста песни — локально, на CPU</b></p>

<p>
  <a href="https://github.com/Ap4kG/letter-aligner/releases/latest"><img alt="Release" src="https://img.shields.io/github/v/release/Ap4kG/letter-aligner?color=2c2b28&label=release&style=flat-square"></a>
  <img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-2c2b28?style=flat-square&logo=python&logoColor=c9a15f">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.x-2c2b28?style=flat-square&logo=pytorch&logoColor=c9a15f">
  <img alt="Windows, Linux, macOS" src="https://img.shields.io/badge/Windows%20%7C%20Linux%20%7C%20macOS-2c2b28?style=flat-square">
</p>

</div>

Нейросеть получает аудио и текст песни и возвращает время каждой буквы. Пригодится, чтобы сделать побуквенную подсветку в Spicy Lyrics, проверить синхронизацию или просто посмотреть, где в записи звучит конкретное слово.

Аудио никуда не отправляется: сервер работает на `127.0.0.1`, модель крутится на вашем компьютере.

<img src="docs/screenshot.png" alt="Веб-интерфейс: аудио загружено, текст выровнен, первая строка подсвечивается по буквам" width="100%">

## Возможности

- Побуквенное выравнивание русского и английского текста.
- Построчное выравнивание в отдельных окнах: ошибка не накапливается на длинной песне.
- Веб-интерфейс с плеером и проверкой результата.
- HTTP API для аддонов и скриптов.
- Готовые установщики для Windows и Linux: модель, ffmpeg и аддон «Свои тексты» уже внутри.
- CPU достаточно. CUDA подхватится сама, если она есть.

## Скачать и установить

Готовые сборки лежат в [**Releases**](https://github.com/Ap4kG/letter-aligner/releases/latest). Внутри установщика уже есть сервер, веб-интерфейс, модель, ffmpeg и аддон «Свои тексты» для PulseSync — при первом запуске ничего скачивать не нужно.

### Windows — 4 клика

1. Скачайте `LetterAligner-Setup-…-win64.exe` со страницы релизов.
2. Запустите файл. Если SmartScreen покажет предупреждение — **«Подробнее» → «Выполнить в любом случае»** (сборка без платной подписи кода).
3. Нажмите **«Установить»**, затем **«Готово»** — галочка «Запустить Letter Aligner» уже стоит.
4. Откроется браузер с <http://127.0.0.1:8765>. Окно сервера можно свернуть, но не закрывать: пока оно открыто, работает нейро-SL.

Ярлык появится в меню «Пуск» и на рабочем столе. Установка идёт в `%LOCALAPPDATA%\Programs\LetterAligner` и не требует прав администратора. Аддон «Свои тексты» установится и включится в PulseSync автоматически; если PulseSync был открыт во время установки — закройте его и запустите Letter Aligner ещё раз.

### Linux (x86_64)

Скачайте `LetterAligner-Setup-…-linux-x86_64.run` и выполните:

```bash
chmod +x LetterAligner-Setup-*-linux-x86_64.run
./LetterAligner-Setup-*-linux-x86_64.run
```

Установщик кладёт приложение в `~/.local/opt/letter-aligner`, добавляет пункт меню и команду `letter-aligner` в `~/.local/bin`, а также ставит аддон в PulseSync, если он найден. После установки запускайте **Letter Aligner** из меню приложений или командой `letter-aligner`.

Можно и без установщика: скачайте `LetterAligner-…-linux-x86_64.tar.gz`, распакуйте и запустите `./letter-aligner/letter-aligner`. Удаление после `.run`: `~/.local/opt/letter-aligner/uninstall.sh`.

### Запуск из исходников

Linux / macOS — всё одной командой (окружение, аддон, сервер, PulseSync и Яндекс Музыка):

```bash
git clone https://github.com/Ap4kG/letter-aligner.git
cd letter-aligner
./start-all.sh
```

Скрипт идемпотентный: проверяет `.venv` (при необходимости запускает `setup-linux.sh`), копирует и включает аддон «Свои тексты» в PulseSync, поднимает сервер на `http://127.0.0.1:8765` и запускает PulseSync с Яндекс Музыкой. Опции: `--no-pulse`, `--no-music`, `--no-server`, `--no-addon`, `--port N`, `--restart-pulse`. Если PulseSync уже открыт, скрипт обновит файлы аддона на лету, а для включения в настройках закройте его и запустите `./start-all.sh` ещё раз (или с `--restart-pulse`). Остановить сервер: `fuser -k 8765/tcp`.

Windows из исходников: скачайте репозиторий (**Code → Download ZIP** или `git clone`), запустите `install.cmd` (поставит `uv`, Python 3.12, PyTorch и ffmpeg через winget), затем `start-server.cmd`. Нужны `ffmpeg` и [uv](https://docs.astral.sh/uv/); если `winget` не сработал: `winget install --id Gyan.FFmpeg -e`.

Или вручную на любой ОС:

```bash
uv sync
uv run python -m letter_aligner serve --port 8765
```

`uv sync --extra train` дополнительно ставит зависимости для обучения. Для GPU-сборки PyTorch используйте обычный `pip install torch` с CUDA-индексом вместо CPU-колёс из `setup-linux.sh --cuda` / `uv sync`.

## Как пользоваться

1. Откройте <http://127.0.0.1:8765> (при запуске из установщика браузер откроется сам).
2. Перетащите аудиофайл и вставьте текст песни.
3. Нажмите «Выровнять».
4. В плеере пойдёт подсветка по буквам. Ответ API содержит тайминги каждой буквы.

В начале строк можно ставить теги:

| Тег | Значение |
|---|---|
| `[L]`, `[1]` | строка первого исполнителя, слева |
| `[R]`, `[2]` | второй исполнитель, справа |
| `[C]` | по центру (по умолчанию) |
| `[BG]` | бэк-вокал, выравнивается отдельно |

Остальные теги, например `[Припев]`, игнорируются.

## API

`POST /api/align`, `multipart/form-data`:

| Поле | Обязательно | Что это |
|---|---|---|
| `audio` | да | аудиофайл (до 150 МБ) |
| `text` | да | текст песни, строки через `\n` |
| `windows` | нет | JSON-массив `{"start": 12.0, "end": 16.5}` — тайминги строк |

```bash
curl -X POST http://127.0.0.1:8765/api/align \
  -F "audio=@song.mp3" \
  -F "text=<lyrics.txt" \
  -F 'windows=[{"start":12.0,"end":16.5},{"start":17.0,"end":21.2}]'
```

В ответе: `duration`, `confidence`, `anchored`, `audio_url`, `lines`. У каждой строки — `t0`, `t1` и `times` со временем каждой буквы.

`GET /api/status` показывает модель, кэш, настройки автоочистки и текущие параметры выравнивания (`alignment`).

## Как это работает

```mermaid
flowchart LR
    A[Аудио] --> B[ffmpeg<br/>16 кГц mono]
    B --> C[log-mel<br/>80 × T]
    C --> D[CharCTC<br/>Conv1d ×2 + BiGRU ×2]
    D --> E[CTC Viterbi<br/>чанки 12 с + якоря строк]
    T[Текст песни] --> E
    W[Тайминги строк<br/>LRC / SP Line] --> E
    E --> R[Время каждой буквы]
```

1. Аудио декодируется в 16 кГц mono, считается log-mel: 80 бинов, окно 25 мс, шаг 10 мс.
2. Модель `CharCTC`: две свёртки, два двунаправленных GRU, CTC-выход по буквам. Около 1.4 млн параметров, выходной шаг 40 мс.
3. Известный текст выравнивается по вероятностям модели через CTC Viterbi — так получается время каждой буквы.
4. Если есть тайминги строк, каждая строка выравнивается в своём окне `[начало − 0.5 с, конец + 0.5 с]`, а первая буква подтягивается к якорю начала строки. Без таймингов строк работает общее выравнивание по всей песне.
5. Выходы модели считаются по перекрывающимся 12-секундным чанкам с локальной CMVN и усредняются в перекрытиях, поэтому точность не дрейфует на длинных треках. Повторные запросы по тому же аудио берутся из LRU-кэша.

### Улучшения точности и плавности (без дообучения)

Включены по умолчанию, выключаются переменными окружения:

- `LETTER_CHUNK_SEC=12` и `LETTER_CHUNK_OVERLAP_SEC=2` — чанковый проход по 12-секундным фрагментам с перекрытием 2 с и локальной CMVN (`0` — выключить чанки). Это ближе к длине фраз, на которых модель обучалась, и убирает дрейф на длинных треках.
- `LETTER_MIN_CHAR_FRAMES=2` — полумарковский Viterbi: каждая буква звучит минимум 2 кадра (40 мс), без спайков в один кадр.
- `LETTER_SMOOTH_FRAMES=3` — лёгкое треугольное сглаживание эмиссий по времени (3 кадра), границы букв перестают дрожать.
- `LETTER_GAP_FILL_SEC=0.08` — микропаузы до 80 мс между соседними буквами внутри строки закрываются продлением предыдущей буквы (старты не меняются), подсветка идёт без «залипаний».
- Якорь начала строки: если модель начала первую букву раньше или позже `start` окна не более чем на 0.4 с, вся строка сдвигается точно к якорю.

Дополнительные экспериментальные ручки (по умолчанию выключены):

- `LETTER_BLANK_BIAS` — сдвиг log-prob пустого символа CTC (например, `-1` или `1`);
- `LETTER_MODELS=checkpoints/a.pt,checkpoints/b.pt` и `LETTER_ENSEMBLE_MODE=logp|prob` — ансамбль чекпоинтов. На тесте прироста не дал, время ×1.5;
- `LETTER_TTA_PITCH=-1,1` и `LETTER_TTA_MODE=logp|prob` — усреднение по сдвигам высоты тона через `rubberband`. На тесте прирост ~0.003 с при 5-кратном времени.

Другие настройки сервера:

- `LETTER_MODEL` — путь к чекпоинту (по умолчанию `checkpoints/gpu_base.pt`).
- `LETTER_UPLOAD_TTL_HOURS` — сколько часов хранить загрузки (по умолчанию `24`; `0` — не удалять). Старые загрузки чистятся при старте сервера и раз в час.
- `LETTER_CACHE_SIZE` и `LETTER_CACHE_MAX_MB` — LRU-кэш выходов модели `log_probs` по SHA-256 аудио (по умолчанию 8 треков / 256 МБ; `0` — выключить). На 4-минутном треке повторный запрос занимает ~0.3–0.4 с вместо ~2.3 с.
- `LETTER_CLEANUP_INTERVAL_MIN` — интервал периодической очистки в минутах (по умолчанию 60, минимум 60).
- `LETTER_DATA_DIR` — куда складывать загрузки (в установленной версии по умолчанию `%LOCALAPPDATA%\letter-aligner` на Windows и `~/.local/share/letter-aligner` на Linux).
- `LETTER_FFMPEG` — путь к ffmpeg, если нужно использовать свой вместо встроенного.

## Качество

Замер на 24 отложенных песнях (6318 слогов, разметка Spicy Lyrics):

| Метрика | Было | Стало |
|---|---|---|
| Медиана ошибки старта слога | 0.185 с | **0.143 с** |
| p90 ошибки | 0.858 с | **0.770 с** |
| Доля ошибок ≤ 200 мс | 51.9% | **59.1%** |
| Ошибка старта первой буквы строки | 53 мс | **0 мс** |

На 48 песнях медиана — **0.120 с**, p90 — **0.696 с**, доля ≤ 200 мс — **64.1%**. Основной прирост дали чанки и якоря строк; минимальная длительность букв, сглаживание и заполнение микропауз добавляют плавности почти без потери точности. Модель менять не нужно.

Лучше всего работают строки с якорями: LRC с временами или построчный текст Spicy Lyrics. Сложные случаи — очень плотный речитатив, сильный автотюн, перекрывающиеся голоса, громкий инструментал.

## PulseSync

Аддон [«Свои тексты»](https://github.com/Ap4kG/pulsesync-custom-lyrics) для PulseSync идёт в комплекте (`pulse-addon/`) и ставится установщиком автоматически. Он добавляет кнопки «SL по аудио (нейро)», авто-SL для новых треков и подсветку по буквам в Spicy Lyrics. Сервер по умолчанию слушает `http://127.0.0.1:8765`; адрес меняется в настройках аддона, раздел «Нейро-SL».

Если PulseSync уже был запущен во время установки, файлы аддона обновятся, но включить его в настройках нельзя, пока PulseSync открыт (он перезаписывает настройки при выходе). Закройте PulseSync и запустите Letter Aligner ещё раз. На Linux при запуске из исходников всё это делает `./start-all.sh`.

## Обучение

Модель можно дообучить на своих песнях. Подробности — в [docs/TRAINING.md](docs/TRAINING.md).

```bash
uv sync --extra train
uv run python -m letter_aligner train \
  --manifest data/mix_manifest.jsonl \
  --init checkpoints/gpu_base.pt \
  --out-dir checkpoints/my-run \
  --epochs 6 --device cpu
```

## Структура

```
src/letter_aligner/   модель, выравнивание, обучение, launcher
server.py             FastAPI-сервер
web/                  веб-интерфейс
pulse-addon/          аддон «Свои тексты» для PulseSync
scripts/              подготовка данных, установка аддона, обучение
checkpoints/          веса модели
packaging/            PyInstaller, Inno Setup, Linux .run, заметки к релизу
.github/workflows/    сборка установщиков и GitHub Release
docs/                 обучение и скриншот
```

## Разработка и тесты

```bash
.venv/bin/python -m unittest discover -s tests -v   # 22 теста
cd pulse-addon && node test-addon.js                # тесты аддона
.venv/bin/python scripts/install_pulse_addon.py --check
```

Проверить сборку установщика локально (Linux):

```bash
pip install -e ".[build]"
pyinstaller --noconfirm --clean packaging/letter-aligner.spec
./dist/letter-aligner/letter-aligner --no-browser --no-addon
```

Установщики для Windows и Linux собираются в GitHub Actions: **Actions → Build installers → Run workflow**, нужно указать версию без `v` (например `1.2.0`) и оставить включённым «Создать GitHub Release». Workflow `.github/workflows/release.yml` прогоняет тесты, собирает PyInstaller-бандлы, кладёт внутрь ffmpeg, делает `LetterAligner-Setup-…-win64.exe` через Inno Setup и `LetterAligner-Setup-…-linux-x86_64.run`, после чего публикует релиз с `SHA256SUMS.txt`.

## Частые проблемы

<details>
<summary><b>Windows: SmartScreen не даёт запустить установщик</b></summary>

Нажмите **«Подробнее» → «Выполнить в любом случае»**. Установщик не подписан платным сертификатом; исходники и скрипт сборки открыты в репозитории.
</details>

<details>
<summary><b>Порт 8765 занят</b></summary>

Закройте старый экземпляр Letter Aligner или запустите с другим портом: `letter-aligner --port 8766` (на Windows — `letter-aligner.exe --port 8766`). Адрес сервера в настройках аддона тоже нужно поменять.
</details>

<details>
<summary><b>Аддон не появился в PulseSync</b></summary>

Убедитесь, что PulseSync хотя бы раз запускался (существует `%APPDATA%\PulseSync` на Windows или `~/.config/PulseSync` на Linux). Закройте PulseSync и запустите Letter Aligner ещё раз. Проверка на Linux: `.venv/bin/python scripts/install_pulse_addon.py --check`.
</details>

<details>
<summary><b>«Не удалось связаться с нейро-сервером»</b></summary>

Окно Letter Aligner закрыто или сервер слушает другой порт. Запустите приложение и дождитесь строки `Uvicorn running on http://127.0.0.1:8765`. Проверка: `curl http://127.0.0.1:8765/api/status` должен вернуть JSON с `"model_exists": true`.
</details>

<details>
<summary><b>Первый запрос долгий</b></summary>

Модель загружается при первом выравнивании (обычно 2–5 секунд на CPU), дальше работает быстро. Повторное выравнивание того же трека берётся из кэша.
</details>

<details>
<summary><b>Linux: установщик не запускается двойным кликом</b></summary>

Выполните `chmod +x LetterAligner-Setup-*-linux-x86_64.run` и запустите `./LetterAligner-Setup-*-linux-x86_64.run` в терминале. Либо в файловом менеджере откройте свойства файла и включите «Исполняемый».
</details>

## Благодарности

- [PyTorch](https://pytorch.org/), [FastAPI](https://fastapi.tiangolo.com/), [uv](https://docs.astral.sh/uv/), [PyInstaller](https://pyinstaller.org/), [Inno Setup](https://jrsoftware.org/isinfo.php).
- [FFmpeg](https://ffmpeg.org/) — декодирование аудио (в сборках используется GPL-сборка BtbN).
- Голоса [Piper](https://github.com/rhasspy/piper) для синтеза обучающих данных.
- Сообществу Spicy Lyrics за послоговую разметку, на которой дообучалась модель.

В репозитории нет аудио и текстов песен — только код, веса модели и аддон.
