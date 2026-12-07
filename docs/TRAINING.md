# Обучение и дообучение

Инструкция для тех, кто хочет собрать свой датасет и переучить модель. Для обычного запуска достаточно README.

## Что нужно

- `uv sync --extra train` — Piper, soxr и tqdm для синтеза данных.
- `ffmpeg` в PATH.
- Свободное место: TTS-датасет и признаки занимают несколько гигабайт.
- Аудио и тексты, на которые у вас есть права.

## Датасет из TTS

Голоса Piper скачиваются скриптом:

```bash
uv run python scripts/download_voices.py
```

Синтез русских и английских фраз:

```bash
uv run python -m letter_aligner synth --lang both --count 3000 --workers 2 --seed 42
```

Скрипт берёт предложения из случайных статей Википедии, фильтрует цифры и сокращения и синтезирует каждую фразу случайным голосом с темпом 0.9–1.1. Результат:

- `data/tts/manifest.jsonl` — id, текст, голос, длительность;
- `data/tts/ru/`, `data/tts/en/` — WAV;
- `data/feats/<id>.npy` — log-mel признаки (считаются при обучении).

## Датасет из песен

Нужна послоговая разметка Spicy Lyrics. Скрипт ищет трек в Spotify по исполнителю и названию, забирает разметку и сохраняет JSON:

```bash
export SPICY_KEY="..."   # ключ API Spicy Lyrics
uv run python scripts/fetch_sp_dataset.py --artist "Artist" --title "Song" --duration 213
```

Готовый JSON лежит в `data/sp_lyrics/<spotify_id>.json`. По нему режутся точные построчные сегменты:

```bash
uv run python scripts/make_sp_segments.py \
  --spicy data/sp_lyrics/<id>.json \
  --audio "C:/music/song.flac" \
  --index 1 --title "Song" --artist "Artist" \
  --manifest data/songs/sp_song_manifest.jsonl
```

Скрипт вырезает каждую lead-строку с отступами 0.2 с и пишет манифест с текстом и путём к WAV. Background-строки в обучение не идут.

Если песен много и для всех уже есть матчинг Spotify → Spicy, нарезать можно одной командой. Она параллелит ffmpeg, пропускает готовые песни по манифесту рядом с WAV и собирает общий манифест:

```bash
uv run python scripts/build_library_segments.py \
  --manifest data/songs/library.jsonl --workers 4
```

`library.jsonl` — по строке на песню: `{"song_audio": "C:/music/song.flac"}`, матчинг берётся из `data/sp_lyrics/index.json`.

Смешать TTS и песни:

```bash
uv run python scripts/build_mix_manifest.py \
  --songs data/songs/sp_*_manifest.jsonl \
  --song-repeat 4 \
  --out data/mix_manifest.jsonl
```

## Дообучение

```bash
uv run python -m letter_aligner train \
  --manifest data/mix_manifest.jsonl \
  --feat-dir data/feats \
  --out-dir checkpoints/my-run \
  --init checkpoints/gpu_base.pt \
  --epochs 6 --lr 1e-4 --warmup 200 \
  --max-frames 12000 --max-batch 32 \
  --threads 6 --workers 2 --device cpu
```

- `--init` — старт из готовой модели; без него обучение с нуля.
- `--epochs`, `--lr` — при дообучении обычно 3–6 эпох и lr 1e-4.
- `--threads` — потоки PyTorch, `--workers` — процессы подготовки признаков.
- `--device cuda` — если установлен CUDA-вариант torch; `auto` выберет GPU сам.
- На CPU 10 тысяч фраз — примерно 6 минут на эпоху на i3-12100F.
- Лучшая модель по validation CER сохраняется в `out-dir/base.pt`, последняя — в `last.pt`.

## Оценка

Построчные тайминги против LRC:

```bash
uv run python -m letter_aligner eval-songs \
  --manifest data/songs/holdout.jsonl \
  --model checkpoints/gpu_base.pt
```

Послоговые тайминги против Spicy Lyrics:

```bash
uv run python scripts/eval_sp_syllables.py --help
```

Замер с построчными окнами — так же, как строки выравнивает сервер и аддон:

```bash
uv run python scripts/eval_library.py \
  --manifest data/songs/holdout.jsonl \
  --model checkpoints/gpu_base.pt --out holdout.txt
```

Скрипт берёт окна строк из Spicy Lyrics и считает ошибку начала слога по каждой песне и суммарно. Отложите 3–5 песен в отдельный манифест и не включайте их в обучение: только так видно, что модель выучила, а не запомнила.

## Практика

- Больше реального пения важнее, чем больше TTS: каждая песня с послоговой разметкой даёт 200–400 точных сегментов.
- Английских песен нужно отдельно: на одном языке модель смещается в сторону этого языка.
- После дообучения проверяйте модель на отложенных песнях, а не только на тех, что были в обучении.
- Если качество на отложенных песнях упало — уменьшите число эпох или `--song-repeat`.
