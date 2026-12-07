"""Build a TTS training corpus with local Piper voices.

Piper runs offline on CPU (~20x realtime per core), so thousands of
utterances are realistic. Sentences come from random Wikipedia intros.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import urllib.parse
import urllib.request
import wave
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
from piper_tts import PiperVoice, SynthesisConfig

VOICES = {
    "ru": ["ru_RU-dmitri-medium", "ru_RU-irina-medium", "ru_RU-ruslan-medium"],
    "en": ["en_US-lessac-medium", "en_US-amy-medium", "en_GB-alan-medium"],
}
LENGTH_SCALES = [0.9, 0.95, 1.0, 1.05, 1.1]
SAMPLE_RATE = 16000
USER_AGENT = "letter-aligner/0.1 (training data generation)"

_VOICE_CACHE: dict[str, PiperVoice] = {}


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text)
    return [s.strip() for s in re.split(r"(?<=[.!?…])\s+", text) if s.strip()]


def fetch_wiki_sentences(lang: str, target: int, out_path: Path) -> list[str]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    existing: list[str] = []
    if out_path.exists():
        with open(out_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    existing.append(json.loads(line)["text"])
    seen = set(existing)
    sentences = list(existing)
    if len(sentences) >= target:
        return sentences[:target]

    api = f"https://{lang}.wikipedia.org/w/api.php"
    requests = 0
    empty_rounds = 0
    while len(sentences) < target and requests < 400 and empty_rounds < 30:
        requests += 1
        params = {
            "action": "query",
            "format": "json",
            "generator": "random",
            "grnnamespace": "0",
            "grnlimit": "20",
            "prop": "extracts",
            "explaintext": "1",
            "exintro": "1",
            "exchars": "1500",
        }
        url = api + "?" + urllib.parse.urlencode(params)
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.load(resp)
        except Exception as exc:
            print(f"wiki error: {exc}", file=sys.stderr)
            empty_rounds += 1
            continue
        pages = (data.get("query") or {}).get("pages") or {}
        added = 0
        for page in pages.values():
            for sent in split_sentences(page.get("extract") or ""):
                cleaned = clean_corpus_sentence(sent, lang)
                if not cleaned or cleaned in seen:
                    continue
                seen.add(cleaned)
                sentences.append(cleaned)
                added += 1
                if len(sentences) >= target:
                    break
            if len(sentences) >= target:
                break
        if added == 0:
            empty_rounds += 1
        else:
            empty_rounds = 0
        if requests % 10 == 0:
            print(f"corpus {lang}: {len(sentences)}/{target} sentences", flush=True)

    with open(out_path, "w", encoding="utf-8") as f:
        for sent in sentences:
            f.write(json.dumps({"text": sent}, ensure_ascii=False) + "\n")
    print(f"corpus {lang}: saved {len(sentences)} sentences -> {out_path}")
    return sentences[:target]


def clean_corpus_sentence(text: str, lang: str) -> str | None:
    """Accept only speech-friendly sentences for TTS training data.

    Rejects digits, foreign letters, unusual symbols and abbreviation dots:
    TTS would otherwise say words that are missing from the normalized target.
    """
    text = " ".join(text.split())
    if not (40 <= len(text) <= 220):
        return None
    allowed = set(" .,!?;:—–-'\"«»…()")
    for ch in text:
        if ch.isalpha():
            if lang == "ru" and not ("а" <= ch.lower() <= "я" or ch.lower() == "ё"):
                return None
            if lang == "en" and not ("a" <= ch.lower() <= "z"):
                return None
            continue
        if ch in allowed:
            continue
        return None
    if "." in text.rstrip("."):
        return None  # abbreviations / initials
    letters = sum(ch.isalpha() for ch in text)
    if letters < 20:
        return None
    return text


def load_corpus(path: Path) -> list[str]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line)["text"] for line in f if line.strip()]


def existing_count(manifest: Path, lang: str) -> int:
    if not manifest.exists():
        return 0
    n = 0
    with open(manifest, encoding="utf-8") as f:
        for line in f:
            if line.strip() and json.loads(line).get("lang") == lang:
                n += 1
    return n


def synth_task(task: tuple) -> dict | None:
    item_id, text, voice_name, length_scale, voice_dir, wav_path, tmp_dir, lang = task
    try:
        voice = _VOICE_CACHE.get(voice_name)
        if voice is None:
            voice = PiperVoice.load(Path(voice_dir) / f"{voice_name}.onnx")
            _VOICE_CACHE[voice_name] = voice
        tmp_path = Path(tmp_dir) / f"{item_id}.wav"
        config = SynthesisConfig(length_scale=length_scale)
        with wave.open(str(tmp_path), "wb") as wav_file:
            voice.synthesize_wav(text, wav_file, config)
        wav, sr = sf.read(str(tmp_path), dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != SAMPLE_RATE:
            wav = soxr.resample(wav, sr, SAMPLE_RATE)
        sf.write(str(wav_path), wav.astype(np.float32), SAMPLE_RATE, subtype="PCM_16")
        tmp_path.unlink(missing_ok=True)
        return {
            "id": item_id,
            "lang": lang,
            "voice": voice_name,
            "length_scale": length_scale,
            "text": text,
            "wav": str(wav_path),
            "dur": round(len(wav) / SAMPLE_RATE, 3),
            "words": [],
        }
    except Exception as exc:  # noqa: BLE001 - skip bad utterances
        print(f"synth failed {item_id}: {type(exc).__name__} {exc}", file=sys.stderr)
        return None


def synth_lang(
    lang: str,
    count: int,
    corpus_path: Path,
    manifest: Path,
    tts_dir: Path,
    voice_dir: Path,
    tmp_dir: Path,
    workers: int,
    seed: int,
) -> None:
    sentences = load_corpus(corpus_path)
    if not sentences:
        raise SystemExit(f"empty corpus: {corpus_path}")
    already = existing_count(manifest, lang)
    if already >= count:
        print(f"{lang}: already {already} utterances, nothing to do")
        return
    wav_dir = tts_dir / lang
    wav_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    tasks = []
    for i in range(already, count):
        text = sentences[i % len(sentences)]
        voice = rng.choice(VOICES[lang])
        length_scale = rng.choice(LENGTH_SCALES)
        tasks.append(
            (
                f"{lang}_{i:06d}",
                text,
                voice,
                length_scale,
                str(voice_dir),
                str(wav_dir / f"{lang}_{i:06d}.wav"),
                str(tmp_dir),
                lang,
            )
        )

    done = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(synth_task, task) for task in tasks]
        for future in as_completed(futures):
            row = future.result()
            if row is None:
                continue
            with open(manifest, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            done += 1
            if done % 50 == 0:
                print(f"{lang}: {done}/{len(tasks)} generated", flush=True)
    print(f"{lang}: generated {done}/{len(tasks)}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Generate TTS training data with Piper")
    parser.add_argument("--lang", choices=["ru", "en", "both"], default="both")
    parser.add_argument("--count", type=int, default=3000, help="utterances per language")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--voice-dir", default="data/voices")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    data_dir = Path(args.data_dir)
    corpus_dir = data_dir / "corpus"
    tts_dir = data_dir / "tts"
    manifest = tts_dir / "manifest.jsonl"
    tmp_dir = data_dir / "tmp"
    voice_dir = Path(args.voice_dir)
    manifest.parent.mkdir(parents=True, exist_ok=True)

    langs = ["ru", "en"] if args.lang == "both" else [args.lang]
    for lang in langs:
        corpus_path = corpus_dir / f"{lang}.jsonl"
        fetch_wiki_sentences(lang, max(args.count, 1500), corpus_path)
        synth_lang(
            lang,
            args.count,
            corpus_path,
            manifest,
            tts_dir,
            voice_dir,
            tmp_dir,
            args.workers,
            args.seed,
        )


if __name__ == "__main__":
    main()
