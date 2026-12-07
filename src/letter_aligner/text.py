"""Text normalization and character vocabulary.

The model works on lowercase letters and spaces only. Punctuation is
collapsed into spaces for training; for user text it is dropped from the
acoustic target but mapped back so the UI can still display the original.
"""

from __future__ import annotations

RU_LETTERS = "абвгдежзийклмнопрстуфхцчшщъыьэюя"
EN_LETTERS = "abcdefghijklmnopqrstuvwxyz"

# index 0 must stay the CTC blank
VOCAB: list[str] = ["<blank>", " "] + list(RU_LETTERS) + list(EN_LETTERS)
CHAR_TO_IDX: dict[str, int] = {c: i for i, c in enumerate(VOCAB)}
BLANK = 0


def normalize(text: str) -> tuple[str, list[int]]:
    """Lowercase, map ё->е, keep letters/spaces, collapse everything else.

    Returns (normalized_text, src_idx) where src_idx[i] is the index in the
    original string of the character that produced normalized char i.
    """
    out: list[str] = []
    src: list[int] = []
    for i, ch in enumerate(text):
        c = ch.lower()
        if c == "ё":
            c = "е"
        if c in CHAR_TO_IDX and c != " ":
            out.append(c)
            src.append(i)
        else:
            # whitespace, punctuation, digits -> a single space
            if out and out[-1] != " ":
                out.append(" ")
                src.append(i)
    while out and out[-1] == " ":
        out.pop()
        src.pop()
    return "".join(out), src


def encode(normalized: str) -> list[int]:
    """Encode already-normalized text into ids."""
    return [CHAR_TO_IDX[c] for c in normalized if c in CHAR_TO_IDX]


def normalize_and_encode(text: str) -> list[int]:
    norm, _ = normalize(text)
    return encode(norm)


def decode(ids) -> str:
    return "".join(VOCAB[i] for i in ids)


def has_digits(text: str) -> bool:
    return any(ch.isdigit() for ch in text)


def clean_corpus_sentence(text: str, lang: str) -> str | None:
    """Accept only speech-friendly sentences for TTS training data.

    Numbers and exotic symbols make TTS say words that are missing from the
    normalized target, so those sentences are rejected.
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
    letters = sum(ch.isalpha() for ch in text)
    if letters < 20:
        return None
    norm, _ = normalize(text)
    if len(norm) < 15:
        return None
    return text
