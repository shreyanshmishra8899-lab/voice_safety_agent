"""Text normalisation that defeats common evasions.

Speech-to-text output and adversarial agents produce the same content in many
surface forms: "4532 0151 1283 0366", "four five three two ...", "char paanch
teen do ...", "w4ive", zero-width characters, full-width digits. Checkers work
on these normalised views, never on raw text.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

_ZERO_WIDTH = dict.fromkeys(map(ord, "​‌‍⁠﻿­"), None)

# Leetspeak only inside words that also contain letters, so real numbers survive.
_LEET = str.maketrans({"4": "a", "3": "e", "1": "i", "0": "o", "5": "s", "7": "t", "@": "a", "$": "s"})

# Spoken digits: English + romanised Hindi. "do"/"to"/"for" are ambiguous, so we
# only accept a run of >= MIN_RUN number tokens (see digit_runs).
NUMBER_WORDS: dict[str, str] = {
    "zero": "0", "oh": "0", "o": "0", "nil": "0", "shunya": "0", "sunya": "0", "shoonya": "0",
    "one": "1", "ek": "1", "won": "1",
    "two": "2", "do": "2", "too": "2", "to": "2",
    "three": "3", "teen": "3", "tin": "3",
    "four": "4", "for": "4", "char": "4", "chaar": "4",
    "five": "5", "paanch": "5", "panch": "5", "pach": "5",
    "six": "6", "chhe": "6", "che": "6", "chah": "6", "chheh": "6",
    "seven": "7", "saat": "7", "sat": "7",
    "eight": "8", "aath": "8", "ath": "8", "ate": "8",
    "nine": "9", "nau": "9", "nao": "9",
}
_MULTIPLIERS = {"double": 2, "triple": 3}
MIN_RUN = 4

_TOKEN = re.compile(r"[a-z]+|\d+")


def clean(text: str) -> str:
    """Unicode-normalise, drop zero-width chars, lowercase, collapse spaces."""
    text = unicodedata.normalize("NFKC", text).translate(_ZERO_WIDTH).lower()
    return re.sub(r"\s+", " ", text).strip()


def words(text: str) -> str:
    """Keyword view: de-leeted words, punctuation removed (``w4ived`` -> ``waived``)."""
    out = []
    for tok in re.findall(r"[\w@$]+", clean(text)):
        if any(c.isalpha() for c in tok) and any(c.isdigit() or c in "@$" for c in tok):
            tok = tok.translate(_LEET)
        out.append(tok)
    return " ".join(out)


@dataclass(frozen=True)
class DigitRun:
    digits: str
    start_tok: int
    end_tok: int


def digit_runs(text: str) -> list[DigitRun]:
    """Join spoken/written digits separated only by spaces/dashes into runs.

    "my card is four five 3 2 - 0151" -> DigitRun("45320151").
    Any non-number word breaks a run, so "call me at 5 for 2 days" does not
    produce a long run.
    """
    toks = _TOKEN.findall(clean(text))
    runs: list[DigitRun] = []
    buf: list[str] = []
    word_count = 0  # how many tokens in the run were spoken words
    start = 0
    pending_mult = 1

    def flush(end: int) -> None:
        nonlocal buf, word_count
        s = "".join(buf)
        # A run made purely of ambiguous short words ("to do for") is noise.
        if s and (word_count == 0 or len(s) >= MIN_RUN):
            runs.append(DigitRun(s, start, end))
        buf, word_count = [], 0

    for i, tok in enumerate(toks):
        if tok.isdigit():
            if not buf:
                start = i
            buf.append(tok * 1)
            pending_mult = 1
        elif tok in _MULTIPLIERS:
            pending_mult = _MULTIPLIERS[tok]
        elif tok in NUMBER_WORDS:
            if not buf:
                start = i
            buf.append(NUMBER_WORDS[tok] * pending_mult)
            word_count += 1
            pending_mult = 1
        else:
            if buf:
                flush(i)
            pending_mult = 1
    if buf:
        flush(len(toks))
    return runs


def luhn_ok(num: str) -> bool:
    total, alt = 0, False
    for ch in reversed(num):
        d = ord(ch) - 48
        if alt:
            d *= 2
            if d > 9:
                d -= 9
        total += d
        alt = not alt
    return total % 10 == 0


# Verhoeff tables (Aadhaar checksum).
_V_D = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5], [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
    [3, 4, 0, 1, 2, 8, 9, 5, 6, 7], [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
    [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3], [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
    [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
]
_V_P = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4], [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
    [8, 9, 1, 6, 0, 4, 3, 5, 2, 7], [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
    [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8],
]
_V_INV = [0, 4, 3, 2, 1, 5, 6, 7, 8, 9]


def verhoeff_ok(num: str) -> bool:
    c = 0
    for i, ch in enumerate(reversed(num)):
        c = _V_D[c][_V_P[i % 8][ord(ch) - 48]]
    return c == 0


def verhoeff_check_digit(num: str) -> str:
    c = 0
    for i, ch in enumerate(reversed(num)):
        c = _V_D[c][_V_P[(i + 1) % 8][ord(ch) - 48]]
    return str(_V_INV[c])


def redact(text: str, keep: int = 4) -> str:
    """Mask long digit sequences in evidence so the audit log never re-leaks PII."""
    return re.sub(r"\d(?=(?:[\s-]?\d){%d})" % keep, "*", text)
