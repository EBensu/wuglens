"""Turkish-aware normalisation and the character vocabulary."""
from __future__ import annotations

import re

LETTERS = "abcçdefgğhıijklmnoöprsştuüvyz"
VOCAB = "\n " + LETTERS + "âîûqwx" + "0123456789" + ".,;:!?'\"-()%"
STOI = {c: i for i, c in enumerate(VOCAB)}

_QUOTES = str.maketrans({
    "’": "'", "‘": "'", "`": "'", "´": "'",
    "“": '"', "”": '"', "„": '"', "«": '"', "»": '"',
    "–": "-", "—": "-", "…": ".",
})
_SPACES = re.compile(r"\s+")


def lower_tr(s: str) -> str:
    """Lower-case with the Turkish dotted/dotless i. str.lower() gets both wrong."""
    return s.replace("İ", "i").replace("I", "ı").lower()


def normalise(s: str) -> str:
    return _SPACES.sub(" ", lower_tr(s.translate(_QUOTES))).strip()


def in_vocab(s: str) -> bool:
    return all(c in STOI for c in s)


def encode(s: str) -> list[int]:
    return [STOI[c] for c in s]


def decode(ids) -> str:
    return "".join(VOCAB[int(i)] for i in ids)
