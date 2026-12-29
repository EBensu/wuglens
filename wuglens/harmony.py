"""The rule itself: Turkish vowel harmony and d/t assimilation, as reference answers.

The language model never sees this file. It is used to write the answer key and to
build the wrong alternatives.
"""
from __future__ import annotations

FRONT, BACK, ROUND = set("eiöü"), set("aıou"), set("oöuü")
VOWELS = FRONT | BACK
VOICELESS = set("fstkçşhp")

# A = a/e (two-way), I = ı/i/u/ü (four-way), D = d/t.
SUFFIXES = {
    "plural": "lAr",
    "locative": "DA",
    "ablative": "DAn",
    "accusative": "I",
    "genitive": "In",
    "our": "ImIz",
    "with": "lI",
}


def last_vowel(w: str) -> str | None:
    return next((c for c in reversed(w) if c in VOWELS), None)


def two_way(v: str) -> str:
    return "e" if v in FRONT else "a"


def four_way(v: str) -> str:
    return {(True, False): "i", (True, True): "ü", (False, False): "ı", (False, True): "u"}[
        (v in FRONT, v in ROUND)
    ]


def attach(stem: str, template: str) -> str:
    """Return the suffix in the form the rule requires after this stem."""
    word = stem
    for c in template:
        if c == "A":
            c = two_way(last_vowel(word))
        elif c == "I":
            c = four_way(last_vowel(word))
        elif c == "D":
            c = "t" if word[-1] in VOICELESS else "d"
        word += c
    return word[len(stem):]


def alternatives(template: str) -> list[str]:
    """Every form the suffix can take, so chance level is 1 / len(result)."""
    probes = [c + v + e for c in "b" for v in "aeıioöuü" for e in "ms"]
    return sorted({attach(p, template) for p in probes})


def flip(v: str) -> str:
    """The same vowel at the other end of the front/back scale."""
    pairs = {"e": "a", "i": "ı", "ö": "o", "ü": "u"}
    return {**pairs, **{b: f for f, b in pairs.items()}}.get(v, v)
