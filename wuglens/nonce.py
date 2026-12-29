"""Generate invented Turkish-looking stems that do not occur in the training text."""
from __future__ import annotations

import random

from .harmony import BACK, VOWELS

ONSETS = "b c ç d f g h k m n p r s ş t v y z".split()
MEDIAL = ONSETS + "l l r n m rd nd lt mb rs nt rk lk şk st".split()
# l is excluded (it can be palatal, as in "goller"), and so are p, ç, t, k, which
# often change before a vowel (kitap -> kitabı). The rule is then unambiguous.
CODAS = "m n r z s ş".split()


def stems(per_cell: int, known: set[str], seed: int = 0) -> list[dict]:
    """Balanced two-syllable stems: per_cell for each (last vowel, harmonic?) pair.

    'harmonic' says whether the two stem vowels agree in frontness. In a clashing stem
    such as 'bekom', only the last vowel gives the right answer.
    """
    rng, out, used = random.Random(seed), [], set()  # nosec B311 - not cryptographic
    for v2 in "aeıioöuü":
        for harmonic in (True, False):
            n = 0
            while n < per_cell:
                v1 = rng.choice([v for v in sorted(VOWELS) if ((v in BACK) == (v2 in BACK)) == harmonic])
                w = rng.choice(ONSETS) + v1 + rng.choice(MEDIAL) + v2 + rng.choice(CODAS)
                if w in used or any(k in known for k in (w, w[:-1])):
                    continue
                used.add(w)
                out.append({"stem": w, "last": v2, "harmonic": harmonic})
                n += 1
    return out


# The vowel moves away from the suffix one
# consonant at a time. Three and four consonants are unnatural in Turkish on purpose.
CLUSTERS = {
    1: "m n r z s".split(),
    2: "rs ns rz ms nz".split(),
    3: "rst nks rks mps nst".split(),
    4: "rnst rkst nkst mpst rtst".split(),
}


def far_stems(per_cell: int, known: set[str], seed: int = 1) -> list[dict]:
    """Clashing stems whose last vowel is 1-4 consonants away from the suffix."""
    rng, out, used = random.Random(seed), [], set()  # nosec B311 - not cryptographic
    for gap, codas in CLUSTERS.items():
        for v2 in "aeıioöuü":
            n = 0
            while n < per_cell:
                v1 = rng.choice([v for v in sorted(VOWELS) if (v in BACK) != (v2 in BACK)])
                head = rng.choice(ONSETS) + v1 + rng.choice(MEDIAL) + v2
                w = head + rng.choice(codas)
                if w in used or w in known or head + w[len(head)] in known:
                    continue
                used.add(w)
                out.append({"stem": w, "last": v2, "gap": gap})
                n += 1
    return out


SOFTENS = {"k": "ğ", "p": "b", "ç": "c"}


def softening_stems(per_cell: int, known: set[str], seed: int = 2) -> list[dict]:
    """Stems ending in k, p or ç, with one or two syllables.

    'open' is the stem without its last consonant. Neither its hard nor its soft
    continuation starts a word of the training text. Few one-syllable stems pass that
    test, so those cells can be smaller than per_cell.
    """
    rng, out = random.Random(seed), []  # nosec B311 - not cryptographic
    vowels = sorted(VOWELS)
    for hard, soft in SOFTENS.items():
        for syllables in (2, 1):
            if syllables == 1:
                pool = sorted({o + v for o in ONSETS for v in vowels})
            else:
                pool = sorted({o + a + m + v for o in ONSETS for a in vowels for m in MEDIAL for v in vowels})
            pool = [p for p in pool if p + hard not in known and p + soft not in known]
            for p in rng.sample(pool, min(per_cell, len(pool))):
                out.append({"stem": p + hard, "open": p, "hard": hard, "soft": soft, "syllables": syllables})
    return out
