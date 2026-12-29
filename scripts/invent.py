"""Let the published model invent words, and check whether they obey vowel harmony."""
import json
import pathlib
import re
from collections import Counter

import numpy as np
import torch

from wuglens.bloom import Bloom, fnv
from wuglens.harmony import FRONT, VOWELS
from wuglens.model import load
from wuglens.text import LETTERS, VOCAB, encode

PREFIXES = ("\nbu ", "\nyeni bir ")
WORD = re.compile(f"[{LETTERS}]{{4,9}}")
# Hashes of common Turkish and English swear words. The page never shows a word that
# contains one of them.
RUDE = pathlib.Path("scripts/rude_hashes.json")


@torch.no_grad()
def sample(model, prefix, n, temperature, rng):
    """n continuations of the prefix, each cut at the first character that is not a letter."""
    x = torch.tensor([encode(prefix)] * n)
    for _ in range(10):
        p = (model(x)[:, -1] / temperature).softmax(-1)
        x = torch.cat([x, torch.multinomial(p, 1, generator=rng)], 1)
    out = ["".join(VOCAB[i] for i in row[len(prefix):]) for row in x.tolist()]
    return [re.match(f"[{LETTERS}]*", s).group() for s in out]


def is_new(w, words, starts):
    """Not a training word, not the start of one, and not a training word plus 1-3 letters."""
    return bool(WORD.fullmatch(w)) and w not in starts and not any(w[:-k] in words for k in (1, 2, 3))


def is_rude(w, rude):
    return any(fnv(w[i:j]) in rude for i in range(len(w)) for j in range(i + 3, len(w) + 1))


def harmonic(w):
    """Do all vowels agree in frontness? None for words with fewer than two vowels."""
    v = [c in FRONT for c in w if c in VOWELS]
    return None if len(v) < 2 else len(set(v)) == 1


def main():
    text = pathlib.Path("data/train.txt").read_text(encoding="utf-8")
    counts = Counter(re.findall(f"[{LETTERS}]+", text))
    words = {w for w in counts if 4 <= len(w) <= 8}
    starts = {w[:n] for w in counts for n in range(4, 10) if len(w) >= n}
    rude = set(json.loads(RUDE.read_text()))
    m, rng = load("runs/base-0/final.pt"), torch.Generator().manual_seed(0)

    found = {}
    for i in range(60):
        for w in sample(m, PREFIXES[i % 2], 1000, 1.0, rng):
            if is_new(w, words, starts) and not is_rude(w, rude):
                found.setdefault(w, None)
    found = list(found)
    mine = [h for h in map(harmonic, found) if h is not None]
    # Every distinct training word of the same length, and the invented words with their
    # vowels dealt out again at random.
    real = [h for h in (harmonic(w) for w in counts if 4 <= len(w) <= 9) if h is not None]
    gen = np.random.default_rng(0)
    pool = gen.permutation([c for w in found for c in w if c in VOWELS]).tolist()
    mixed = [harmonic("".join(pool.pop() if c in VOWELS else c for c in w)) for w in found]
    mixed = [h for h in mixed if h is not None]
    share = {"invented": float(np.mean(mine)), "real": float(np.mean(real)), "shuffled": float(np.mean(mixed)),
             "count": len(mine)}
    print(share, found[:60])
    out = {"harmony": share, "words": [w for w in found if len(w) <= 8 and harmonic(w) is not None][:60]}
    pathlib.Path("results/invented.json").write_text(json.dumps(out, ensure_ascii=False, indent=0), encoding="utf-8")
    known = {"words": Bloom(words).pack(), "starts": Bloom(starts).pack(), "rude": sorted(rude)}
    pathlib.Path("docs/known.js").write_text("window.WUGLENS_KNOWN=" + json.dumps(known) + ";\n", encoding="utf-8")
    print("known.js", round(pathlib.Path("docs/known.js").stat().st_size / 1e6, 2), "MB", len(words), len(starts))


if __name__ == "__main__":
    main()
