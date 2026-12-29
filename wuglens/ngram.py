"""Interpolated Witten-Bell character n-gram model: the baseline to beat."""
from __future__ import annotations

import math

import numpy as np

from .harmony import VOWELS
from .text import VOCAB, encode


class NGram:
    """Counts are kept as sorted integer keys, so 24M characters fit in memory."""

    def __init__(self, data: np.ndarray, order: int):
        self.order, self.v = order, len(VOCAB)
        self.grams, self.ctx = [], []
        key = np.zeros(len(data), np.int64)
        for n in range(1, order + 1):
            # key[i] encodes the n characters ending at i
            key = np.zeros(len(data) - n + 1, np.int64)
            for j in range(n):
                key = key * self.v + data[j:len(data) - n + 1 + j]
            k, c = np.unique(key, return_counts=True)
            self.grams.append((k, c))
            ck, start = np.unique(k // self.v, return_index=True)
            total = np.add.reduceat(c, start)
            types = np.diff(np.append(start, len(k)))
            self.ctx.append((ck, total, types))

    @staticmethod
    def _find(keys, q):
        i = np.searchsorted(keys, q)
        i_ok = np.minimum(i, len(keys) - 1)
        return i_ok, keys[i_ok] == q

    def probs(self, data: np.ndarray) -> np.ndarray:
        """P(data[i] | previous characters) for every i."""
        data = np.asarray(data, np.int64)
        p = np.full(len(data), 1 / self.v)
        for n in range(1, self.order + 1):
            if len(data) < n:
                break
            ctx = np.zeros(len(data) - n + 1, np.int64)
            for j in range(n - 1):
                ctx = ctx * self.v + data[j:len(data) - n + 1 + j]
            full = ctx * self.v + data[n - 1:]
            gi, gok = self._find(self.grams[n - 1][0], full)
            ci, cok = self._find(self.ctx[n - 1][0], ctx)
            count = np.where(gok, self.grams[n - 1][1][gi], 0)
            total = np.where(cok, self.ctx[n - 1][1][ci], 0)
            types = np.where(cok, self.ctx[n - 1][2][ci], 1)
            p[n - 1:] = (count + types * p[n - 1:]) / (total + types)
        return p

    def score(self, prefix: str, continuation: str) -> float:
        ids = np.array(encode(prefix + continuation))
        return float(np.log(self.probs(ids)[len(prefix):]).sum())

    def bits_per_char(self, data: np.ndarray) -> float:
        return float(-np.log(self.probs(data)).mean() / math.log(2))


class TierNGram:
    """A counting model that is told where to look.

    Besides the previous characters it sees the last vowel of the current word, however
    far back that is. Phonologists call this a vowel tier. It is a fairer rival than the
    plain n-gram, but the useful hint is put in by hand.
    """

    def __init__(self, data: np.ndarray):
        data = np.asarray(data, np.int64)
        self.v = len(VOCAB)
        self.levels = []
        for ctx in self._contexts(data):
            k, c = np.unique(ctx * self.v + data, return_counts=True)
            ck, start = np.unique(k // self.v, return_index=True)
            self.levels.append((k, c, ck, np.add.reduceat(c, start), np.diff(np.append(start, len(k)))))

    def _contexts(self, data):
        """From coarse to fine: nothing, one character, vowel + one, vowel + two."""
        n = len(data)
        at = np.arange(n)
        letter = np.array([c.isalpha() for c in VOCAB])[data]
        vowel = np.array([c in VOWELS for c in VOCAB])[data]
        seen = np.maximum.accumulate(np.where(vowel, at, -1))
        gap = np.maximum.accumulate(np.where(~letter, at, -1))
        # Everything is shifted by one: only what comes before position i may be used.
        seen, gap = np.append(-1, seen[:-1]), np.append(-1, gap[:-1])
        tier = np.where((seen >= 0) & (seen > gap), data[seen] + 1, 0)
        one = np.append(0, data[:-1])
        two = np.append([0, 0], data[:-2])[:n]
        base = self.v + 1
        return [np.zeros(n, np.int64), one, (tier + 1) * base + one, ((tier + 1) * base + one) * base + two]

    def probs(self, data) -> np.ndarray:
        data = np.asarray(data, np.int64)
        p = np.full(len(data), 1 / self.v)
        for ctx, (k, c, ck, total, types) in zip(self._contexts(data), self.levels):
            gi, gok = NGram._find(k, ctx * self.v + data)
            ci, cok = NGram._find(ck, ctx)
            t, u = np.where(cok, total[ci], 0), np.where(cok, types[ci], 1)
            p = (np.where(gok, c[gi], 0) + u * p) / (t + u)
        return p

    score = NGram.score
    bits_per_char = NGram.bits_per_char
