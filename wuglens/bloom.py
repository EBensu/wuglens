"""A Bloom filter small enough to ship with the page.

It answers "have I seen this word?" and may wrongly say yes (about 2% of the time) but
never wrongly say no. For rejecting known words that is the harmless direction.
"""
from __future__ import annotations

import base64
import math


def fnv(s: str, seed: int = 0) -> int:
    """32-bit FNV-1a over UTF-16 code units, so the browser computes the same value."""
    h = 2166136261 ^ seed
    for c in s:
        h = ((h ^ ord(c)) * 16777619) & 0xFFFFFFFF
    return h


class Bloom:
    def __init__(self, items, bits_per_item: int = 8):
        items = list(items)
        self.m = max(64, len(items) * bits_per_item)
        self.k = max(1, round(bits_per_item * math.log(2)))
        self.data = bytearray((self.m + 7) // 8)
        for s in items:
            for i in self._at(s):
                self.data[i >> 3] |= 1 << (i & 7)

    def _at(self, s: str):
        a, b = fnv(s), fnv(s, 0x9747B28C) | 1
        return ((a + j * b) % self.m for j in range(self.k))

    def __contains__(self, s: str) -> bool:
        return all(self.data[i >> 3] >> (i & 7) & 1 for i in self._at(s))

    def pack(self) -> dict:
        return {"m": self.m, "k": self.k, "data": base64.b64encode(bytes(self.data)).decode()}
