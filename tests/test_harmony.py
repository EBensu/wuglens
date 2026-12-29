import json
import pathlib
import shutil
import subprocess

import pytest

from wuglens.harmony import SUFFIXES, alternatives, attach, flip
from wuglens.nonce import far_stems, softening_stems, stems

ROOT = pathlib.Path(__file__).parents[1]


@pytest.mark.parametrize("stem, template, expected", [
    ("ev", "lAr", "ler"), ("okul", "lAr", "lar"), ("göz", "lAr", "ler"), ("kız", "lAr", "lar"),
    ("ev", "DA", "de"), ("ağaç", "DA", "ta"), ("okul", "DAn", "dan"), ("iş", "DAn", "ten"),
    ("kız", "I", "ı"), ("göz", "I", "ü"), ("okul", "I", "u"), ("ev", "I", "i"),
    ("göz", "ImIz", "ümüz"), ("okul", "ImIz", "umuz"), ("ev", "ImIz", "imiz"), ("tuz", "lI", "lu"),
])
def test_rule_on_real_words(stem, template, expected):
    assert attach(stem, template) == expected


def test_alternatives_count():
    assert [len(alternatives(t)) for t in SUFFIXES.values()] == [2, 4, 4, 4, 4, 4, 4]


def test_stems_are_balanced_new_and_repeatable():
    known = {"kalem", "kale"}
    a = stems(5, known)
    assert a == stems(5, known) and len(a) == 80 == len({r["stem"] for r in a})
    assert not known & {r["stem"] for r in a}
    assert sum(r["harmonic"] for r in a) == 40


def test_far_stems_have_the_stated_gap():
    for r in far_stems(3, set()):
        tail = r["stem"][r["stem"].rindex(r["last"]) + 1:]
        assert len(tail) == r["gap"]


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_page_uses_the_same_rule():
    words = [r["stem"] for r in stems(3, set())]
    js = ("const H=require('./docs/harmony.js');const w=JSON.parse(process.argv[1]);"
          "console.log(JSON.stringify(w.map(s=>H.SUFFIXES.map(x=>H.attach(s,x.tpl)))))")
    out = subprocess.run(["node", "-e", js, json.dumps(words)], cwd=ROOT, capture_output=True, text=True, check=True)
    assert json.loads(out.stdout) == [[attach(w, t) for t in SUFFIXES.values()] for w in words]


def test_flip_is_its_own_inverse():
    assert "".join(map(flip, "aeıioöuü")) == "eaiıöoüu"
    assert all(flip(flip(v)) == v for v in "aeıioöuü") and flip("k") == "k"


def test_softening_stems():
    rows = softening_stems(10, {"zök", "tabağ"})
    assert {(r["hard"], r["soft"]) for r in rows} == {("k", "ğ"), ("p", "b"), ("ç", "c")}
    assert not {"zök", "tabak"} & {r["stem"] for r in rows}
    assert all(sum(c in "aeıioöuü" for c in r["stem"]) == r["syllables"] for r in rows)
