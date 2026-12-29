import json
import math
import pathlib
import re
import shutil
import subprocess

import numpy as np
import pytest
import torch

from wuglens.bloom import Bloom, fnv
from wuglens.model import CharLM, Config
from wuglens.ngram import NGram, TierNGram
from wuglens.text import VOCAB, decode, encode, lower_tr, normalise

ROOT = pathlib.Path(__file__).parents[1]


def small():
    torch.manual_seed(0)
    return CharLM(Config(len(VOCAB), 32, 2, 2, 16)).eval()


def test_turkish_lowercase():
    assert lower_tr("IŞIK İSTANBUL") == "ışık istanbul"
    assert normalise("  “Ankara’da”  – I ") == "\"ankara'da\" - ı"


def test_encoding_round_trip():
    s = "bu bir deneme, değil mi?\n"
    assert decode(encode(s)) == s
    assert len(set(VOCAB)) == len(VOCAB)


def test_model_cannot_see_the_future():
    m, x = small(), torch.randint(0, len(VOCAB), (1, 20))
    y = x.clone()
    y[0, 12:] = 3
    assert torch.allclose(m(x)[0, :12], m(y)[0, :12], atol=1e-6)


def test_explicit_attention_equals_fast_path():
    m, x, keep = small(), torch.randint(0, len(VOCAB), (2, 20)), []
    assert torch.allclose(m(x), m(x, keep=keep), atol=1e-5)
    assert len(keep) == 2 and torch.allclose(keep[0].sum(-1), torch.ones(2, 2, 20))


def test_blocked_letter_has_no_influence():
    m, x = small(), torch.randint(4, len(VOCAB), (1, 12))
    y = x.clone()
    y[0, 5] = 3
    block = torch.zeros(1, 12, 12, dtype=torch.bool)
    block[0, 6:, 5] = True
    assert torch.allclose(m(x, block)[0, 6:], m(y, block)[0, 6:], atol=1e-6)
    assert not torch.allclose(m(x)[0, 6:], m(y)[0, 6:], atol=1e-6)


def test_push_acts_only_from_its_layer_on():
    m, x = small(), torch.randint(0, len(VOCAB), (1, 10))
    plain, moved = [], []
    base = m(x, states=plain)
    add = torch.zeros(1, 10, 16)
    add[0, 6:] = 1.0
    out = m(x, push=(1, add), states=moved)
    assert torch.equal(plain[0], moved[0])
    assert torch.allclose(moved[1] - plain[1], add, atol=1e-6)
    assert torch.allclose(out[0, :6], base[0, :6]) and not torch.allclose(out[0, 6:], base[0, 6:])


def test_ngram_is_a_distribution_and_matches_hand_count():
    g = NGram(np.array(encode("abab" * 3 + "ac")), 3)
    for ctx in ("", "a", "ab", "zz"):
        assert math.isclose(sum(math.exp(g.score(ctx, c)) for c in VOCAB), 1, rel_tol=1e-9)
    # Witten-Bell by hand: a is 7 of 14 characters (3 types); b is always followed by a (6 times, 1 type).
    uni = (7 + 3 / len(VOCAB)) / 17
    assert math.isclose(math.exp(g.score("b", "a")), (6 + uni) / 7, rel_tol=1e-9)


def test_tier_model_remembers_a_distant_vowel_within_the_word():
    g = TierNGram(np.array(encode("\nosta esti orna erni osla esli ")))
    for ctx in ("", "bo", "borst", "e "):
        assert math.isclose(sum(math.exp(g.score(ctx, c)) for c in VOCAB), 1, rel_tol=1e-9)
    assert g.score("borst", "a") > g.score("borst", "i")
    assert g.score("berst", "i") > g.score("berst", "a")
    # the vowel of an earlier word must not leak into this one
    assert g.score("o st", "a") == g.score("e st", "a")


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_browser_engine_matches_reference():
    """docs/reference.json holds PyTorch log-probabilities for the published weights."""
    ref = json.loads((ROOT / "tests/reference.json").read_text(encoding="utf-8"))
    js = """
      const fs=require('fs');globalThis.window=globalThis;
      eval(fs.readFileSync('docs/model.js','utf8'));
      const E=require('./docs/engine.js'),m=new E(WUGLENS_MODEL),r=JSON.parse(fs.readFileSync('tests/reference.json','utf8'));
      eval(fs.readFileSync('docs/results.js','utf8'));const P=WUGLENS_RESULTS.push;
      console.log(JSON.stringify(r.map(x=>{let o;m.encode(x.text).forEach((id,t)=>{o=m.step(id,t,x.hide,null,{...P,amount:x.amount,from:8})});return Array.from(o)})));
    """
    out = subprocess.run(["node", "-e", js], cwd=ROOT, capture_output=True, text=True, check=True)
    for mine, r in zip(json.loads(out.stdout), ref):
        assert np.abs(np.array(mine) - np.array(r["logp"])).max() < 1e-3


def percent(v):
    return f"{int(1000 * v + 0.5 + 1e-9) / 10:.1f}"  # round half up, as the page does


def test_readme_numbers_match_results():
    r = json.loads((ROOT / "results/results.json").read_text(encoding="utf-8"))["models"]
    table = (ROOT / "README.md").read_text(encoding="utf-8")
    for key, name in (("base", "Large transformer"), ("tiny", "Small transformer"), ("7-gram", "7-gram")):
        row = next(x for x in table.splitlines() if x.startswith(f"| {name}"))
        cells = re.findall(r"\d+\.\d+", row)
        m = r[key]
        want = [f"{m['test_bpc']:.2f}", percent(m["nonce"]["all"]["acc"])]
        want += [percent(m["gap"][g]["acc"]) for g in "1234"]
        want += [f"{m['irregular']:.1f}"]
        assert cells == want, name


def test_bloom_never_forgets_and_rarely_invents():
    b = Bloom(f"kelime{i}" for i in range(2000))
    assert all(f"kelime{i}" in b for i in range(2000))
    assert sum(f"başka{i}" in b for i in range(2000)) < 100


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_browser_filter_matches_python():
    words = [f"şöğ{i}ıç" for i in range(400)]
    b = Bloom(words[:200], 4)
    js = ("const E=require('./docs/engine.js');const [p,w]=JSON.parse(process.argv[1]);const b=new E.Bloom(p);"
          "console.log(JSON.stringify(w.map(x=>[b.has(x),E.fnv(x)])))")
    out = subprocess.run(["node", "-e", js, json.dumps([b.pack(), words])], cwd=ROOT, capture_output=True, text=True, check=True)
    assert json.loads(out.stdout) == [[w in b, fnv(w)] for w in words]
