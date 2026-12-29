"""Run every measurement reported in the README and write results/*.json."""
import argparse
import json
import pathlib
import re

import numpy as np
import torch

from scripts.train import bits_per_char
from wuglens.harmony import FRONT, ROUND, SUFFIXES, VOWELS, alternatives, attach, flip, four_way, last_vowel, two_way
from wuglens.model import load
from wuglens.ngram import NGram, TierNGram
from wuglens.nonce import far_stems, softening_stems, stems
from wuglens.text import encode

RESULTS = pathlib.Path("results")
CARRIERS = ["\n", "\nbu ", "\nbüyük ", "\nonun ", "\nyeni bir "]
# Real words whose suffix breaks the rule because the final l or t is palatal.
EXCEPTIONS = ["saat", "gol", "rol", "hayal", "kontrol", "alkol", "festival", "sembol",
              "petrol", "ihtimal", "meşgul", "kabul", "usul", "ihmal", "protokol"]
SEEDS = (0, 1, 2)
PUBLISHED = 0  # fixed before the other runs existed
DOSES = (0, 0.5, 1, 1.5, 2)


def pack(rows):
    n = max(map(len, rows))
    return torch.tensor([r + [0] * (n - len(r)) for r in rows])


@torch.no_grad()
def lm_scores(model, pairs, block_fn=None, push_fn=None, batch=512):
    """Sum of log P(continuation | prefix) for each (prefix, continuation) pair."""
    out = []
    for i in range(0, len(pairs), batch):
        part = pairs[i:i + batch]
        ids = [encode(p + c) for p, c in part]
        x = pack(ids)
        block = None
        if block_fn:
            block = torch.zeros(len(part), x.shape[1], x.shape[1], dtype=torch.bool)
            for b, j in enumerate(range(i, i + len(part))):
                at = block_fn(j)
                block[b, at + 1:, at] = True  # nobody later may look at this character
        push = None
        if push_fn:
            layer, vec = push_fn(0)[:2]
            add = torch.zeros(len(part), x.shape[1], model.c.dim)
            for b, j in enumerate(range(i, i + len(part))):
                _, _, start, amount = push_fn(j)
                add[b, start:] = amount * vec
            push = (layer, add)
        lp = model(x, block, push=push).log_softmax(-1)
        for b, (p, c) in enumerate(part):
            pos = torch.arange(len(p) - 1, len(p) + len(c) - 1)
            out.append(lp[b, pos, x[b, pos + 1]].sum().item())
    return np.array(out)


def items(stem_rows, suffixes=tuple(SUFFIXES)):
    """One item per stem, suffix and carrier, with the right form listed first."""
    for r in stem_rows:
        for name in suffixes:
            tpl = SUFFIXES[name]
            good = attach(r["stem"], tpl)
            forms = [good] + [f for f in alternatives(tpl) if f != good]
            for carrier in CARRIERS:
                yield {**r, "suffix": name, "carrier": carrier, "forms": forms}


def judge(scorer, its):
    pairs = [(it["carrier"] + it["stem"], f + " ") for it in its for f in it["forms"]]
    s, k, right = scorer(pairs), 0, []
    for it in its:
        n = len(it["forms"])
        right.append(int(np.argmax(s[k:k + n]) == 0))
        k += n
    return np.array(right)


def summary(its, right, seed=0):
    """Accuracy with a 95% bootstrap interval that resamples stems, not items."""
    names = {s: i for i, s in enumerate(dict.fromkeys(it["stem"] for it in its))}
    idx = np.array([names[it["stem"]] for it in its])
    hit, cnt = np.bincount(idx, right, len(names)), np.bincount(idx, minlength=len(names))
    pick = np.random.default_rng(seed).integers(0, len(names), (2000, len(names)))
    lo, hi = np.percentile(hit[pick].sum(1) / cnt[pick].sum(1), [2.5, 97.5])
    return {"acc": right.mean(), "lo": lo, "hi": hi, "stems": len(names), "items": len(its)}


def breakdown(its, right):
    def sub(f):
        m = [i for i, it in enumerate(its) if f(it)]
        return summary([its[i] for i in m], right[m])
    return {
        "all": sub(lambda it: True),
        "agreeing": sub(lambda it: it["harmonic"]),
        "clashing": sub(lambda it: not it["harmonic"]),
        **{s: sub(lambda it, s=s: it["suffix"] == s) for s in SUFFIXES},
    }


def exceptions(scorer):
    """Plural of palatal loanwords: does the model prefer saatler (right) or saatlar (rule)?"""
    out = {}
    for w in EXCEPTIONS:
        rule = attach(w, "lAr")
        real = {"lar": "ler", "ler": "lar"}[rule]
        s = scorer([("\n" + w, real + " "), ("\n" + w, rule + " ")])
        out[w] = {"attested": w + real, "margin": float(s[0] - s[1])}
    return out


def by_gap(right, its):
    out = {}
    for g in sorted({it["gap"] for it in its}):
        m = [i for i, it in enumerate(its) if it["gap"] == g]
        out[g] = summary([its[i] for i in m], right[m])
    return out


def nth(it, which):
    """Index, inside carrier + stem, of the last or first stem vowel or of the onset."""
    base, vs = len(it["carrier"]), [i for i, c in enumerate(it["stem"]) if c in VOWELS]
    return base + {"last": vs[-1], "first": vs[0], "onset": 0, "coda": len(it["stem"]) - 1}[which]


def softening(scorers, rows):
    """How often is the softened form (ğ, b, c) preferred, before a vowel and before a consonant?

    Turkish wants a high rate before vowels in long words and a rate near zero before consonants.
    """
    pairs = []
    for r in rows:
        v = last_vowel(r["open"])
        i, a = four_way(v), two_way(v)
        for tail in (i, i + "n"):
            pairs += [("\nbu " + r["open"], r["soft"] + tail + " "), ("\nbu " + r["open"], r["hard"] + tail + " ")]
        for hard, soft in (("t" + a, "d" + a), ("t" + a + "n", "d" + a + "n"), ("l" + a + "r",) * 2):
            pairs += [("\nbu " + r["open"], r["soft"] + soft + " "), ("\nbu " + r["open"], r["hard"] + hard + " ")]
    soft = np.mean([(lambda x: x[:, :, 0] > x[:, :, 1])(sc(pairs).reshape(len(rows), 5, 2)) for sc in scorers], 0)
    out = {}
    for syl in (2, 1):
        for h in ("all", "k", "p", "ç"):
            m = [i for i, r in enumerate(rows) if r["syllables"] == syl and h in ("all", r["hard"])]
            cell = {}
            for name, cols in (("vowel", [0, 1]), ("consonant", [2, 3, 4])):
                its = [{"stem": rows[i]["stem"]} for i in m for _ in cols]
                cell[name] = summary(its, soft[m][:, cols].ravel())
            out[f"{h}-{syl}"] = cell
    return out


def steering(m, st):
    """Find a front/back direction on half of the stems, then push the other half with it.

    Two scores. 'crossed': every vowel of the chosen form is now at the other end of the
    front/back scale. 'exact' is stricter: nothing else changed either, so rounding
    (i/ü, ı/u) and d/t must still be right.
    """
    half = {r["stem"] for i, r in enumerate(st) if i % 2 == 0}
    its = [it for it in items(st) if it["carrier"] == "\nbu "]
    find, test = [it for it in its if it["stem"] in half], [it for it in its if it["stem"] not in half]

    sums = np.zeros((m.c.layers, 2, m.c.dim))
    count = np.zeros(2)
    with torch.no_grad():
        for it in find:
            good, states = it["forms"][0], []
            k = next(i for i, c in enumerate(good) if c in VOWELS)
            m(torch.tensor([encode(it["carrier"] + it["stem"] + good[:k])]), states=states)
            f = int(it["last"] in FRONT)
            count[f] += 1
            sums[:, f] += np.array([s[0, -1].numpy() for s in states])
    direction = sums[:, 1] / count[1] - sums[:, 0] / count[0]

    def mirrored(some, layer, vec, dose):
        order = [[it["forms"][0]] + it["forms"][1:] for it in some]
        meta = [(len(it["carrier"] + it["stem"]) - 1, -dose if it["last"] in FRONT else dose) for it in some for _ in it["forms"]]
        v = torch.tensor(vec, dtype=torch.float32)
        s = lm_scores(m, [(it["carrier"] + it["stem"], f + " ") for it in some for f in it["forms"]],
                      push_fn=lambda j: (layer, v, *meta[j]))
        k, hits = 0, []
        for forms in order:
            top = forms[int(np.argmax(s[k:k + len(forms)]))]
            good = [c for c in forms[0] if c in VOWELS]
            hits.append(([c in FRONT for c in top if c in VOWELS] == [c not in FRONT for c in good],
                         top == "".join(flip(c) for c in forms[0])))
            k += len(forms)
        return np.array(hits, float)

    layer = int(np.argmax([mirrored(find, i, direction[i], 1)[:, 0].mean() for i in range(m.c.layers)]))
    vec, rng = direction[layer], np.random.default_rng(0)
    curve, noise = [], []
    for d in DOSES:
        hit = mirrored(test, layer, vec, d)
        curve.append(hit.mean(0).tolist())
        r = []
        for _ in range(3):
            z = rng.normal(size=len(vec))
            r.append(mirrored(test, layer, z * np.linalg.norm(vec) / np.linalg.norm(z), d)[:, 0].mean())
        noise.append(float(np.mean(r)))
    names = [it["suffix"] for it in test]
    return {"layer": layer, "vector": [round(float(v), 5) for v in vec], "doses": DOSES, "crossed": [c[0] for c in curve],
            "exact": [c[1] for c in curve], "random": noise, "test_stems": len({it["stem"] for it in test}),
            "by_suffix": {s: hit[[n == s for n in names]].mean(0).tolist() for s in SUFFIXES}}


def vowel_square(m, st):
    """Steer to any of ı, i, u, ü with two directions: front/back and rounded/unrounded.

    Directions, layer and strength come from half of the stems, scores from the other
    half. 'moved' counts only words that would not have taken the target vowel anyway.
    """
    four = ("accusative", "genitive", "our", "with")
    half = {r["stem"] for i, r in enumerate(st) if i % 2 == 0}
    its = [it for it in items(st, four) if it["carrier"] == "\nbu "]
    find, test = [it for it in its if it["stem"] in half], [it for it in its if it["stem"] not in half]
    kind = lambda c: np.array([c in FRONT, c in ROUND], int)
    own = lambda some: np.array([kind(four_way(it["last"])) for it in some])

    hidden = []
    with torch.no_grad():
        for it in find:
            good, states = it["forms"][0], []
            k = next(i for i, c in enumerate(good) if c in VOWELS)
            m(torch.tensor([encode(it["carrier"] + it["stem"] + good[:k])]), states=states)
            hidden.append([s[0, -1].numpy() for s in states])
    hidden, y = np.array(hidden), own(find)
    dirs = np.array([[hidden[y[:, d] == 1, i].mean(0) - hidden[y[:, d] == 0, i].mean(0) for d in (0, 1)]
                     for i in range(m.c.layers)])

    def reach(some, layer, pair, strength, target):
        """Share of items whose suffix vowels are all of the target kind after the push."""
        want = kind(target)
        shift = (want - own(some)) * strength
        pairs = [(it["carrier"] + it["stem"], f + " ") for it in some for f in it["forms"]]
        owner = [i for i, it in enumerate(some) for _ in it["forms"]]
        vecs = torch.tensor(shift @ pair, dtype=torch.float32)
        out = []
        for i in range(0, len(pairs), 512):
            part = pairs[i:i + 512]
            x = pack([encode(p + c) for p, c in part])
            add = torch.zeros(len(part), x.shape[1], m.c.dim)
            for b, (p, _) in enumerate(part):
                add[b, len(p) - 1:] = vecs[owner[i + b]]
            with torch.no_grad():
                lp = m(x, push=(layer, add)).log_softmax(-1)
            for b, (p, c) in enumerate(part):
                pos = torch.arange(len(p) - 1, len(p) + len(c) - 1)
                out.append(lp[b, pos, x[b, pos + 1]].sum().item())
        k, hits = 0, []
        for it in some:
            top = it["forms"][int(np.argmax(out[k:k + len(it["forms"])]))]
            hits.append(all((kind(c) == want).all() for c in top if c in VOWELS))
            k += len(it["forms"])
        return np.array(hits, float), np.abs(shift).sum(1) > 0

    score = {(i, a): np.mean([reach(find[::4], i, dirs[i], a, t)[0].mean() for t in "ıiuü"])
             for i in range(m.c.layers) for a in (1, 1.5, 2)}
    layer, strength = max(score, key=score.get)
    pair, rng = dirs[layer], np.random.default_rng(0)
    z = rng.normal(size=pair.shape)
    z *= (np.linalg.norm(pair, axis=1) / np.linalg.norm(z, axis=1))[:, None]
    out = {"layer": layer, "strength": strength, "round": [round(float(v), 5) for v in pair[1]],
           "cosine": float(pair[0] @ pair[1] / np.linalg.norm(pair[0]) / np.linalg.norm(pair[1])), "reach": {}}
    for t in "ıiuü":
        (hit, moved), (noise, _) = reach(test, layer, pair, strength, t), reach(test, layer, z, strength, t)
        out["reach"][t] = {"all": hit.mean(), "moved": hit[moved].mean(), "random": noise[moved].mean()}
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--per-cell", type=int, default=25)
    a.add_argument("--ngram-orders", type=int, nargs="*", default=[3, 5, 7, 9])
    a.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS))
    a = a.parse_args()
    RESULTS.mkdir(exist_ok=True)
    words = set(re.findall(r"\w+", pathlib.Path("data/train.txt").read_text(encoding="utf-8")))
    starts = {w[:n] for w in words for n in (3, 4, 5, 6, 7) if len(w) >= n}
    # No invented stem may even be the beginning of a word in the training text.
    st = stems(a.per_cell, starts)
    its = list(items(st))
    # Only suffixes that never change the stem, so any final cluster is safe.
    far = list(items(far_stems(a.per_cell, starts), ("plural", "with")))
    soft = softening_stems(60, starts)
    (RESULTS / "nonce_stems.json").write_text(json.dumps(st, ensure_ascii=False, indent=0))
    train, test = (np.fromfile(f"data/{k}.bin", np.uint8) for k in ("train", "test"))

    res = {"chance": float(np.mean([1 / len(alternatives(t)) for t in SUFFIXES.values()])),
           "seeds": a.seeds, "published_seed": PUBLISHED, "models": {}}

    def record(name, scorers, params, bpcs):
        """Average right/wrong over training runs, then summarise; keep each run too."""
        r, g = [judge(sc, its) for sc in scorers], [judge(sc, far) for sc in scorers]
        ex = [exceptions(sc) for sc in scorers]
        gaps = [{k: v["acc"] for k, v in by_gap(x, far).items()} for x in g]
        res["models"][name] = {
            "parameters": params, "test_bpc": float(np.mean(bpcs)),
            "nonce": breakdown(its, np.mean(r, 0)), "gap": by_gap(np.mean(g, 0), far),
            "irregular": float(np.mean([sum(e["margin"] > 0 for e in x.values()) for x in ex])),
            "irregular_total": len(EXCEPTIONS), "softening": softening(scorers, soft),
            "runs": [{"test_bpc": float(b), "nonce": float(x.mean()), "gap": q,
                      "irregular": sum(e["margin"] > 0 for e in y.values())}
                     for b, x, q, y in zip(bpcs, r, gaps, ex)]}
        print(name, json.dumps(res["models"][name]["runs"]), flush=True)

    nets = {}
    for size in ("base", "tiny"):
        ms = nets[size] = [load(f"runs/{size}-{s}/final.pt") for s in a.seeds]
        record(size, [lambda p, m=m: lm_scores(m, p) for m in ms], sum(p.numel() for p in ms[0].parameters()),
               [bits_per_char(m, test, m.c.ctx) for m in ms])
    for n in a.ngram_orders:
        g = NGram(train, n)
        record(f"{n}-gram", [lambda p, g=g: np.array([g.score(x, y) for x, y in p])],
               int(sum(len(k) for k, _ in g.grams)), [g.bits_per_char(test[:400_000])])

    g = TierNGram(train)
    record("vowel-tier", [lambda p: np.array([g.score(x, y) for x, y in p])],
           int(sum(len(lv[0]) for lv in g.levels)), [g.bits_per_char(test[:400_000])])

    res["cut"] = {}
    for which in ("last", "first", "onset", "coda"):
        at = [nth(it, which) for it in its for _ in it["forms"]]
        rs = [judge(lambda p, m=m, at=at: lm_scores(m, p, lambda j: at[j]), its) for m in nets["base"]]
        res["cut"][which] = {**breakdown(its, np.mean(rs, 0)), "runs": [float(x.mean()) for x in rs]}
        print("cut", which, res["cut"][which]["runs"], flush=True)

    # Average attention each head gives the last stem vowel while the suffix vowel is chosen.
    one = [it for it in its if it["carrier"] == "\nbu "]
    plural = [it for it in one if it["suffix"] == "plural"]
    res["heads"] = []
    for m in nets["base"]:
        heads = np.zeros((m.c.layers, m.c.heads))
        for it in plural:
            ids, keep = encode(it["carrier"] + it["stem"] + "l"), []
            with torch.no_grad():
                m(torch.tensor([ids]), keep=keep)
            heads += np.array([w[0, :, -1, nth(it, "last")].numpy() for w in keep])
        res["heads"].append((heads / len(plural)).tolist())

    res["steering"] = {size: [steering(m, st) for m in nets[size]] for size in nets}
    for size in nets:
        print("steering", size, [(s["layer"], s["crossed"], s["exact"], s["random"]) for s in res["steering"][size]], flush=True)

    res["square"] = {size: [vowel_square(m, st) for m in nets[size]] for size in nets}
    for size in nets:
        print("square", size, [(q["layer"], q["strength"], q["cosine"], q["reach"]) for q in res["square"][size]], flush=True)

    # One carrier is enough for the curve and keeps this affordable on a laptop.
    res["curve"] = {}
    for size in nets:
        logs = [json.loads(pathlib.Path(f"runs/{size}-{s}/log.json").read_text()) for s in a.seeds]
        out = []
        for rows in list(zip(*logs))[::-2][::-1]:  # every second checkpoint, last one included
            ms = [load(f"runs/{size}-{s}/step{r['step']:06d}.pt") for s, r in zip(a.seeds, rows)]
            rs = [judge(lambda p, mm=mm: lm_scores(mm, p), one) for mm in ms]
            b = breakdown(one, np.mean(rs, 0))
            out.append({"step": rows[0]["step"], "chars": rows[0]["chars"], "val_bpc": float(np.mean([r["val_bpc"] for r in rows])),
                        "nonce": b["all"]["acc"], "agreeing": b["agreeing"]["acc"], "clashing": b["clashing"]["acc"],
                        "runs": [float(x.mean()) for x in rs]})
        res["curve"][size] = out
    (RESULTS / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
