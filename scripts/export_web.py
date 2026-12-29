"""Quantise a checkpoint to int8 (one scale per row) and write it for the browser."""
import base64
import json
import pathlib
import sys

import numpy as np
import torch

from wuglens.model import CharLM, load, save
from wuglens.text import VOCAB, encode


def quantise(t: np.ndarray):
    rows = t.reshape(t.shape[0], -1) if t.ndim == 2 else t[None]
    scale = np.maximum(np.abs(rows).max(1), 1e-8) / 127
    return np.round(rows / scale[:, None]).astype(np.int8), scale.astype(np.float32)


def reference(m):
    """Log-probabilities the JavaScript engine has to reproduce."""
    p = json.loads(pathlib.Path("results/results.json").read_text())["steering"]["base"][0]
    out = []
    for text, hide, amount in (("\nbu bekom", -1, 0), ("\nbu bekom", 7, 0), ("\nbu bekoml", -1, 1.5),
                               ("\ntürkiye'nin en büyük ", -1, 0)):
        x, block = torch.tensor([encode(text)]), None
        if hide >= 0:
            block = torch.zeros(1, x.shape[1], x.shape[1], dtype=torch.bool)
            block[0, hide + 1:, hide] = True
        push = torch.zeros(1, x.shape[1], m.c.dim)
        push[0, 8:] = amount * torch.tensor(p["vector"])
        with torch.no_grad():
            lp = m(x, block, push=(p["layer"], push))[0, -1].log_softmax(-1)
        out.append({"text": text, "hide": hide, "amount": amount, "logp": [round(v, 5) for v in lp.tolist()]})
    pathlib.Path("tests/reference.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")


def results():
    """The subset of results/results.json that the page shows."""
    r = json.loads(pathlib.Path("results/results.json").read_text())
    st = json.loads(pathlib.Path("results/nonce_stems.json").read_text())
    h = np.array(r["heads"][r["published_seed"]])
    push = r["steering"]["base"][r["published_seed"]]
    squares = r["square"]["base"]
    if squares[r["published_seed"]]["layer"] != push["layer"]:
        print("note: the two directions act after different layers")
    square = {"cosine": float(np.mean([q["cosine"] for q in squares])),
              "reach": {v: {k: float(np.mean([q["reach"][v][k] for q in squares])) for k in ("moved", "random")} for v in "ıiuü"}}
    out = {
        "round": {"layer": squares[r["published_seed"]]["layer"], "vector": squares[r["published_seed"]]["round"]}, "square": square,
        "chance": r["chance"], "gap_chance": 0.375, "models": r["models"], "cut": r["cut"],
        "curve": r["curve"]["base"], "push": {"layer": push["layer"], "vector": push["vector"]},
        "dose": [[d, *np.mean([[s["crossed"][i], s["random"][i], s["exact"][i]] for s in r["steering"]["base"]], 0).tolist()]
                 for i, d in enumerate(push["doses"])], "head": [int(i) for i in np.unravel_index(h.argmax(), h.shape)],
        "invented": json.loads(pathlib.Path("results/invented.json").read_text(encoding="utf-8")),
        "examples": ["bekom"] + [s["stem"] for s in st if not s["harmonic"]][3::9],
    }
    pathlib.Path("docs/results.js").write_text(
        "window.WUGLENS_RESULTS=" + json.dumps(out, ensure_ascii=False) + ";\n", encoding="utf-8")


def main(run="base-0"):
    results()
    m: CharLM = load(f"runs/{run}/final.pt")
    blob, index = b"", []
    for name, p in m.state_dict().items():
        a = p.detach().numpy()
        if a.ndim == 1:  # biases and norms stay in float32
            raw, kind = a.astype("<f4").tobytes(), "f32"
        else:
            q, s = quantise(a)
            raw, kind = s.astype("<f4").tobytes() + q.tobytes(), "i8"
            with torch.no_grad():
                p.copy_(torch.from_numpy(q * s[:, None]))
        blob += b"\0" * (-len(blob) % 4)
        index.append({"name": name, "shape": list(a.shape), "kind": kind, "at": len(blob)})
        blob += raw
    save(m, f"runs/{run}/int8.pt")  # same weights the browser sees, for the parity test
    reference(m)
    head = {"config": m.c.dict(), "vocab": VOCAB, "tensors": index}
    out = pathlib.Path("docs/model.js")
    out.write_text("window.WUGLENS_MODEL=" + json.dumps(head, ensure_ascii=False)[:-1]
                   + ',"data":"' + base64.b64encode(blob).decode() + '"};\n', encoding="utf-8")
    print(f"{out}: {out.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main(*sys.argv[1:])
