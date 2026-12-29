"""Download the pinned Common Voice sentences, check them, clean them, split them."""
import hashlib
import pathlib
import urllib.request

import numpy as np

from wuglens.text import encode, in_vocab, normalise

COMMIT = "d932278097c36cfa59dba02834d1b20e1742356b"
BASE = f"https://raw.githubusercontent.com/common-voice/common-voice/{COMMIT}/server/data/tr/"
FILES = {
    "wiki.tr.txt": "e1fd44c2c5512f25d55d277150152316036931e5a9438ec0ac328fab6ef962f5",
    "sentence-collector.txt": "28e2d0955f640d001dd90c6205c1e55cde18528a2bed45cc99389bc0d4058ece",
}
DATA = pathlib.Path("data")


def fetch(name: str, sha: str) -> str:
    path = DATA / name
    if not path.exists():
        urllib.request.urlretrieve(BASE + name, path)  # nosec B310 - constant https URL
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise SystemExit(f"{name}: SHA-256 mismatch, refusing to use it")
    return raw.decode("utf-8")


def split_of(s: str) -> str:
    """Assign by content hash, so the split never depends on file order."""
    h = int.from_bytes(hashlib.sha256(s.encode()).digest()[:4], "big") % 100
    return "test" if h < 2 else "val" if h < 4 else "train"


def main() -> None:
    DATA.mkdir(exist_ok=True)
    seen, dropped, parts = set(), 0, {"train": [], "val": [], "test": []}
    for name, sha in FILES.items():
        for line in fetch(name, sha).splitlines():
            s = normalise(line)
            if not s or s in seen:
                continue
            seen.add(s)
            if in_vocab(s):
                parts[split_of(s)].append(s)
            else:
                dropped += 1
    rng = np.random.default_rng(0)
    for k, v in parts.items():
        rng.shuffle(v)
        text = "\n" + "\n".join(v) + "\n"
        (DATA / f"{k}.txt").write_text(text, encoding="utf-8")
        np.array(encode(text), dtype=np.uint8).tofile(DATA / f"{k}.bin")
        print(f"{k:5s} {len(v):7d} sentences {len(text):9d} characters")
    print(f"dropped {dropped} sentences with characters outside the vocabulary")


if __name__ == "__main__":
    main()
