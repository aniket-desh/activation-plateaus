"""Rebuild the 128 WikiText-2 prompt pairs of the GPT-2 Small pilot and save their token ids to pairs.json.

Each pair shares 15 tokens; A ends in the natural next word and B in a word drawn from elsewhere in the corpus.
All GPT-2 sizes share this tokenizer. The checksums pin the inputs and the sampled pairs.
"""
import functools
import hashlib
import json
import re
import urllib.request
from pathlib import Path

import numpy as np

WIKITEXT = ("https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/test.txt",
            "d790b833ef8cf03a90db7bf1271b7520b83c45ce07ba3c1a9699df81e239eca0")
TOKENIZER = ("https://huggingface.co/openai-community/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e/tokenizer.json",
             "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6")
PAIRS_SHA256 = "a64367984e159e363285d7af393c5b7a1fe237f99416997e13897a2a9adfe72c"


def download(url, sha256):
    data = urllib.request.urlopen(url, timeout=60).read()
    assert hashlib.sha256(data).hexdigest() == sha256, f"checksum mismatch: {url}"
    return data


wt_bytes = download(*WIKITEXT)
tok = json.loads(download(*TOKENIZER))["model"]
V = tok["vocab"]
IV = {v: k for k, v in V.items()}
rank = {(tuple(s.split(" ")) if isinstance(s, str) else tuple(s)): i for i, s in enumerate(tok["merges"])}


@functools.lru_cache(None)
def piece(x):
    x = tuple(x.replace(" ", "Ġ").replace("\n", "Ċ"))
    while len(x) > 1:
        z = min(zip(x, x[1:]), key=lambda p: rank.get(p, 100000))
        if z not in rank:
            break
        a, i = [], 0
        while i < len(x):
            if x[i:i + 2] == z:
                a.append(z[0] + z[1])
                i += 2
            else:
                a.append(x[i])
                i += 1
        x = tuple(a)
    return [V[p] for p in x]


def enc(s):
    pattern = r"'s|'t|'re|'ve|'m|'ll|'d| ?[a-zA-Z]+| ?[0-9]+| ?[^\sa-zA-Z0-9]+|\s+(?!\S)|\s+"
    return [token_id for t in re.findall(pattern, s) for token_id in piece(t)]


def dec(ids):
    return "".join(IV[i] for i in ids).replace("Ġ", " ").replace("Ċ", "\n")


def sample():
    rng = np.random.default_rng(20261226)
    paragraphs = [line.strip() for line in wt_bytes.decode().splitlines()
                  if len(line) > 120 and not line.strip().startswith("=")]

    def good(i):
        return bool(re.fullmatch("Ġ[A-Za-z]+", IV[i]))

    rows = []
    for line in rng.permutation(paragraphs):
        line = re.sub(" ([,.:?!;])", r"\1", line)
        line = line.replace(" @-@ ", "-").replace(" 's", "'s")
        chunks = sorted(re.split(r"<unk>|[^\x20-\x7e]", line), key=len, reverse=True)
        for chunk in chunks:
            if len(chunk) < 65:
                break
            ids = enc(chunk)
            poss = [i for i in range(15, len(ids) - 1)
                    if good(ids[i]) and IV[ids[i + 1]].startswith("Ġ") and good(ids[i - 15])]
            if poss:
                i = rng.choice(poss)
                rows.append(ids[i - 15:i + 1])
                break
        if len(rows) == 300:
            break
    assert len(rows) == 300

    A = np.array(rows[:128])
    B = A.copy()
    for row in B:
        while True:
            y = rows[rng.integers(128, len(rows))][-1]
            if y != row[-1]:
                break
        row[-1] = y
    return A, B


A, B = sample()
digest = hashlib.sha256(np.column_stack((A, B[:, -1])).astype("<i4").tobytes(order="C")).hexdigest()
assert digest == PAIRS_SHA256, digest
pairs = [dict(prefix=dec(a[:-1]), word_a=dec(a[-1:]), word_b=dec(b[-1:]), ids_a=a.tolist(), ids_b=b.tolist())
         for a, b in zip(A, B)]
out = Path(__file__).parent / "pairs.json"
out.write_text("[\n" + ",\n".join(json.dumps(p) for p in pairs) + "\n]\n")
print(f"{len(pairs)} pairs, checksum matches -> {out}")
