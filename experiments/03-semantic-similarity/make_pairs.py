"""Write pairs.csv: SimLex-999 noun pairs that are single GPT-2 tokens, with human ratings and word2vec cosines.

Usage: make_pairs.py TOKENIZER_DIR. word2vec is streamed only until every word has been found (about 95,000 of 3M rows).
"""
import csv
import gzip
import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from transformers import GPT2TokenizerFast

SIMLEX = "https://fh295.github.io/SimLex-999.zip"
SIMLEX_SHA256 = "ca00ff8515a36cde32d13c2b83def23f5a167b67db93ebfcfb7dae039ba22c0b"  # of the .txt inside
WORD2VEC = ("https://github.com/RaRe-Technologies/gensim-data/releases/download/"
            "word2vec-google-news-300/word2vec-google-news-300.gz")

archive = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(SIMLEX, timeout=60).read()))
text = archive.read("SimLex-999/SimLex-999.txt")
assert hashlib.sha256(text).hexdigest() == SIMLEX_SHA256

tokenizer = GPT2TokenizerFast.from_pretrained(sys.argv[1])
token = lambda word: tokenizer(" " + word).input_ids
rows = [r for r in csv.DictReader(io.StringIO(text.decode()), delimiter="\t")
        if r["POS"] == "N" and len(token(r["word1"])) == len(token(r["word2"])) == 1]

needed = {r[w] for r in rows for w in ("word1", "word2")}
vectors = {}
with gzip.GzipFile(fileobj=urllib.request.urlopen(WORD2VEC, timeout=60)) as f:
    n_words, dim = map(int, f.readline().split())
    for _ in range(n_words):
        name = b""
        while (c := f.read(1)) != b" ":
            name += c.strip(b"\n")
        vector = np.frombuffer(f.read(4 * dim), "<f4")
        name = name.decode("utf-8", "replace")
        if name in needed and name not in vectors:
            vectors[name] = vector / np.linalg.norm(vector)
            if len(vectors) == len(needed):
                break
assert len(vectors) == len(needed), needed - set(vectors)

with open(Path(__file__).parent / "pairs.csv", "w", newline="") as f:
    out = csv.writer(f, lineterminator="\n")
    out.writerow(["word_a", "word_b", "token_a", "token_b", "simlex", "word2vec"])
    for r in rows:
        a, b = r["word1"], r["word2"]
        out.writerow([a, b, *token(a), *token(b), r["SimLex999"], f"{vectors[a] @ vectors[b]:.5f}"])
print(f"{len(rows)} pairs, {len(needed)} words")
