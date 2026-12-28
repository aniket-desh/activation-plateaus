"""Widths of the same word pairs in several contexts, so the words, and nearly the angle at the patch, are held fixed.

numbers   two ... nine after each small sum GPT-2 Large completes correctly; does it matter that one word is the answer?
capitals  eight capitals after each "The capital of X is", which GPT-2 Large always completes correctly
nouns     an animal against a mammal, another animal, an object or an abstraction, where only animals fit and where all fit
rare-nouns  objects and abstractions about as rare as the animals (nearest token ids), added because the first lists were
          more common than the animals and width also depends on frequency
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from transformers import GPT2TokenizerFast

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "02-depth-scaling"))
from run import interpolate, propagate, run_prompt  # noqa: E402

HEADS, BLOCKS = 20, 36
NUMBERS = "two three four five six seven eight nine".split()
SUMS = {"Two plus two": "four", "Two plus three": "five", "Two plus four": "six", "Two plus five": "seven",
        "Three plus one": "four", "Three plus two": "five", "Four plus one": "five"}
CAPITALS = dict(France="Paris", Italy="Rome", Germany="Berlin", Spain="Madrid", Russia="Moscow", Japan="Tokyo",
                Greece="Athens", Austria="Vienna")
NOUNS = dict(mammal="dog cat horse cow rabbit pig", animal="whale spider snake shark eagle bee",
             object="table chair car lamp phone book", abstract="democracy justice theory freedom logic truth")
RARE = {"rare object": "needle bucket carpet lamp spoon curtain",
        "rare abstract": "morality curiosity irony destiny secrecy nostalgia"}
RARE = {kind: words.split() for kind, words in RARE.items()}
NOUNS = {kind: words.split() for kind, words in NOUNS.items()}
NOUN_CONTEXTS = ["My favorite animal is the", "She was thinking about the"]


def design(name):
    """Rows (context, word a, word b, label): label is whether one word is the true answer, or the noun kind."""
    if name == "nouns":
        pairs = [(a, b, "mammal") for a, b in itertools.combinations(NOUNS["mammal"], 2)]
        pairs += [(a, b, kind) for kind in ("animal", "object", "abstract") for a in NOUNS["mammal"] for b in NOUNS[kind]]
        return [(context, *pair) for context in NOUN_CONTEXTS for pair in pairs]
    if name == "rare-nouns":
        return [(context, a, b, kind) for context in NOUN_CONTEXTS for kind in RARE for a in NOUNS["mammal"] for b in RARE[kind]]
    if name == "numbers":
        words, answers = NUMBERS, {f"{s} equals": answer for s, answer in SUMS.items()}
    else:
        words, answers = CAPITALS.values(), {f"The capital of {c} is": answer for c, answer in CAPITALS.items()}
    return [(context, a, b, "true" if answer in (a, b) else "false")
            for context, answer in answers.items() for a, b in itertools.combinations(words, 2)]


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("set", choices=["numbers", "capitals", "nouns", "rare-nouns"])
    parser.add_argument("--model-dir", type=Path, required=True, help="local copy of openai-community/gpt2-large")
    parser.add_argument("--n-alpha", type=int, default=33)
    parser.add_argument("--batch", type=int, default=8, help="pairs per forward pass")
    args = parser.parse_args()

    w = {k.removeprefix("transformer."): v for k, v in load_file(args.model_dir / "model.safetensors").items()}
    tokenizer = GPT2TokenizerFast.from_pretrained(args.model_dir)
    token = lambda word: torch.tensor(tokenizer(" " + word).input_ids)
    alpha = torch.linspace(0, 1, args.n_alpha, dtype=torch.float64)
    rows = design(args.set)
    D, angle, log_p, endpoint_error = [], [], [], 0.0
    for context, group in itertools.groupby(rows, key=lambda row: row[0]):
        group = list(group)
        words = list(dict.fromkeys(word for _, a, b, _ in group for word in (a, b)))
        ids = torch.tensor(tokenizer(context).input_ids)
        # The context is shared, so its keys and values are computed once; the last token of each word's run is the endpoint.
        before = run_prompt(w, ids, HEADS, BLOCKS)[0][-1:]
        runs = [run_prompt(w, torch.cat([ids, token(word)]), HEADS, BLOCKS) for word in words]
        prefix, clean = runs[0][1], torch.stack([stream for stream, _ in runs], 1)  # clean: [depth, word, d]
        log_p.append(propagate(w, before, None, HEADS, 1)[-1] @ w["wte.weight"].T)  # final LayerNorm, unembedding
        log_p[-1] = log_p[-1].log_softmax(-1)[0, torch.cat([token(word) for word in words])].tolist()
        for start in range(0, len(group), args.batch):
            pairs = [(words.index(a), words.index(b)) for _, a, b, _ in group[start : start + args.batch]]
            h_0 = torch.cat([interpolate(clean[0, a], clean[0, b], alpha, "slerp")[0] for a, b in pairs]).float()
            h = propagate(w, h_0, prefix, HEADS, BLOCKS)[:-1].unflatten(1, (len(pairs), -1)).double()
            assert h.isfinite().all()
            ends = torch.stack([clean[:, [a, b]] for a, b in pairs], 1)
            endpoint_error = max(endpoint_error, ((h[:, :, [0, -1]] - ends).norm(dim=-1) / ends.norm(dim=-1)).max().item())
            to_a, to_b = (h - h[:, :, :1]).norm(dim=-1), (h - h[:, :, -1:]).norm(dim=-1)
            D.append((to_a / (to_a + to_b)).transpose(0, 1))
            cosine = torch.cosine_similarity(ends[:, :, 0].double(), ends[:, :, 1].double(), dim=-1)
            angle.append(torch.rad2deg(torch.arccos(cosine)).T)
        print(context, flush=True)

    (HERE / "results").mkdir(exist_ok=True)
    np.savez_compressed(HERE / f"results/matched-{args.set}.npz", rows=np.array(rows), alpha=alpha.numpy(),
                        D=torch.cat(D).float().numpy(), angle=torch.cat(angle).numpy(), log_p=np.array(log_p),
                        record=json.dumps(dict(revision=args.model_dir.name, max_relative_endpoint_error=endpoint_error)))
    print(args.set, len(rows), f"max relative endpoint error {endpoint_error:.1e}")


if __name__ == "__main__":
    main()
