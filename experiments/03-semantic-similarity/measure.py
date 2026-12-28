"""Plateau widths and activation similarities for the noun pairs in pairs.csv, in one context.

All pairs share the context, so its keys and values are computed once and several pairs are propagated together.
Saves, per pair: D [pair, depth, alpha], the relative endpoint distance; cosine [pair, depth] of the two words'
last-token residual streams; wte, the cosine of their static token embeddings; js, the Jensen-Shannon divergence
(nats) between their next-token distributions. Depth 0 is the patch, after block 0.
"""
import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from transformers import GPT2TokenizerFast

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "02-depth-scaling"))
from run import interpolate, propagate, run_prompt  # noqa: E402

HEADS, BLOCKS = 20, 36


def js_divergence(log_p, log_q):
    log_m = torch.logaddexp(log_p, log_q) - math.log(2)
    kl = lambda x: (x.exp() * (x - log_m)).sum(-1)
    return 0.5 * (kl(log_p) + kl(log_q))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True, help="local copy of openai-community/gpt2-large")
    parser.add_argument("--context", required=True)
    parser.add_argument("--n-pairs", type=int, help="random subset (seed 0); default: all")
    parser.add_argument("--n-alpha", type=int, default=65)
    parser.add_argument("--batch", type=int, default=4, help="pairs per forward pass")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    rows = list(csv.DictReader(open(HERE / "pairs.csv")))
    index = np.arange(len(rows))
    if args.n_pairs:
        index = np.sort(np.random.default_rng(0).permutation(len(rows))[: args.n_pairs])
    pairs = torch.tensor([[int(rows[i]["token_a"]), int(rows[i]["token_b"])] for i in index])
    tokens, position = pairs.unique(return_inverse=True)  # position: [pair, 2] into tokens

    w = {k.removeprefix("transformer."): v for k, v in load_file(args.model_dir / "model.safetensors").items()}
    context = torch.tensor(GPT2TokenizerFast.from_pretrained(args.model_dir)(args.context).input_ids)
    start = time.time()
    with torch.no_grad():
        # Every word's ordinary run: block 0 on the full sequence, then the shared-prefix propagation.
        _, prefix = run_prompt(w, torch.cat([context, tokens[:1]]), HEADS, BLOCKS)
        first = torch.stack([run_prompt(w, torch.cat([context, t[None]]), HEADS, 1)[0][0] for t in tokens])
        words = torch.cat([propagate(w, part, prefix, HEADS, BLOCKS) for part in first.split(256)], 1)
        log_p = (words[-1] @ w["wte.weight"].T).log_softmax(-1)  # words[-1] is after the final LayerNorm

        # The shared prefix must give the same stream as an ordinary full run.
        check = torch.stack([run_prompt(w, torch.cat([context, t[None]]), HEADS, BLOCKS)[0] for t in tokens[:3]], 1)
        prefix_error = ((words[:-1, :3] - check).norm(dim=-1) / check.norm(dim=-1)).max().item()

        a, b = position.T
        unit = words / words.norm(dim=-1, keepdim=True)
        cosine = (unit[:, a] * unit[:, b]).sum(-1).T[:, :-1]
        static = w["wte.weight"][tokens]
        static = static / static.norm(dim=-1, keepdim=True)
        wte = (static[a] * static[b]).sum(-1)
        js = torch.cat([js_divergence(log_p[i], log_p[j]) for i, j in zip(a.split(64), b.split(64))])

        alpha = torch.linspace(0, 1, args.n_alpha, dtype=torch.float64)
        D, endpoint_error = [], 0.0
        for i, j in zip(a.split(args.batch), b.split(args.batch)):
            h_0 = torch.cat([interpolate(first[p], first[q], alpha, "slerp")[0] for p, q in zip(i, j)]).float()
            h = propagate(w, h_0, prefix, HEADS, BLOCKS)[:-1].unflatten(1, (len(i), -1)).double()
            assert h.isfinite().all()
            ends = torch.stack([words[:-1, i], words[:-1, j]], 2)
            endpoint_error = max(endpoint_error, ((h[:, :, [0, -1]] - ends).norm(dim=-1) / ends.norm(dim=-1)).max().item())
            to_a, to_b = (h - h[:, :, :1]).norm(dim=-1), (h - h[:, :, -1:]).norm(dim=-1)
            D.append((to_a / (to_a + to_b)).transpose(0, 1))
            done = sum(map(len, D))
            if done % 40 < args.batch:
                print(f"{done}/{len(pairs)} pairs, {time.time() - start:.0f} s", flush=True)

    record = dict(model="openai-community/gpt2-large", revision=args.model_dir.name, context=args.context,
                  n_alpha=args.n_alpha, max_relative_endpoint_error=endpoint_error, prefix_error=prefix_error,
                  seconds=round(time.time() - start), torch=torch.__version__)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, index=index, D=torch.cat(D).float().numpy(), cosine=cosine.numpy(),
                        wte=wte.numpy(), js=js.numpy(), record=json.dumps(record))
    print(json.dumps(record))


if __name__ == "__main__":
    main()
