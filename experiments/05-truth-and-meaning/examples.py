"""Curves like experiment 01 for arithmetic, a semantic ladder, and prompts whose last word is the same.

As in experiment 01, but the interpolation covers every position from the first differing token onward, not only the last
token. When only the last word differs the two are the same thing. When an earlier word differs ("The river bank" and "The
savings bank"), this is what makes alpha = 1 reproduce prompt B; each position gets its own slerp. D_L is read at the last token.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "01_interpolation"))
from run import MODEL, REVISION, relative_distance, slerp  # noqa: E402

ANIMAL = "My favorite animal is the"
FIGURES = {  # figure: [(prompt A, prompt B)], in reading order
    "math": [(f"Two plus {n} equals four", f"Two plus {n} equals {word}")
             for word in ("five", "nine", "dog") for n in ("two", "three", "seven")],
    "animals": [(f"{ANIMAL} dog", f"{ANIMAL} {word}") for word in ("cat", "whale", "spider", "table", "democracy", "of")],
    "same-last-word": [
        ("The river bank", "The savings bank"),
        ("Two plus two equals four", "Two plus three equals four"),
        ("The capital of France is Paris", "The capital of Italy is Paris"),
        ("The river bank", "The lake bank"),
        ("Two plus five equals four", "Two plus three equals four"),
        ("The capital of Spain is Paris", "The capital of Italy is Paris"),
    ],
    # Not plotted: is river -> savings sharp at "bank" because bank is ambiguous, or for any last word?
    "bank-control": [(f"The river {last}", f"The {word} {last}")
                     for last in ("bank", "report", "office", "project", "plan") for word in ("savings", "lake")],
}


@torch.no_grad()
def streams(model, ids, start, patch=None):
    """Outputs of every block at positions start, ..., last: [depth, batch, position, d]. `patch` replaces block 0's."""
    out = []

    def hook(module, args, output):
        h = output[0] if isinstance(output, tuple) else output
        if patch is not None and not out:
            h = h.clone()
            h[:, start:] = patch.to(h)
        out.append(h[:, start:].clone())
        return (h, *output[1:]) if isinstance(output, tuple) else h

    handles = [block.register_forward_hook(hook) for block in model.transformer.h]
    try:
        model.transformer(ids, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    return torch.stack(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("figure", choices=FIGURES)
    parser.add_argument("--model", default=MODEL, help="Hub id, or a local copy of REVISION")
    parser.add_argument("--n-alpha", type=int, default=65)
    args = parser.parse_args()

    revision = REVISION if args.model == MODEL else None
    tokenizer = GPT2TokenizerFast.from_pretrained(args.model, revision=revision)
    model = GPT2LMHeadModel.from_pretrained(args.model, revision=revision, dtype=torch.float32).eval()
    alpha = torch.linspace(0, 1, args.n_alpha, dtype=torch.float64)

    curves, angle, endpoint_error = [], [], 0.0
    for prompts in FIGURES[args.figure]:
        ids = tokenizer(list(prompts), return_tensors="pt").input_ids  # fails if the lengths differ
        start = int((ids[0] != ids[1]).nonzero()[0])
        clean = streams(model, ids, start)
        patch = torch.stack([slerp(a, b, alpha) for a, b in zip(clean[0, 0], clean[0, 1])], 1)
        h = streams(model, ids[:1].expand(len(alpha), -1), start, patch)[:, :, -1]
        clean = clean[:, :, -1]
        assert h.isfinite().all()
        # Patching in an endpoint must reproduce the ordinary run of that prompt at every depth.
        endpoint_error = max(endpoint_error, ((h[:, [0, -1]] - clean).norm(dim=-1) / clean.norm(dim=-1)).max().item())
        curves.append(relative_distance(h).numpy())
        angle.append(torch.rad2deg(torch.arccos(torch.cosine_similarity(*clean[0].double(), dim=0))).item())

    (HERE / "results").mkdir(exist_ok=True)
    np.savez_compressed(HERE / f"results/{args.figure}.npz", alpha=alpha.numpy(), D=np.stack(curves), angle=angle)
    record = dict(model=MODEL, revision=REVISION, prompts=FIGURES[args.figure], n_alpha=args.n_alpha,
                  last_token_angle_at_patch_deg=angle, max_relative_endpoint_error=endpoint_error)
    (HERE / f"results/{args.figure}.json").write_text(json.dumps(record, indent=1) + "\n")
    print(args.figure, f"max relative endpoint error {endpoint_error:.1e}")


if __name__ == "__main__":
    main()
