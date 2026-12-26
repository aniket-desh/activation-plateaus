"""Interpolate between the residual streams of two prompts that differ in their last word.

For prompts A and B, take the last-token residual stream after block 0 (h_A, h_B),
patch h_0(alpha) between them back in, run the remaining blocks, and record at every depth

    D_L(alpha) = |h_L(alpha) - h_L(0)| / (|h_L(alpha) - h_L(0)| + |h_L(alpha) - h_L(1)|).

L counts blocks after the patch, so L = 0 is the patched activation itself.
The setup follows Shinkle & Heimersheim (2025), using unmodified Hugging Face weights and no BOS token.
"""
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

MODEL = "openai-community/gpt2-large"
REVISION = "32b71b12589c2f8d625668d2335a01cac3249519"
PATCH_BLOCK = 0

# (context, last word of A, last word of B): one unrelated and one similar word per context.
PAIRS = [
    ("The house was", " big", " in"),
    ("The house was", " big", " large"),
    ("My favorite animal is the", " dog", " of"),
    ("My favorite animal is the", " dog", " cat"),
    ("He drove to work in his", " car", " was"),
    ("He drove to work in his", " car", " truck"),
]


def slerp(a, b, alpha):
    """Rotate at constant angular speed from a to b while the norm changes linearly."""
    a, b, alpha = a.double(), b.double(), alpha.double()[:, None]
    r_a, r_b = a.norm(), b.norm()
    a_hat, b_hat = a / r_a, b / r_b
    theta = torch.arccos((a_hat @ b_hat).clamp(-1, 1))
    direction = (torch.sin((1 - alpha) * theta) * a_hat + torch.sin(alpha * theta) * b_hat) / torch.sin(theta)
    return ((1 - alpha) * r_a + alpha * r_b) * direction


def lerp(a, b, alpha):
    alpha = alpha.double()[:, None]
    return (1 - alpha) * a.double() + alpha * b.double()


@torch.no_grad()
def last_token_stream(model, ids, patch=None):
    """Last-token output of blocks PATCH_BLOCK, ..., n-1 (before the final LayerNorm): [depth, batch, d].

    If given, `patch` [batch, d] replaces the last-token output of PATCH_BLOCK.
    """
    stream = []

    def hook(module, args, output):
        h = output[0] if isinstance(output, tuple) else output
        if patch is not None and not stream:
            h = h.clone()
            h[:, -1] = patch.to(h)
        stream.append(h[:, -1].clone())
        return (h, *output[1:]) if isinstance(output, tuple) else h

    handles = [block.register_forward_hook(hook) for block in model.transformer.h[PATCH_BLOCK:]]
    try:
        model.transformer(ids, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    return torch.stack(stream)


def relative_distance(h):
    """D_L(alpha) for h [depth, alpha, d]."""
    h = h.double()
    to_a = (h - h[:, :1]).norm(dim=-1)
    to_b = (h - h[:, -1:]).norm(dim=-1)
    return to_a / (to_a + to_b)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=MODEL, help="Hub id, or a local copy of REVISION")
    parser.add_argument("--interp", choices=["slerp", "linear"], default="slerp")
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    parser.add_argument("--n-alpha", type=int, default=65)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "results")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    revision = REVISION if args.model == MODEL else None
    tokenizer = GPT2TokenizerFast.from_pretrained(args.model, revision=revision)
    model = GPT2LMHeadModel.from_pretrained(args.model, revision=revision, dtype=getattr(torch, args.dtype))
    model = model.to(device).eval()

    alpha = torch.linspace(0, 1, args.n_alpha, dtype=torch.float64, device=device)
    interpolate = {"slerp": slerp, "linear": lerp}[args.interp]

    start = time.time()
    curves, token_ids, endpoint_error = [], [], 0.0
    for context, word_a, word_b in PAIRS:
        ids = tokenizer([context + word_a, context + word_b], return_tensors="pt").input_ids.to(device)
        assert (ids[0, :-1] == ids[1, :-1]).all() and ids[0, -1] != ids[1, -1]

        clean = last_token_stream(model, ids)
        patch = interpolate(clean[0, 0], clean[0, 1], alpha)
        h = last_token_stream(model, ids[:1].expand(len(alpha), -1), patch)

        # Patching in an endpoint must reproduce the ordinary run of that prompt at every depth.
        assert h.isfinite().all()
        ends = h[:, [0, -1]]
        endpoint_error = max(endpoint_error, ((ends - clean).norm(dim=-1) / clean.norm(dim=-1)).max().item())
        curves.append(relative_distance(h).cpu().numpy())
        token_ids.append(ids.tolist())
    seconds = time.time() - start

    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / f"{args.interp}.npz", alpha=alpha.cpu().numpy(), D=np.stack(curves))
    record = dict(
        model=MODEL, revision=REVISION, patch_block=PATCH_BLOCK, interp=args.interp, dtype=args.dtype,
        n_alpha=args.n_alpha, pairs=PAIRS, token_ids=token_ids, max_relative_endpoint_error=endpoint_error,
        seconds=round(seconds, 1), device=torch.cuda.get_device_name() if device == "cuda" else "cpu",
        versions=dict(python=platform.python_version(), torch=torch.__version__,
                      transformers=transformers.__version__, numpy=np.__version__),
    )
    (args.out / f"{args.interp}.json").write_text(json.dumps(record, indent=1) + "\n")
    print(f"{args.interp} {args.dtype}: {seconds:.1f}s on {device}, max relative endpoint error {endpoint_error:.1e}")


if __name__ == "__main__":
    main()
