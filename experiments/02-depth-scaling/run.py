"""Measure how a residual-stream interpolation sharpens with depth, using exact directional derivatives.

For each prompt pair, h_0(alpha) runs between the last-token residual streams of A and B after a chosen block (block 0
by default). The later blocks give h_L(alpha), with L = 0 at the patch, all before the final LayerNorm. Only the last token
changes and attention is causal, so the prefix keys and values are fixed and h_L is a function of h_0 alone.

Saved per pair, depth and alpha:
    speed  |d h_L / d alpha|, from one forward-mode pass (torch.func.jvp) through all blocks
    chord  |h_L(alpha_{i+1}) - h_L(alpha_i)|, a derivative-free check on the speed
    D      relative endpoint distance |h_L - h_L(0)| / (|h_L - h_L(0)| + |h_L - h_L(1)|)
The last depth index is the state after the final LayerNorm, kept apart from the block count.
"""
import argparse
import json
import math
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

HERE = Path(__file__).parent
MODELS = {  # name: (Hub revision, attention heads)
    "gpt2": ("607a30d783dfa663caf39e06633721c8d4cfcd7e", 12),
    "gpt2-large": ("32b71b12589c2f8d625668d2335a01cac3249519", 20),
}


def layer_norm(w, name, x):
    c = x - x.mean(-1, keepdim=True)
    return c / torch.sqrt((c * c).mean(-1, keepdim=True) + 1e-5) * w[name + ".weight"] + w[name + ".bias"]


def affine(w, name, x):
    return x @ w[name + ".weight"] + w[name + ".bias"]  # GPT-2 stores weights as [in, out]


def qkv(w, l, h, heads):
    """Queries, keys and values [heads, tokens, d_head] for residual streams h [tokens, d]."""
    x = affine(w, f"h.{l}.attn.c_attn", layer_norm(w, f"h.{l}.ln_1", h))
    return (t.unflatten(-1, (heads, -1)).transpose(0, 1) for t in x.chunk(3, -1))


def attn_out(w, l, h, mixed):
    return h + affine(w, f"h.{l}.attn.c_proj", mixed.transpose(0, 1).flatten(1))


def add_mlp(w, l, h):
    u = affine(w, f"h.{l}.mlp.c_fc", layer_norm(w, f"h.{l}.ln_2", h))
    gelu = 0.5 * u * (1 + torch.tanh(math.sqrt(2 / math.pi) * (u + 0.044715 * u**3)))
    return h + affine(w, f"h.{l}.mlp.c_proj", gelu)


def run_prompt(w, ids, heads, n_blocks):
    """Ordinary forward pass. Returns the last-token stream after each block and the prefix keys and values."""
    h = w["wte.weight"][ids] + w["wpe.weight"][: len(ids)]
    future = torch.ones(len(ids), len(ids), dtype=torch.bool, device=h.device).triu(1)
    stream, prefix = [], []
    for l in range(n_blocks):
        q, k, v = qkv(w, l, h, heads)
        scores = (q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])).masked_fill(future, -torch.inf)
        h = add_mlp(w, l, attn_out(w, l, h, scores.softmax(-1) @ v))
        stream.append(h[-1])
        prefix.append((k[:, :-1], v[:, :-1]))
    return torch.stack(stream), prefix


def propagate(w, h, prefix, heads, n_blocks, patch_block=0):
    """Run last-token states h [alpha, d], given after patch_block, through the later blocks.

    Returns [depth, alpha, d] for the patch and every later block, then the final LayerNorm output.
    """
    stream = [h]
    for l in range(patch_block + 1, n_blocks):
        k_pre, v_pre = prefix[l]
        q, k, v = qkv(w, l, h, heads)  # each alpha is an independent last token, not a sequence
        scale = math.sqrt(q.shape[-1])
        scores = torch.cat([q @ k_pre.transpose(-1, -2), (q * k).sum(-1, keepdim=True)], -1) / scale
        p = scores.softmax(-1)
        h = add_mlp(w, l, attn_out(w, l, h, p[..., :-1] @ v_pre + p[..., -1:] * v))
        stream.append(h)
    return torch.stack(stream + [layer_norm(w, "ln_f", h)])


def interpolate(a, b, alpha, method):
    """h_0(alpha) and its exact derivative, in float64."""
    a, b, alpha = a.double(), b.double(), alpha[:, None]
    if method == "linear":
        return (1 - alpha) * a + alpha * b, (b - a).expand(len(alpha), -1)
    r_a, r_b = a.norm(), b.norm()
    a_hat, b_hat = a / r_a, b / r_b
    theta = torch.arccos((a_hat @ b_hat).clamp(-1, 1))
    assert theta > 1e-3, "endpoints are nearly parallel"
    u = (b_hat - torch.cos(theta) * a_hat) / torch.sin(theta)
    d = torch.cos(alpha * theta) * a_hat + torch.sin(alpha * theta) * u
    d_prime = theta * (-torch.sin(alpha * theta) * a_hat + torch.cos(alpha * theta) * u)
    r = (1 - alpha) * r_a + alpha * r_b
    return r * d, (r_b - r_a) * d + r * d_prime


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, default="gpt2-large")
    parser.add_argument("--weights", type=Path, help="local model.safetensors, instead of downloading")
    parser.add_argument("--interp", choices=["slerp", "linear"], default="slerp")
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    parser.add_argument("--n-alpha", type=int, default=257)
    parser.add_argument("--n-pairs", type=int, default=128)
    parser.add_argument("--patch-block", type=int, default=0, help="interpolate after this block (0-indexed)")
    parser.add_argument("--out", type=Path, required=True, help="output .npz")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = getattr(torch, args.dtype)
    revision, heads = MODELS[args.model]
    weights = args.weights or hf_hub_download(f"openai-community/{args.model}", "model.safetensors", revision=revision)
    w = {name.removeprefix("transformer."): t.to(device, dtype) for name, t in load_file(weights).items()}
    n_blocks = 1 + max(int(name.split(".")[1]) for name in w if name.startswith("h."))

    pairs = json.loads((HERE / "pairs.json").read_text())[: args.n_pairs]
    alpha = torch.linspace(0, 1, args.n_alpha, dtype=torch.float64, device=device)

    start = time.time()
    speed, chord, D, endpoint_error = [], [], [], []
    for i, pair in enumerate(pairs):
        with torch.no_grad():
            stream_a, prefix = run_prompt(w, torch.tensor(pair["ids_a"], device=device), heads, n_blocks)
            stream_b, _ = run_prompt(w, torch.tensor(pair["ids_b"], device=device), heads, n_blocks)
            stream_a, stream_b = stream_a[args.patch_block :], stream_b[args.patch_block :]
            h_0, v_0 = interpolate(stream_a[0], stream_b[0], alpha, args.interp)
            h, v = torch.func.jvp(lambda x: propagate(w, x, prefix, heads, n_blocks, args.patch_block),
                                  (h_0.to(dtype),), (v_0.to(dtype),))
        h, v = h.double(), v.double()
        assert h.isfinite().all() and v.isfinite().all(), f"non-finite values in pair {i}"

        # Patching in an endpoint must reproduce the ordinary run of that prompt after every block.
        ends = torch.stack([stream_a, stream_b], 1).double()
        endpoint_error.append(((h[:-1, [0, -1]] - ends).norm(dim=-1) / ends.norm(dim=-1)).max().item())

        to_a, to_b = (h - h[:, :1]).norm(dim=-1), (h - h[:, -1:]).norm(dim=-1)
        speed.append(v.norm(dim=-1).cpu().numpy())
        chord.append((h[:, 1:] - h[:, :-1]).norm(dim=-1).cpu().numpy())
        D.append((to_a / (to_a + to_b)).cpu().numpy())
        if "ORCH_PROGRESS" in os.environ:
            Path(os.environ["ORCH_PROGRESS"]).write_text(f"{i + 1} of {len(pairs)} pairs\n")
    seconds = time.time() - start

    record = dict(
        model=f"openai-community/{args.model}", revision=revision, patched_after_block=args.patch_block, n_blocks=n_blocks,
        interp=args.interp, dtype=args.dtype, n_alpha=args.n_alpha, n_pairs=len(pairs),
        max_relative_endpoint_error=max(endpoint_error), seconds=round(seconds, 1),
        device=torch.cuda.get_device_name() if device == "cuda" else "cpu",
        versions=dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, alpha=alpha.cpu().numpy(), speed=np.stack(speed), chord=np.stack(chord),
                        D=np.stack(D).astype(np.float32), record=json.dumps(record))
    print(json.dumps(record))


if __name__ == "__main__":
    main()
