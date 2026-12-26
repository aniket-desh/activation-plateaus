"""Check run.py on GPT-2 Large: forward pass against Hugging Face, exact derivatives against central differences."""
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import GPT2LMHeadModel

from run import HERE, interpolate, propagate, run_prompt

model_dir = Path(sys.argv[1])  # local copy of openai-community/gpt2-large
HEADS, BLOCKS = 20, 36
pairs = json.loads((HERE / "pairs.json").read_text())
w = {k.removeprefix("transformer."): v for k, v in load_file(model_dir / "model.safetensors").items()}
hf = GPT2LMHeadModel.from_pretrained(model_dir, dtype=torch.float32).eval()


def relative_error(x, y):
    return ((x - y).norm(dim=-1) / y.norm(dim=-1)).max().item()


with torch.no_grad():
    outputs = []
    for block in hf.transformer.h:
        block.register_forward_hook(lambda m, a, o: outputs.append((o[0] if isinstance(o, tuple) else o)[0, -1]))
    for i in (0, 60, 127):
        outputs.clear()
        hf.transformer(torch.tensor([pairs[i]["ids_a"]]), use_cache=False)
        stream, _ = run_prompt(w, torch.tensor(pairs[i]["ids_a"]), HEADS, BLOCKS)
        print(f"pair {i}: forward vs Hugging Face {relative_error(stream, torch.stack(outputs)):.1e}")

    w = {k: v.double() for k, v in w.items()}
    alpha = torch.tensor([0.1, 0.35, 0.45, 0.5, 0.55, 0.8], dtype=torch.float64)
    for i in (0, 60):
        a, prefix = run_prompt(w, torch.tensor(pairs[i]["ids_a"]), HEADS, BLOCKS)
        b, _ = run_prompt(w, torch.tensor(pairs[i]["ids_b"]), HEADS, BLOCKS)
        curve = lambda t: propagate(w, interpolate(a[0], b[0], t, "slerp")[0], prefix, HEADS, BLOCKS)
        exact = torch.func.jvp(lambda h: propagate(w, h, prefix, HEADS, BLOCKS), *(
            (x,) for x in interpolate(a[0], b[0], alpha, "slerp")))[1]
        for step in (1e-3, 1e-5, 1e-7):
            central = (curve(alpha + step) - curve(alpha - step)) / (2 * step)
            print(f"pair {i}: derivative vs central difference, step {step:g}: {relative_error(central, exact):.1e}")
