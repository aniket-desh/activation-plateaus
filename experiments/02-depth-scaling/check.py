"""Gates on a primary run: check.py PRIMARY.npz OTHER.npz ...   (exits non-zero if any gate fails)

Each other run (finer grid, float64) must give the same path-length widths on the pairs it shares with the primary,
and every run must reproduce the ordinary forward pass at both endpoints.
"""
import json
import sys

import numpy as np

from analyze import path_width


def width(run):
    speed = run["speed"].astype(np.float64)
    return path_width(speed[..., 1:] + speed[..., :-1])[:, 1:-1]  # L >= 1, before the final LayerNorm


failed = False
primary = np.load(sys.argv[1])
W = width(primary)
for path in sys.argv[1:]:
    run = np.load(path)
    error = json.loads(str(run["record"]))["max_relative_endpoint_error"]
    V = width(run)
    n = min(len(V), len(W))
    diff = np.abs(V[:n] - W[:n])
    late = np.abs(np.log(V[:n] / W[:n]))[:, W.shape[1] // 2 + W.shape[1] % 2:]  # the held-out depths
    ok = (error <= 1e-5 and np.median(diff) <= 1e-3 and np.percentile(diff, 95) <= 5e-3
          and np.median(late) <= 0.01 and np.percentile(late, 95) <= 0.05)
    failed |= not ok
    print(f"{'ok  ' if ok else 'FAIL'} {path}: {n} pairs, endpoint error {error:.1e}; "
          f"|dW| median {np.median(diff):.1e}, 95% {np.percentile(diff, 95):.1e}, max {diff.max():.1e}; "
          f"late |dlogW| median {np.median(late):.1e}, 95% {np.percentile(late, 95):.1e}, max {late.max():.1e}")
sys.exit(failed)
