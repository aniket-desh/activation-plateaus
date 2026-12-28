"""Gates: check.py RUN.npz ...   (exits non-zero if any fails)

Endpoint error; widths on the full alpha grid against every second point; and, for GPT-2 Large patched after block 0,
widths against the committed ones from experiment 02.
"""
import json
import sys
from pathlib import Path

import numpy as np

from analyze import log_width

KNOWN = Path(__file__).parent.parent / "02-depth-scaling/results/gpt2-large-slerp-path-widths.npz"


def agree(a, b):
    """Median, 95th percentile and maximum of |a - b|, and whether they are within tolerance."""
    diff = np.abs(a - b)
    values = np.median(diff), np.percentile(diff, 95), diff.max()
    return values[0] <= 0.01 and values[1] <= 0.05, "median {:.1e}, 95% {:.1e}, max {:.1e}".format(*values)


failed = False
for path in sys.argv[1:]:
    run = np.load(path)
    record = json.loads(str(run["record"]))
    fine, coarse = (log_width(run, "path", stride)[:, 1:] for stride in (1, 2))
    grid_ok, grid = agree(coarse, fine)
    known_ok, known = True, ""
    if record["model"].endswith("gpt2-large") and record["patched_after_block"] == 0:
        known_ok, known = agree(fine, np.log(np.load(KNOWN)["path"][:, 1:-1]))
        known = f"; against experiment 02: {known}"
    ok = record["max_relative_endpoint_error"] <= 1e-5 and grid_ok and known_ok
    failed |= not ok
    print(f"{'ok  ' if ok else 'FAIL'} patch after block {record['patched_after_block']}, {len(fine)} pairs: endpoint error "
          f"{record['max_relative_endpoint_error']:.1e}; |dlogW| full against half grid: {grid}{known}")
sys.exit(failed)
