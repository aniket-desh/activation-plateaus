"""Plateau width against human similarity, and how well each measure matches the ratings: plot.py results/NAME"""
import csv
import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

source = sys.argv[1]
rows = list(csv.DictReader(open(f"{source}.csv")))
stats = json.loads(Path(f"{source}.json").read_text())["statistics"]
MEASURES = [("token_embedding", "token embedding"), ("width", "plateau width"),
            ("stream_at_last_block", "last-block activation"), ("word2vec", "word2vec"),
            ("stream_at_patch", "first-block activation"), ("next_token", "next-token prediction")]
BLUE, GRAY = "#2a78d6", "0.45"

mpl.rcParams.update({
    "font.size": 8, "axes.linewidth": 0.6, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
})
fig, (left, right) = plt.subplots(1, 2, figsize=(5.5, 2.3), layout="constrained", width_ratios=[1, 0.9])
left.scatter([float(r["simlex"]) for r in rows], [float(r["width"]) for r in rows], s=6, color=BLUE, alpha=0.45, lw=0)
left.set(xlim=(0, 10), ylim=(0, 0.85), xticks=[0, 5, 10], yticks=[0, 0.4, 0.8],
         xlabel="human similarity", ylabel="transition width")

order = sorted(MEASURES, key=lambda m: stats[f"{m[0]} ~ rating"]["value"])
for y, (name, _) in enumerate(order):
    s = stats[f"{name} ~ rating"]
    color = BLUE if name == "width" else GRAY
    right.plot(s["ci"], [y, y], color=color, lw=1.2)
    right.plot(s["value"], y, "o", color=color, ms=4)
right.set(xlim=(0, 0.7), yticks=range(len(order)), xticks=[0, 0.3, 0.6], xlabel="correlation with ratings")
right.set_yticklabels([label for _, label in order])
right.spines["left"].set_visible(False)
right.tick_params(axis="y", length=0)

out = Path(source).parent.parent / "figures"
out.mkdir(exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(out / f"{Path(source).name}.{ext}", dpi=300)
