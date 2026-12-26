"""Plot D_L(alpha) for every prompt pair from results/slerp.npz; writes figures/interpolation.{pdf,png}."""
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap

HERE = Path(__file__).parent
DEPTHS = [0, 1, 3, 6, 12, 24, 35]  # blocks after the patch; 35 is the last block

data = np.load(HERE / "results/slerp.npz")
pairs = json.loads((HERE / "results/slerp.json").read_text())["pairs"]
alpha, D = data["alpha"], data["D"]  # D: [pair, depth, alpha]

mpl.rcParams.update({
    "font.size": 8, "axes.titlesize": 7.5, "axes.linewidth": 0.6, "pdf.fonttype": 42,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False,
})
colors = mpl.colormaps["Blues"](np.linspace(0.3, 1.0, len(DEPTHS)))

# Columns are contexts; the top row swaps in an unrelated word, the bottom row a similar one.
fig, axes = plt.subplots(2, 3, figsize=(5.5, 3.3), sharex=True, sharey=True, layout="constrained")
for i, (context, word_a, word_b) in enumerate(pairs):
    ax = axes[i % 2, i // 2]
    for depth, color in zip(DEPTHS, colors):
        ax.plot(alpha, D[i, depth], color=color, lw=1.3, clip_on=False)
    ax.text(0.04, 0.97, f"{word_a.strip()} → {word_b.strip()}", transform=ax.transAxes, va="top")
    if i % 2 == 0:
        ax.set_title(f"{context} …", color="0.35")
    ax.set(xlim=(0, 1), ylim=(0, 1), xticks=[0, 0.5, 1], yticks=[0, 0.5, 1])
    ax.set_xticklabels(["0", "0.5", "1"])
    ax.set_yticklabels(["0", "0.5", "1"])
fig.supxlabel(r"interpolation $\alpha$", fontsize=8)
fig.supylabel("relative distance", fontsize=8)

scale = mpl.cm.ScalarMappable(BoundaryNorm(np.arange(len(DEPTHS) + 1) - 0.5, len(DEPTHS)), ListedColormap(colors))
bar = fig.colorbar(scale, ax=axes, ticks=range(len(DEPTHS)), aspect=30, pad=0.02)
bar.ax.set_yticklabels(DEPTHS)
bar.minorticks_off()
bar.ax.tick_params(length=0)
bar.outline.set_visible(False)
bar.set_label("blocks after patch")

(HERE / "figures").mkdir(exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(HERE / f"figures/interpolation.{ext}", dpi=300)
