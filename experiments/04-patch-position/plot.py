"""Width against distance from the patch and against position in the model: plot.py results/NAME.json"""
import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator, NullLocator

source = Path(sys.argv[1])
s = json.loads(source.read_text())
patches = sorted(map(int, s["geomean_width"]))

mpl.rcParams.update({
    "font.size": 8, "axes.linewidth": 0.6, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "ytick.minor.size": 0,
})
colors = mpl.colormaps["Blues"](np.linspace(1.0, 0.35, len(patches)))
fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.4), sharey=True, layout="constrained")
for p, color in zip(patches, colors):
    W, ci = np.array(s["geomean_width"][str(p)]), np.array(s["geomean_width_ci"][str(p)])
    distance = np.arange(len(W))
    for ax, x in zip(axes, (distance, distance + p + 1)):
        ax.fill_between(x, ci[:, 0], ci[:, 1], color=color, alpha=0.2, lw=0)
        ax.plot(x, W, color=color, lw=1.4, label=p + 1)
for ax, label in zip(axes, ("blocks after patch", "block")):
    ax.set_yscale("log")
    ax.yaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
    ax.set_xlabel(label)
yticks = [t for t in (0.05, 0.1, 0.2, 0.4, 0.6, 0.8) if t > 0.8 * min(map(min, s["geomean_width"].values()))]
axes[0].set_yticks(yticks, [f"{t:g}" for t in yticks])
axes[0].set_ylabel("transition width")
fig.legend(*axes[0].get_legend_handles_labels(), title="patch after\nblock", loc="outside right center", frameon=False,
           handlelength=1.2, title_fontsize=8)

out = source.parent.parent / "figures"
out.mkdir(exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(out / f"{source.stem}.{ext}", dpi=300)
