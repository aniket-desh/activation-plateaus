"""Plot transition width against depth with the three laws fitted to the early depths: plot.py results/NAME.json"""
import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from analyze import fit, predictor

LAWS = {"exponential": ("exponential", "#2a78d6"), "power": ("power law", "#eb6834"),
        "inverse_sqrt": (r"$L^{-1/2}$", "#1baf7a"), "shifted_power": ("shifted power law", "#4a3aa7")}

source = Path(sys.argv[1])
s = json.loads(source.read_text())
W, ci = np.array(s["geomean_width"])[1:], np.array(s["geomean_width_ci"])[1:]
L = np.arange(1, len(W) + 1)
split = s["extrapolation"]["fit_depths"][1]

mpl.rcParams.update({
    "font.size": 8, "axes.linewidth": 0.6, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "ytick.minor.size": 0, "xtick.minor.size": 0,
})
fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.4), sharey=True, layout="constrained")
for ax in axes:
    for law, (label, color) in LAWS.items():
        if law == "shifted_power":
            shape = -s["extrapolation_secondary"][law]["beta"] * np.log(L + s["extrapolation_secondary"][law]["L0"])
            curve = np.exp(shape + (np.log(W) - shape)[:split].mean())
        else:
            a, b = fit(law, L[:split], np.log(W[None, :split]))
            curve = np.exp(a + b * predictor(law, L))
        ax.plot(L[:split], curve[:split], color=color, lw=1.4, label=label)
        ax.plot(L[split - 1:], curve[split - 1:], color=color, lw=1.4, ls=(0, (3, 1.5)))
    for part, face in ((L <= split, "0.15"), (L > split, "white")):
        ax.errorbar(L[part], W[part], yerr=np.abs(ci[part].T - W[part]), fmt="o", ms=3.2, mew=0.8, mfc=face,
                    mec="0.15", ecolor="0.15", elinewidth=0.7, zorder=3)
    ax.set_yscale("log")
    ax.set_xlabel("blocks after patch")
axes[1].set_xscale("log")
low = min(ci.min(), 0.9 * W.min())
yticks = [t for t in (0.05, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8) if t > 0.8 * low]
axes[0].set_yticks(yticks, [f"{t:g}" for t in yticks])
axes[0].set_ylim(0.75 * low, 1.0)
xticks = [t for t in (1, 2, 5, 10, 20, 35) if t <= L[-1]]
axes[1].set_xticks(xticks, xticks)
axes[0].set_ylabel("transition width")
axes[0].legend(frameon=False, handlelength=1.5, loc="lower left", fontsize=7, labelspacing=0.3)

out = source.parent.parent / "figures"
out.mkdir(exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(out / f"{source.stem}.{ext}", dpi=300)
