"""Write figures/{math,animals,same-last-word,matched}.{pdf,png} from results/."""
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap

from analyze import load, nouns, table

HERE = Path(__file__).parent
DEPTHS = [0, 1, 3, 6, 12, 24, 35]  # blocks after the patch; 35 is the last block

mpl.rcParams.update({
    "font.size": 8, "axes.titlesize": 7.5, "axes.linewidth": 0.6, "pdf.fonttype": 42,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False,
})


def save(fig, name):
    (HERE / "figures").mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"figures/{name}.{ext}", dpi=300)


def curves(name, shared_title=False):
    """One panel per prompt pair, three to a row. The title is the shared text, the label the words that change."""
    data = np.load(HERE / f"results/{name}.npz")
    prompts = json.loads((HERE / f"results/{name}.json").read_text())["prompts"]
    colors = mpl.colormaps["Blues"](np.linspace(0.3, 1.0, len(DEPTHS)))
    n_rows = len(prompts) // 3
    fig, axes = plt.subplots(n_rows, 3, figsize=(5.5, 0.5 + 1.4 * n_rows), sharex=True, sharey=True, layout="constrained")
    for i, (a, b) in enumerate(prompts):
        ax, words = axes.flat[i], list(zip(a.split(), b.split()))
        for depth, color in zip(DEPTHS, colors):
            ax.plot(data["alpha"], data["D"][i, depth], color=color, lw=1.3, clip_on=False)
        changed = next(pair for pair in words if pair[0] != pair[1])
        arrow = " → " if len("".join(changed)) < 12 else " →\n"  # wrap long labels, which would run into the curves
        ax.text(0.04, 0.97, arrow.join(changed), transform=ax.transAxes, va="top")
        if i < 3 and (not shared_title or i == 1):
            ax.set_title(" ".join(x if x == y else "…" for x, y in words), color="0.35")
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
    save(fig, name)


def matched():
    """Final width of the same word pair in two kinds of context; on the diagonal the context makes no difference."""
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 2.1), layout="constrained")
    for ax, name in zip(axes, ("numbers", "capitals")):
        rows, width, *_ = load(name)
        W = table(rows, width)[2]
        true = table(rows, rows[:, 3] == "true")[2]
        W = W - W.mean(0) + W.mean()  # remove differences between contexts that are common to all pairs
        keep = true.any(1)
        mean = lambda mask: (W * mask).sum(1)[keep] / mask.sum(1)[keep]
        ax.scatter(mean(~true), mean(true), s=12, color="#257de0", edgecolor="white", linewidth=0.4)
        ax.set(xlabel="width, neither true", ylabel="width, one true", title=name)
    _, _, W, _, _, kind = nouns()
    groups = {"animal": ["mammal", "animal"], "object": ["rare object"], "abstract": ["rare abstract"]}
    for (label, kinds), color in zip(groups.items(), ("#257de0", "#f47230", "#00b894")):
        keep = np.isin(kind, kinds)
        axes[2].scatter(W[keep, 1], W[keep, 0], s=12, color=color, edgecolor="white", linewidth=0.4, label=f"→ {label}")
    axes[2].set(xlabel="width, neutral context", ylabel="width, animal context", title="nouns")
    axes[2].legend(frameon=False, fontsize=6.5, handletextpad=0, borderpad=0, labelspacing=0.2,
                   borderaxespad=0.1, loc="lower right")
    for ax in axes:
        low, high = min(ax.get_xlim()[0], ax.get_ylim()[0]), max(ax.get_xlim()[1], ax.get_ylim()[1])
        ax.plot([low, high], [low, high], color="0.75", lw=0.8, zorder=0)
        ticks = [0.3, 0.5, 0.7] if low < 0.4 else [0.6, 0.7]
        ax.set(xlim=(low, high), ylim=(low, high), xticks=ticks, yticks=ticks, aspect="equal")
        ax.title.set_color("0.35")
    save(fig, "matched")


curves("math")
curves("animals", shared_title=True)
curves("same-last-word")
matched()
