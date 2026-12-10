"""Small plotting helpers shared by the notebook, so every chart uses the same colours and layout."""
import matplotlib.pyplot as plt
import numpy as np

from rehab26.poses import SOURCE_LABEL

COLOR = {"mediapipe": "#257de0", "instanthmr": "#f47230", "mocap": "#00b894"}
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"


def style():
    plt.rcParams.update({
        "figure.dpi": 110, "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
        "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "legend.frameon": False,
    })


def dots(ax, summary, by, order=None, labels=None, sources=("mediapipe", "instanthmr"), xlabel="", title=""):
    """One row per level of `by`; a dot per pose model at the mean across people, with a bar of one
    standard deviation across people. `summary` comes from rehab26.accuracy.by_person."""
    levels = list(order) if order is not None else list(dict.fromkeys(summary[by]))
    y = np.arange(len(levels))[::-1]
    offset = np.linspace(0.14, -0.14, len(sources)) if len(sources) > 1 else [0]
    for source, dy in zip(sources, offset):
        s = summary[summary["source"] == source].set_index(by).reindex(levels)
        ax.errorbar(s["mean"], y + dy, xerr=s["std"], fmt="o", ms=7, lw=2, color=COLOR[source],
                    mec="white", mew=1.5, label=SOURCE_LABEL[source])
    ax.set_yticks(y, [labels.get(v, v) if labels else v for v in levels])
    ax.set_ylim(-0.6, len(levels) - 0.4)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(left=0)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    return ax


def legend_above(fig, ax, ncol=3):
    handles, names = ax.get_legend_handles_labels()
    fig.legend(handles, names, loc="upper left", bbox_to_anchor=(0.01, 1.0), ncol=ncol, handletextpad=0.3)
