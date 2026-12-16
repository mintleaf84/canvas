"""Compare nonoverlapping 5 ps means without altering the fit window."""

import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plot import COLORS


def draw(root):
    """Center each marker on its corresponding five-picosecond interval."""
    rows = json.loads((root / "summary.json").read_text())["branches"]
    time = np.arange(2.5, 100, 5)
    fig, ax = plt.subplots(figsize=(6.6, 3.6), layout="constrained")
    ax.axvspan(50, 100, color="#eef2f6", zorder=-2)
    ax.axvline(75, color="#a5b3c0", lw=.85, ls="--")
    for (target, color), symbol in zip(COLORS.items(), "os^"):
        data = rows[str(target)]["blocks_5ps_K"]
        ax.plot(time, data, color=color, marker=symbol, lw=1.4, ms=4.5,
                label=f"{target} K")
    ax.set(xlim=(0, 100), xticks=np.arange(0, 101, 10),
           xlabel="Time after NPH release (ps)", ylabel="5 ps mean temperature (K)")
    ax.grid(axis="y", color="#d0d7de", lw=.5)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncol=3, frameon=False)
    fig.savefig(root / "temperature_5ps.pdf")
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False})
    draw(Path(sys.argv[1]))
