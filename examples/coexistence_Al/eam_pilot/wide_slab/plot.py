"""Draw separate vector plots using only the common NPH prefix."""

import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

COLORS = {900: "#1461a0", 930: "#00806b", 960: "#b8411b"}


def draw(root, quantity, ylabel):
    """Show release states, complete data blocks and the averaging window."""
    stop = json.loads((root / "summary.json").read_text())["common_ps"]
    fig, ax = plt.subplots(figsize=(6.6, 3.6), layout="constrained")
    ax.axvspan(stop / 2, stop, color="#eef2f6", zorder=-2)
    ax.axvline(.75 * stop, color="#a5b3c0", lw=.85, ls="--")
    for temp, color in COLORS.items():
        data = np.loadtxt(root / f"{temp}K" / f"{quantity}.dat")
        data = data[data[:, 0] <= stop + 1e-8]
        if quantity == "thermal":
            blocks = data[1:, :2].reshape(-1, 4, 2).mean(axis=1)
            data = np.vstack([data[0, :2], blocks])
        else:
            data[:, 1] *= 100
        ax.plot(*data[:, :2].T, color=color, lw=1.3, marker="o", ms=2.7,
                label=f"{temp} K")
    ax.set(xlabel="Time after NPH release (ps)", ylabel=ylabel, xlim=(-.01*stop, stop))
    ax.grid(axis="y", color="#d0d7de", lw=.5)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncol=3, frameon=False)
    fig.savefig(root / f"{quantity}.pdf")
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False})
    folder = Path(sys.argv[1])
    draw(folder, "thermal", "Temperature (K)")
    draw(folder, "phase", "Solid-like atoms (%)")
