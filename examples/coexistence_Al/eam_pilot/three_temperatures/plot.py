"""Plot separate NPH temperature and solid-fraction diagnostics."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

COLORS = {880: "#155e99", 930: "#008372", 980: "#b23f20"}


def draw(root, temperature):
    """Compare on a common ordinate while preserving different run lengths."""
    fig, axes = plt.subplots(1, 2, figsize=(8.1, 3.8), sharey=True)
    for ax, engine in zip(axes, ("canvas", "lammps")):
        if temperature:
            ax.axhline(926.48, color=".2", ls=":", lw=1.2, label="NIST EAM 926.48 K")
        for target, color in COLORS.items():
            case = root / f"{target}K"
            phases = np.loadtxt(case / f"{engine}_phase.dat")
            time, values = phases[:, :2].T
            if temperature:
                data = np.loadtxt(case / f"{engine}_thermal.dat")
                # One release point, then complete non-overlapping 0.5 ps bins.
                count = (len(data)-1) // 5
                blocks = data[1:5*count+1, :2].reshape(count, 5, 2).mean(axis=1)
                time, values = np.vstack((data[0, :2], blocks)).T
            ax.plot(time, values, color=color, lw=1.25, label=f"{target} K",
                    marker="o" if temperature else None, ms=2.8)
            lost = np.flatnonzero(phases[:, 2] == 0)
            if len(lost):
                x = phases[lost[0], 0]
                if x <= time[-1]:
                    ax.plot(x, np.interp(x, time, values), "x",
                            ms=7, mew=1.8, color="black")
        ax.grid(axis="y", color=".9", lw=.6)
        ax.set_axisbelow(True)
        ax.set_xlabel(f"{engine.upper()}   ·   NPH time (ps)")
        ax.set_xlim(left=0)
    axes[0].plot([], [], "kx", ms=6, label="First unresolved pair")
    axes[0].set_ylabel("Temperature (K)" if temperature else "Solid-like fraction")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=9,
               columnspacing=1.4, frameon=False)
    fig.subplots_adjust(bottom=.25, wspace=.1, left=.10, right=.98, top=.97)
    fig.savefig(root / ("temperature.pdf" if temperature else "phase.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    for mode in (True, False):
        draw(Path(sys.argv[1]), mode)
