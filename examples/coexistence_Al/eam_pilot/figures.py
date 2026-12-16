"""Render separate vector figures from the archived EAM benchmark outputs."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

COLORS = {"canvas": "#B4401C", "lammps": "#175682"}
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False})


def export(fig, ax, name, ylabel):
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color=".9", lw=.65)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.17), ncol=2, fontsize=9)
    fig.savefig(f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def thermal():
    """Show unsmoothed data and non-overlapping 1 ps means."""
    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    for key in ("lammps", "canvas"):
        t, temp, _ = np.loadtxt(key + "_thermal.dat").T
        c = COLORS[key]
        ax.plot(t, temp, color=c, alpha=.24, lw=.75)
        end = (len(t) - 1) // 10 * 10
        block = temp[1:end+1].reshape(-1, 10).mean(1)
        ax.plot(t[1:end+1].reshape(-1, 10).mean(1), block, "o-", color=c,
                ms=3, lw=1.35, label=f"{key.upper()} (1 ps means)")
    ax.axhline(926.48, ls="--", lw=1, color=".2", label="NIST EAM (926.48 K)")
    ax.axhline(933.45, ls=":", lw=1.4, color="#257752", label="Experiment (933.45 K)")
    ax.set(xlabel="NPH time (ps)", xlim=(0, None))
    export(fig, ax, "temperature", "Temperature (K)")

    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    for key in ("lammps", "canvas"):
        t, fraction = np.loadtxt(key + "_phases.dat").T[:2]
        ax.plot(t, fraction, color=COLORS[key], lw=1.15, label=key.upper())
    ax.set(xlabel="NPH time (ps)", xlim=(0, None))
    export(fig, ax, "solid_fraction", "Solid-like atom fraction")


def elastic():
    """Show strain dependence relative to the same-potential NIST values."""
    ref = json.loads(Path("fine/verified.json").read_text())["nist"]
    runs = [json.loads(Path(p).read_text()) for p in
            ["fine/fine.json", "mechanics/elastic.json"]]
    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    for key, style in [("canvas", "-"), ("lammps", "--")]:
        points = sorted((float(h), row) for r in runs
                        for h, row in r[key + "_GPa"].items())
        for i, name in enumerate(("C11", "C12", "C44")):
            y = [100 * (r[name]/ref[name] - 1) for _, r in points]
            ax.semilogx([h for h, _ in points], y, ls=style, marker="os^"[i],
                        color=["#175682", "#B4401C", "#257752"][i], ms=4,
                        lw=1.2, markerfacecolor="white" if key == "lammps" else None,
                        label=key.upper() + " $C_{" + name[1:] + "}$")
    ax.set_xlabel("Maximum absolute strain")
    export(fig, ax, "strain_convergence", "Deviation from NIST EAM (%)")


if __name__ == "__main__":
    thermal()
    elastic()
