"""Plot held-out steady-screen power and contamination rates separately."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out.resolve()
    with (out / "summary.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["family"] == "LJ"]
    methods = ("individual", "joint", "guarded", "maximum")
    labels = ("Individual", "Joint mean", "Joint + RMS", "Joint + maximum")
    colors = ("#657785", "#17639c", "#cf651c", "#198065")
    scenarios = ("opposed_edge", "minority_edge", "single_edge", "opposed_speeds")
    captions = ("Opposing\nramps", "25% near-limit\nramps", "One near-limit\nramp",
                "Opposing\nspeeds")
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 9})
    for metric, filename in (("directed", "power"), ("false_accept", "risk")):
        fig, ax = plt.subplots(figsize=(6.7, 3.75), layout="constrained")
        for j, method in enumerate(methods):
            samples = [r for r in rows if r["method"] == method]
            if metric == "directed":
                data = [r for r in samples if r["signal"] == "growth"
                        and float(r["scale"]) == .1]
                data.sort(key=lambda r: int(r["replicas"]))
                x = [int(r["replicas"]) for r in data]
                values = [100 * int(r[metric]) / int(r["groups"]) for r in data]
                ax.plot(x, values, color=colors[j], marker="os^D"[j], ms=5,
                        ls=("-", "--", "-.", ":")[j], label=labels[j])
                ax.set_xticks(x)
                ax.set_xlabel("Independent synthetic replicas per group")
                ax.set_ylabel("Steady with resolved direction (%)")
            else:
                data = {r["signal"]: r for r in samples if r["replicas"] == "24"
                        and float(r["scale"]) == .03}
                x = np.arange(len(scenarios))
                values = [100 * int(data[s][metric]) / int(data[s]["groups"])
                          for s in scenarios]
                ax.bar(x + (j - 1.5) * .19, values, .18, color=colors[j],
                       label=labels[j])
                ax.set_xticks(x, captions)
                ax.set_ylabel("Groups certified with conflicting truth (%)")
        ax.set_ylim(-2 if metric == "directed" else 0, 103)
        ax.grid(axis="y", color=".90", linewidth=.65)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncol=4, fontsize=8,
                  columnspacing=1., frameon=False)
        fig.savefig(out / f"{filename}.pdf")
        plt.close(fig)


if __name__ == "__main__":
    main()
