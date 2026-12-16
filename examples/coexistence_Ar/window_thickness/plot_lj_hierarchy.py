"""Render one vector figure per diagnostic from offline CSV results."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def records(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def old_failures(out):
    """Compare the injected replica before and after partial pooling."""
    rows = records(out / "old_97.csv")
    fig, ax = plt.subplots(figsize=(5.6, 3.75), layout="constrained")
    x = np.array([float(r["raw_left"]) for r in rows])
    y = np.array([float(r["pooled_left"]) for r in rows])
    unsafe = np.array([bool(int(r["eb_unsafe"])) for r in rows])
    for mask, color, label in (
        (~unsafe, "#275d85", "Withheld"),
        (unsafe, "#bc461f", "False admission"),
    ):
        ax.scatter(x[mask], y[mask], color=color, s=16, alpha=.8,
                   label=f"{label} ({mask.sum()})")
    ax.plot([x.min(), x.max()], [x.min(), x.max()], "--", color=".4", lw=1,
            label="No shrinkage")
    ax.axhline(6.5625, color="#147560", lw=1.2, label="Injected change")
    ax.set(xlabel="Unpooled left-face velocity change (m/s)",
           ylabel="Pooled left-face velocity change (m/s)")
    ax.legend(frameon=False, fontsize=8, loc="upper center", ncol=2,
              bbox_to_anchor=(.5, -.16))
    fig.savefig(out / "old_97.pdf")
    plt.close(fig)


def errors(out):
    """Show unconditional group risk in the LJ boundary controls."""
    rows = records(out / "summary.csv")
    cases = [(signal, scale) for scale in (.03, .1)
             for signal in ("single_edge", "single_face_edge")]
    labels = ["Both faces\n3% noise", "One face\n3% noise",
              "Both faces\n10% noise", "One face\n10% noise"]
    fig, ax = plt.subplots(figsize=(6.5, 3.65), layout="constrained")
    x = np.arange(len(cases))
    for j, (method, label, color) in enumerate((
        ("maximum", "Maximum", "#707c89"),
        ("eb", "Partial pooling", "#bc461f"),
        ("eb_external", "With peer check", "#285e90"),
        ("eb_confirmed", "Confirmed only", "#14846f"),
    )):
        data = {(r["signal"], float(r["scale"])):
                100 * int(r["false_accept"]) / int(r["groups"])
                for r in rows if r["family"] == "LJ" and r["replicas"] == "24"
                and r["method"] == method}
        bars = ax.bar(x + (j - 1.5) * .205, [data[s] for s in cases],
                      width=.19, color=color, label=label)
        ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8,
                     bbox=dict(facecolor="white", edgecolor="none", pad=.5))
    ax.axhline(5, color=".45", lw=1, ls="--", zorder=0)
    ax.set_xticks(x, labels)
    ax.set(ylabel="False admissions (% of groups)", ylim=(0, 52))
    ax.legend(frameon=False, ncol=2, fontsize=9, loc="upper center",
              bbox_to_anchor=(.5, -.17))
    fig.savefig(out / "sparse_risk.pdf")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    path = parser.parse_args().out.resolve()
    plt.rcParams.update({"pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "font.size": 10})
    old_failures(path)
    errors(path)
