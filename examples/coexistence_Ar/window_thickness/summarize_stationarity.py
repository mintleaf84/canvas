"""Report simultaneous coverage separately from the power to classify motion."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def summarize(rows, name):
    """Count each simulated trajectory once within its stratum."""
    count = sum(r["draws"] for r in rows)
    result = dict(group=name, draws=count)
    for method in ("old", "new"):
        for key in ("covered", "correct", "wrong", "unresolved"):
            result[f"{method}_{key}"] = sum(r[method][key] for r in rows)
        resolved = result[f"{method}_correct"] + result[f"{method}_wrong"]
        assert resolved + result[f"{method}_unresolved"] == count
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    data = json.loads((out / "validation.json").read_text())
    rows = [r for entry in data["records"].values() for r in entry["controls"]]
    assert sum(r["draws"] for r in rows) == 36800
    full = [r for r in rows if r["scale"] == 1]
    table = []
    for key in (4, 8, 16, 32, "0", "0.85"):
        label = f"LJ {key}" if isinstance(key, int) else ("IID" if key == "0" else "AR")
        table.append(summarize([r for r in full if r["noise"] == key], label))
    for scale in (1., .1, .005):
        subset = [r for r in rows
                  if isinstance(r["noise"], int) and r["scale"] == scale]
        table.append(summarize(subset, f"LJ x{scale}"))
        for signal in ("steady", "nonstationary"):
            table.append(summarize([r for r in subset if r["signal"] == signal],
                                   f"LJ x{scale} {signal}"))
    for key in ("0", "0.85"):
        for signal in ("steady", "nonstationary"):
            subset = [r for r in rows if r["noise"] == key and r["signal"] == signal]
            table.append(summarize(subset, f"rho {key} {signal}"))
    with (out / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)

    plt.rcParams["pdf.fonttype"] = 42
    fig, ax = plt.subplots(figsize=(6.8, 3.4), layout="constrained")
    labels = ["LJ · 4", "LJ · 8", "LJ · 16", "LJ · 32", "IID", "AR(0.85)"]
    x = np.arange(len(labels))
    ax.axhline(95, color="0.3", lw=1., ls="--", label="Nominal 95%")
    for method, label, dx, marker, color in (
        ("old", "Previous", -.09, "o", "#a44d25"),
        ("new", "Revised", .09, "s", "#14638c"),
    ):
        p = np.array([r[method + "_covered"] / r["draws"] for r in table[:6]])
        n = np.array([r["draws"] for r in table[:6]])
        # Monte Carlo error conditional on the four archived noise sources.
        err = np.sqrt(p * (1 - p) / n)
        ax.errorbar(x + dx, 100 * p, 100 * err, color=color, label=label,
                    fmt=marker, capsize=3, ms=5, lw=1.2)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Joint coverage (%)")
    ax.set_xlabel("Paired LJ block length (steps) or Gaussian increment model")
    ax.set_ylim(82, 101)
    ax.set_yticks([85, 90, 95, 100])
    ax.grid(axis="y", alpha=.15)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower left", frameon=False, ncol=3, fontsize=9)
    fig.savefig(out / "coverage.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
