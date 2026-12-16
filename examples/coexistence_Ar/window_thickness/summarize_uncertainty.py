"""Tabulate offline joint coverage, power and LJ velocity resolution diagnostics."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from scipy.stats import beta, norm, t

from audit_uncertainty import (
    SOURCE,
    STATES,
    classify,
    digest,
    linear_map,
    remove_floor,
    replay,
)

METHODS = ("production", "normal_only", "no_floor", "both", "calibrated")


def summarize(rows, method, draws):
    """Pool equal-size strata and retain ranges to expose heterogeneous outcomes."""
    groups = [r[method] for r in rows]
    counts = {
        key: sum(g[key] for g in groups)
        for key in ("covered", "correct", "wrong", "unresolved")
    }
    n = draws * len(groups)
    assert n == counts["correct"] + counts["wrong"] + counts["unresolved"]
    coverage = np.array([g["covered"] for g in groups]) / draws
    return dict(
        n=n,
        **counts,
        min_coverage=float(coverage.min()),
        max_coverage=float(coverage.max()),
        median_halfwidth=float(
            np.median([g["median_change_halfwidth"] for g in groups])
        ),
    )


def coverage_plot(groups, out):
    """Plot the fraction of draws covering all eight targets simultaneously."""
    fig, ax = plt.subplots(figsize=(6.4, 3.55), layout="constrained")
    x = np.arange(len(METHODS))
    cases = (
        ("LJ", "LJ blocks", "#006B88", "o"),
        ("0", "Independent", "#B54A24", "s"),
        ("0.85", "AR(1), ρ = 0.85", "#684898", "^"),
    )
    for i, (key, label, color, marker) in enumerate(cases):
        rates = [100 * groups[key][m]["covered"] / groups[key][m]["n"] for m in METHODS]
        ax.plot(x + 0.16 * (i - 1), rates, marker, color=color, ms=6, label=label)
    ax.axhline(95, color="#303a40", ls="--", lw=1, zorder=0)
    ax.set_xticks(
        x,
        [
            "CANVAS",
            "Normal\nquantile",
            "No variance\nfloor",
            "Both\nchanges",
            "Reference",
        ],
    )
    ax.set(xlim=(-0.5, 4.5), ylim=(-1, 104), ylabel="Simultaneous coverage (%)")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1), ncol=3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out / "joint-coverage.pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def resolution_plot(rows, out):
    """Compare observed half-widths with a range of conditional block references."""
    fig, ax = plt.subplots(figsize=(6.7, 3.7), layout="constrained")
    y = np.arange(len(rows))
    for i, row in enumerate(rows):
        lo, hi = row["reference_range"]
        ax.plot(
            [lo, hi],
            [i, i],
            color="#006B88",
            lw=3,
            solid_capstyle="round",
            label="Block references" if not i else None,
        )
    ax.plot([r["halfwidth"] for r in rows], y, "o", color="#B54A24", label="CANVAS")
    ax.plot(
        [r["tolerance"] for r in rows],
        y,
        "D",
        color="#343b46",
        ms=4,
        label="Nominal margin",
    )
    ax.set_yticks(y, [r["label"] for r in rows])
    ax.invert_yaxis()
    ax.set(
        xlabel="Half-width or margin for late − early velocity (m/s)",
        xscale="log",
        xlim=(1, 220),
    )
    ax.grid(axis="x", color="0.89", lw=0.6)
    ax.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.48, 1),
        ncol=3,
        columnspacing=1,
        fontsize=9,
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out / "velocity-resolution.pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def observed_changes(name, record):
    """Change one interval component at a time on the four measured paths."""
    temp, engine = name.split("/")
    path = SOURCE / temp / f"{engine}-analysis.json"
    assert digest(path) == record["sha256"]
    grid, x, observed, _ = replay(path)
    critical = t.ppf(1 - 0.05 / 16, record["df"])
    ratio = norm.ppf(1 - 0.05 / 16) / critical
    unfloored, original = remove_floor(
        grid, x[None], linear_map(grid), observed, critical
    )
    np.testing.assert_allclose(original[0], record["widths"], rtol=1e-10)
    values = np.asarray(record["estimates"])[None]
    alternatives = (original, original * ratio, unfloored, unfloored * ratio)
    return {
        key: dict(
            status=STATES[classify(values, width)[0]],
            change_halfwidth=width[0, 1].tolist(),
        )
        for key, width in zip(METHODS[:-1], alternatives)
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    data = json.loads((out / "audit.json").read_text())
    draws, controls = data["draws"], data["controls"]
    assert len(controls) == 136 and len(data["trajectories"]) == 4
    empirical = [r for r in controls if isinstance(r["noise"], int)]
    full = [r for r in empirical if r["scale"] == 1]
    counts = np.array([r["production"]["covered"] for r in full])
    # Exact one-sided binomial limits with family-wise control across strata.
    lower = beta.ppf(0.05 / len(full), counts, draws - counts + 1)
    summary = dict(
        trials=draws * len(controls),
        lj_trials=draws * len(empirical),
        minimum_simultaneous_lower_bound=float(lower.min()),
        strata_above_nominal=int((lower > 0.95).sum()),
        median_width_ratios=[
            min(r["ratio_late_early"] for r in full),
            max(r["ratio_late_early"] for r in full),
        ],
        coverage={},
        power=[],
        observed={},
        faces=[],
    )
    for key in ("LJ", "0", "0.85"):
        rows = full if key == "LJ" else [r for r in controls if r["noise"] == key]
        summary["coverage"][key] = {m: summarize(rows, m, draws) for m in METHODS}
    for scale in data["scales"]:
        for truth in ("steady", "nonstationary"):
            rows = [r for r in empirical if r["scale"] == scale and r["truth"] == truth]
            summary["power"].append(
                dict(
                    scale=scale,
                    truth=truth,
                    production=summarize(rows, "production", draws),
                    calibrated=summarize(rows, "calibrated", draws),
                )
            )
    for name, rec in data["trajectories"].items():
        summary["observed"][name] = observed_changes(name, rec)
        for i, face in enumerate(("L", "R")):
            refs = [r["widths"][1][i] for r in rec["references"]]
            summary["faces"].append(
                dict(
                    label=f"{name.replace('/', ' ').upper()}   {face}",
                    halfwidth=rec["widths"][1][i],
                    tolerance=max(1, 0.25 * abs(rec["estimates"][0][i])),
                    reference_range=[min(refs), max(refs)],
                )
            )
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    matplotlib.rcParams.update({"pdf.fonttype": 42, "font.size": 10})
    coverage_plot(summary["coverage"], out)
    resolution_plot(summary["faces"], out)


if __name__ == "__main__":
    main()
