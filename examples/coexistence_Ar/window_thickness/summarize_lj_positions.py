"""Summarize the offline localization audit, keeping the four sources distinct."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

LABELS = (
    "Original", "6 bonds", "8 bonds", "Soft", "Tanh", "Fine", "Wide",
    "Wider", "Soft + fine", "Soft + fine + wide", "Soft + fine + tanh",
    "Soft + fine + wide + tanh",
)


def summarize(name, records, control):
    """Only report paired trajectory averages when all four tracks are complete."""
    rows = [r[name] for r in records.values()]
    base = [r["original"] for r in records.values()]
    complete = sum(r["tracking_loss"] is None for r in rows)
    summary = dict(
        method=name, complete=complete,
        phase_lost=sum(r["phase_lost"] for r in rows),
        split_lost=sum(r["split_lost"] for r in rows),
        profile_max_error=max(abs(np.array(control["speed"]) - [10, 20])),
        profile_status=control["status"],
    )
    if complete != len(rows):
        return summary
    for key in ("phase_rms_A", "split_rms_A", "rough_A", "fixed_rough_A",
                "halfwidth", "fixed_halfwidth"):
        summary[key] = np.mean([r[key] for r in rows])

    def slopes(group):
        return np.array([r["fits"][0]["interface_velocities_m_s"] for r in group])

    summary.update(
        max_face_shift=max(abs(slopes(rows) - slopes(base)).ravel()),
        max_velocity_shift=max(abs(r["velocity"] - b["velocity"])
                               for r, b in zip(rows, base)),
        fixed_max_face_shift=np.max(abs([r["fixed_faces"] for r in rows]
                                        - slopes(base))),
        max_offset_A=np.max(np.abs([r["offset_A"] for r in rows])),
        steady=sum(r["status"] == "steady" for r in rows),
        nonstationary=sum(r["status"] == "nonstationary" for r in rows),
    )
    return summary


def plot(out, records, names, key, label):
    """Show each trajectory separately with a single property on the x axis."""
    fig, ax = plt.subplots(figsize=(7.2, 4.8), layout="constrained")
    y = np.arange(len(names))
    colors = ("#155080", "#41a5be", "#a43b19", "#d58e24")
    for i, (source, rows) in enumerate(records.items()):
        values = [np.mean(rows[n][key]) if key in rows[n] else np.nan
                  for n in names]
        temp, engine = source.split("-")
        ax.plot(values, y + (i - 1.5) * .17, ls="none", marker="os^D"[i],
                ms=4.2, color=colors[i], label=f"{temp[:-1]} K {engine.upper()}")
    ax.set_yticks(y, LABELS)
    ax.set_ylim(len(names) - .45, -.6)
    ax.set_xlim(left=0)
    ax.set_xlabel(label)
    ax.grid(color="0.9", lw=.65)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right", bbox_to_anchor=(1., 1.01), fontsize=8,
              frameon=False, ncol=2, columnspacing=1.1, handletextpad=.2)
    fig.savefig(out / (key + ".pdf"))
    plt.close(fig)


def lag_check(out, records, names):
    """Inspect the same second difference at longer lags without refitting."""
    rows = []
    for key, methods in records.items():
        with np.load(out / (key + "-tracks.npz")) as series:
            time = series["time"]
            start, end = methods["original"]["fits"][0]["sampled_window_ps"]
            use = (time >= start - 1e-10) & (time <= end + 1e-10)
            for name in names:
                if methods[name]["tracking_loss"]:
                    continue
                x = series[name + "_x"][use]
                for lag in (1, 2, 5, 10, 20, 40):
                    diff = x[2 * lag:] - 2 * x[lag:-lag] + x[:-2 * lag]
                    amplitude = np.sqrt(np.mean(diff**2) / 6)
                    if lag == 1:
                        np.testing.assert_allclose(amplitude, methods[name]["rough_A"])
                    rows.append(dict(source=key, method=name, lag_ps=lag / 5,
                                     centers=len(diff), rough_A=amplitude))
    with (out / "lag.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    report = json.loads((out / "positions.json").read_text())
    records = report["observed"]
    names = list(report["methods"])
    assert len(records) == 4 and len(names) == len(LABELS)
    lag_check(out, records, names)
    table = [summarize(n, records, report["moving"][n]) for n in names]
    with (out / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 9})
    for key, label in (
        ("phase_rms_A", "Grid-origin sensitivity (Å)"),
        ("split_rms_A", "Half-sample disagreement / 2 (Å)"),
        ("rough_A", "Short-time displacement roughness (Å)"),
        ("halfwidth", "Mean half-width of late − early velocity (m/s)"),
    ):
        plot(out, records, names, key, label)


if __name__ == "__main__":
    main()
