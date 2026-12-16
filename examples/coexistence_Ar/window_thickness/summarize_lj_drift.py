"""Summarize paired velocity changes from the archived lattice-drift audit."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def widths(fit):
    """Return marginal half-widths from both simultaneous interval families."""
    full = fit["interface_velocity_ci_m_s"]
    contrast = fit["stationarity_contrast_ci_m_s"]["late_minus_early"]
    return np.ptp(full, axis=1) / 2, np.ptp(contrast, axis=1) / 2


def write_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(out, records, methods):
    """Give each original trajectory equal weight and keep both faces paired."""
    detail, summary, sensitivity = [], [], []
    for profile in ("original", "soft_fine_tanh"):
        for method in methods:
            group = []
            for key, case in records.items():
                entry = case[profile][method]
                if entry["first_loss_ps"] is not None:
                    raise ValueError(f"Incomplete track: {key} {profile} {method}")
                baseline = case[profile]["original"]["fits"][0]
                ref_full, ref_diff = widths(baseline)
                fit = entry["fits"][0]
                full, diff = widths(fit)
                v = np.array(fit["interface_velocities_m_s"])
                dv = v - baseline["interface_velocities_m_s"]
                with np.load(out / (key + "-drifts.npz")) as series:
                    t = series["time_ps"]
                    lo, hi = fit["sampled_window_ps"]
                    steps = (t[:-1] >= lo - 1e-10) & (t[1:] <= hi + 1e-10)
                    drift = series[f"{profile}_{method}_drift_A"][steps]
                for j, side in enumerate(("left", "right")):
                    row = dict(
                        profile=profile, method=method, source=key, face=side,
                        velocity=v[j], velocity_change=dv[j],
                        full_width_95_half=full[j], full_change=full[j] - ref_full[j],
                        contrast_width_95_half=diff[j],
                        contrast_change=diff[j] - ref_diff[j],
                        drift_std_A=drift[:, j].std(),
                        status=fit["stationarity_status"],
                    )
                    detail.append(row)
                    group.append(row)

            def mean(k):
                return np.mean([r[k] for r in group])

            summary.append(dict(
                profile=profile, method=method, mean_full=mean("full_width_95_half"),
                mean_contrast=mean("contrast_width_95_half"),
                full_decreases=sum(r["full_change"] < 0 for r in group),
                contrast_decreases=sum(r["contrast_change"] < 0 for r in group),
                max_face_change=max(abs(r["velocity_change"]) for r in group),
                mean_step_std_A=mean("drift_std_A"),
            ))
    for method in methods:
        for key, case in records.items():
            with np.load(out / (key + "-drifts.npz")) as series:
                tag = "_" + method + "_drift_A"
                delta = series["soft_fine_tanh" + tag] - series["original" + tag]
                t = series["time_ps"]
            lo, hi = case["original"][method]["fits"][0]["sampled_window_ps"]
            keep = (t[:-1] >= lo - 1e-10) & (t[1:] <= hi + 1e-10)
            time = t[1:][keep]
            design = np.column_stack((np.r_[lo, time], np.ones(len(time) + 1)))
            offset = np.vstack((np.zeros(2), delta[keep].cumsum(axis=0)))
            slope = np.linalg.lstsq(design, offset, rcond=None)[0][0] * 100
            sensitivity.append(dict(method=method, source=key,
                                    step_rms_A=np.sqrt(np.mean(delta[keep]**2)),
                                    left_m_s=slope[0], right_m_s=-slope[1]))
    write_rows(out / "faces.csv", detail)
    write_rows(out / "comparison.csv", summary)
    write_rows(out / "sensitivity.csv", sensitivity)
    return detail


def plot(out, rows, methods, field, label):
    """Compare matched interval changes on the original fixed spatial track."""
    fig, ax = plt.subplots(figsize=(7, 3.9), layout="constrained")
    for i, name in enumerate(("Taper", "Huber", "Phase")):
        values = [r for r in rows if r["method"] == methods[i + 1]
                  and r["profile"] == "original"]
        y = np.arange(len(values)) + (i - 1) * .21
        ax.plot([r[field] for r in values], y, ls="none", label=name,
                marker="os^"[i], ms=5, color=("#126194", "#b34922", "#16816c")[i])
    labels = [r["source"].replace("-", "  ").upper() + "  " + r["face"][0].upper()
              for r in values]
    ax.set_yticks(range(len(values)), labels)
    ax.invert_yaxis()
    ax.axvline(0, color="0.3", lw=1)
    ax.grid(axis="both", color=".9", lw=.6)
    ax.set_xlabel(label + " half-width change from original (m/s)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncol=3, frameon=False)
    fig.savefig(out / (field + ".pdf"))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    report = json.loads((out / "drift.json").read_text())
    methods = report["methods"]
    rows = summarize(out, report["records"], methods)
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 9})
    plot(out, rows, methods, "full_change", "Full-window velocity")
    plot(out, rows, methods, "contrast_change", "Late − early velocity")


if __name__ == "__main__":
    main()
