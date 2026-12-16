"""Summarize the prespecified windows and plot both measured interface tracks."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import time

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import scipy

from canvas.coexistence import analysis
from run import ARCH, HERE, RULES, write


def read(file):
    return json.loads(file.read_text())


def lammps_prefix(folder, archive):
    """Compare the stored frames and all seven logged observables to the old run."""

    def thermo_rows(case):
        rows = (case / "lammps/screen.log").read_text().splitlines()
        start = next(i for i, row in enumerate(rows) if row.strip().startswith("Step "))
        stop = next(i for i, row in enumerate(rows) if row.startswith("Loop time"))
        return np.array([row.split() for row in rows[start + 1 : stop]], dtype=float)

    old_thermo = thermo_rows(archive)
    n = len(old_thermo)
    errors = {
        "thermo_with_step": float(np.max(np.abs(thermo_rows(folder)[:n] - old_thermo)))
    }
    with np.load(folder / "lammps.npz") as new, np.load(archive / "lammps.npz") as old:
        for field in ("trajectory", "cells"):
            errors[field] = float(np.max(np.abs(new[field][:n] - old[field])))
        last_ps = float(old["time_ps"][-1])
        np.testing.assert_allclose(
            new["time_ps"][:n], old["time_ps"], rtol=0, atol=1e-12
        )
    return dict(
        frames=n,
        through_ps=last_ps,
        max_abs_differences=errors,
        matched=all(value == 0 for value in errors.values()),
    )


def plot(tracks, rule, file):
    colors = {"canvas": "#006B88", "lammps": "#B54A24"}
    fig, ax = plt.subplots(figsize=(5.25, 3.2), layout="constrained")
    ax.axvspan(*rule["primary_ps"], color="#EEF1F3", zorder=-2)
    ax.axhline(0.0, color="0.58", lw=0.7, zorder=-1)
    for name, data in tracks.items():
        t = data["tracked_time_ps"]
        if not t:
            continue
        x = np.asarray(data["displacement_A"])
        for side, style in enumerate(("-", "--")):
            ax.plot(
                t,
                x[:, side],
                style,
                color=colors[name],
                lw=1.35,
                label=f"{name.upper()}, {('left', 'right')[side]}",
            )
        if data["first_failed_ps"] is not None:
            ax.plot([t[-1]] * 2, x[-1], "x", color=colors[name], ms=5)
    ax.set(
        xlabel="Production time (ps)",
        ylabel="Outward displacement (Å)",
        xlim=(RULES["tracking_origin_ps"], rule["primary_ps"][1]),
    )
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1.015, 1, 0.13),
        mode="expand",
        ncol=2,
        borderaxespad=0,
        frameon=False,
        fontsize=9,
    )
    ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(file, format="pdf", bbox_inches="tight", pad_inches=0.045)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    root = args.out
    clock = read(root / "clock.json")
    md = read(root / "md-status.json")
    assert len(md["results"]) == 5 and not any(md["results"].values())
    phase = read(root / "phase-verification.json")
    old = read(ARCH / "stationarity-ci-20261212/endpoints.json")["pairs"]
    report = {}
    matplotlib.rcParams.update({"pdf.fonttype": 42, "font.size": 10})
    for key in ("cold", "hot"):
        rule = RULES[key]
        temp = rule["temperature_K"]
        folder = root / f"{temp}K"
        previous = next(r for r in old if r["case"] == rule["source"])
        assert previous["seed"] == rule["seed"]
        pair, tracks = {}, {}
        for engine in ("canvas", "lammps"):
            case = folder
            if key == "cold" and engine == "canvas":
                matched = folder / "archive-matched"
                if (matched / "completion.json").exists() and read(
                    matched / "prefix.json"
                )["matched"]:
                    case = matched
            path = case / f"{engine}-analysis.json"
            r = read(path)
            tracks[engine] = r
            assert r["last_sampled_ps"] >= rule["primary_ps"][1] - 1e-10
            fit = r["windows"][0]
            v_ci = fit.get("interface_velocity_ci_m_s")
            ci = None if v_ci is None else np.mean(v_ci, axis=0).tolist()
            pair[engine] = dict(
                source=str(path.relative_to(root)),
                primary=fit,
                diagnostic_mean_interval_m_s=ci,
                initial=r["initial_check"],
                last_tracked_ps=r["last_tracked_ps"],
                first_failed_ps=r["first_failed_ps"],
                cause=r["stop_reason"],
                previous_last_tracked_ps=previous[engine]["last_valid_ps"],
            )
        assert (
            pair["canvas"]["initial"]["sha256"] == pair["lammps"]["initial"]["sha256"]
        )
        joint = all(entry["primary"]["accepted"] for entry in pair.values())
        report[str(temp)] = dict(
            engines=pair, paired_steady_velocities=int(joint), independent_pairs=1
        )
        plot(tracks, rule, folder / "interface-displacement.pdf")
    matched = root / "70K/archive-matched"
    ends = [
        md["end_unix"],
        phase["end_unix"],
        read(root / "analysis-status.json")["end_unix"],
    ]
    if (matched / "completion.json").exists():
        ends.append(read(matched / "completion.json")["end_unix"])
    cold_prefix = lammps_prefix(root / "70K", ARCH / RULES["cold"]["source"])
    end = time.time()
    run = dict(
        primary_md_elapsed_s=md["elapsed_s"],
        compute_wall_s=max(ends) - clock["start_unix"],
        elapsed_through_export_s=end - clock["start_unix"],
        budget_s=RULES["wall_budget_s"],
        end_of_summary_unix=end,
    )
    source_files = list(HERE.glob("*.py")) + list(HERE.glob("*.json"))
    source_files += [Path(analysis.__file__), ARCH / "diagnose_normal_pressure.py"]
    write(
        root / "summary.json",
        dict(
            cases=report,
            timing=run,
            cold_lammps_archived_prefix=cold_prefix,
            cold_both_engines_tracked_to_42_ps=all(
                r["last_tracked_ps"] == 42 for r in report["70"]["engines"].values()
            ),
            versions=dict(
                python=platform.python_version(),
                numpy=np.__version__,
                scipy=scipy.__version__,
            ),
            src=str(analysis.__file__),
            sha256={
                str(f.relative_to(HERE.parents[2])): sha256(f.read_bytes()).hexdigest()
                for f in sorted(source_files)
            },
        ),
    )
    print(run)


if __name__ == "__main__":
    main()
