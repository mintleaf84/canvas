"""Verify the matched liquid-thickness and long-window LJ pilot from its raw data."""

import argparse
from hashlib import sha256
from pathlib import Path
import platform
import signal
import time

import matplotlib
import numpy as np
import scipy

from canvas.coexistence import analysis
from run import ARCH, HERE, write
from summarize import lammps_prefix, plot, read
from verify import compare, snapshot


def native_prefix(current, previous):
    """Check every archived hot CANVAS frame, including velocities and bath data."""
    errors = dict.fromkeys(("time_ps", "trajectory", "cells", "thermo"), 0.0)
    count = 0
    for block in sorted((previous / "canvas-blocks").glob("step-*.npz")):
        with np.load(block) as old, np.load(
            current / "canvas-blocks" / block.name
        ) as new:
            for field in errors:
                diff = np.max(np.abs(old[field] - new[field]))
                errors[field] = max(errors[field], float(diff))
            count += len(old["time_ps"])
            last = float(old["time_ps"][-1])
    assert count == 131 and last == 26
    return dict(
        frames=count,
        through_ps=last,
        max_abs_differences=errors,
        matched=all(value == 0 for value in errors.values()),
    )


def check_cell_history(case, engine, rule, step_ps):
    """Verify uniform sampling and a fixed lateral cell in the full MD history."""
    paths = (
        sorted((case / "canvas-blocks").glob("step-*.npz"))
        if engine == "canvas"
        else [case / "lammps.npz"]
    )
    times, cells = [], []
    for path in paths:
        with np.load(path) as data:
            times.extend(data["time_ps"])
            cells.extend(data["cells"])
    t, h = np.asarray(times), np.asarray(cells)
    np.testing.assert_allclose(t, np.arange(len(t)) * step_ps, rtol=0, atol=1e-10)
    assert t[-1] == rule["primary_ps"][1]
    deviation = float(np.max(np.abs(h[:, :2] - h[0, :2])))
    assert deviation < 1e-10
    return dict(
        frames=len(t), last_ps=float(t[-1]), max_lateral_cell_change_A=deviation
    )


def check_track(record, rule):
    """Independently refit each measurable average slope in Å/ps, converting to m/s."""
    first = record["initial_check"]
    assert first["atoms"] == 960
    assert max(first[k] for k in ("max_dx_A", "max_dv_A_fs", "max_dcell_A")) < 1e-11
    t = np.asarray(record["tracked_time_ps"])
    x = np.asarray(record["displacement_A"])
    if len(t):
        np.testing.assert_allclose(t, 8 + np.arange(len(t)) * 0.2, atol=1e-10, rtol=0)
    assert record["last_sampled_ps"] == rule["primary_ps"][1]
    for fit in record["windows"]:
        lo, hi = fit["window_ps"]
        use = (t >= lo - 1e-10) & (t <= hi + 1e-10)
        if fit["raw_velocity_m_s"] is None:
            assert fit["accepted"] is False
            assert not len(t) or t[0] > lo + 1e-10 or t[-1] < hi - 1e-10
            continue
        np.testing.assert_allclose(t[use][[0, -1]], [lo, hi], atol=1e-10, rtol=0)
        design = np.column_stack((t[use], np.ones(use.sum())))
        slopes = np.linalg.lstsq(design, x[use], rcond=None)[0][0] * 100
        np.testing.assert_allclose(
            slopes, fit["interface_velocities_m_s"], atol=1e-9, rtol=0
        )
        np.testing.assert_allclose(
            slopes.mean(), fit["raw_velocity_m_s"], atol=1e-9, rtol=0
        )
    fit = record["windows"][0]
    ci = fit.get("interface_velocity_ci_m_s")
    mean_ci = np.mean(ci, axis=0).tolist() if ci is not None else None
    sign = 0 if mean_ci is None else int(mean_ci[0] > 0) - int(mean_ci[1] < 0)
    return dict(
        primary=fit,
        raw_mean_interval_m_s=mean_ci,
        raw_sign=sign,
        accepted_signed_velocity=bool(fit["accepted"] and sign),
        first_failed_ps=record["first_failed_ps"],
        last_tracked_ps=record["last_tracked_ps"],
        stop_reason=record["stop_reason"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lammps", type=Path, required=True)
    args = parser.parse_args()
    out, binary = args.out.resolve(), args.lammps.resolve(strict=True)
    resume = out / "resume-clock.json"
    clock = read(resume if resume.exists() else out / "clock.json")
    deadline = clock["deadline_unix"]

    def stop(signum, frame):
        raise TimeoutError("The shared 15-minute calculation budget expired.")

    signal.signal(signal.SIGALRM, stop)
    signal.setitimer(signal.ITIMER_REAL, max(0.01, deadline - time.time() - 1))
    rules = read(out / "protocol.json")
    assert (
        rules["absolute_velocity_margin_m_s"]
        == analysis.DEFAULT_STEADY_VELOCITY_TOLERANCE_M_S
    )
    assert (
        rules["relative_velocity_margin"]
        == analysis.DEFAULT_STEADY_VELOCITY_RELATIVE_TOLERANCE
    )
    previous = ARCH / rules["hot"]["source"]
    md = read(out / "md-status.json")
    assert len(md["results"]) == 5 and not any(md["results"].values())
    assert (out / "analysis-status.json").is_file()
    summary = {"cases": {}, "snapshot_checks": {}}
    jobs = [("old-70K-0ps", ARCH / rules["cold"]["source"], "lammps", 0.0, 32)]
    matplotlib.rcParams.update({"pdf.fonttype": 42, "font.size": 10})
    for name in ("cold", "hot"):
        rule = rules[name]
        temp = rule["temperature_K"]
        folder = out / f"{temp}K"
        digest = sha256((folder / "initial.json").read_bytes()).hexdigest()
        tracks, pair = {}, {}
        jobs.append((f"{temp}K-initial", folder, "lammps", 0.0, rule["bins"]))
        for engine in ("canvas", "lammps"):
            rec = read(folder / f"{engine}-analysis.json")
            receipt = read(folder / f"{engine}-receipt.json")
            assert rec["initial_check"]["sha256"] == receipt["initial_sha256"] == digest
            assert receipt["steps"] == rule["production_steps"]
            tracks[engine] = rec
            pair[engine] = check_track(rec, rule)
            pair[engine]["trajectory"] = check_cell_history(
                folder, engine, rule, rules["dt_fs"] * rules["frame_stride"] / 1000
            )
            times = [rec["last_sampled_ps"]]
            if rec["first_failed_ps"] is not None:
                times += [rec["last_tracked_ps"], rec["first_failed_ps"]]
            for t in dict.fromkeys(t for t in times if t is not None):
                jobs.append(
                    (f"{temp}K-{engine}-{t:g}ps", folder, engine, t, rule["bins"])
                )
        summary["cases"][temp] = dict(
            input_sha256=digest,
            fitted=pair,
            independent_pairs=1,
            steady_pairs=int(all(row["primary"]["accepted"] for row in pair.values())),
            resolved_pairs=int(
                all(row["accepted_signed_velocity"] for row in pair.values())
            ),
        )
        plot(tracks, rule, folder / "interface-displacement.pdf")
    summary["hot_prefix"] = dict(
        canvas=native_prefix(out / "79K", previous),
        lammps=lammps_prefix(out / "79K", previous),
    )
    for key, folder, engine, t, bins in jobs:
        cell, atoms = snapshot(folder, engine, t)
        summary["snapshot_checks"][key] = compare(
            binary, out / "phase-check" / key, cell, atoms, bins, deadline
        )
    summary["versions"] = dict(
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        matplotlib=matplotlib.__version__,
        lammps=(out / "79K/lammps/screen.log").read_text().splitlines()[0],
        canvas_analysis=str(Path(analysis.__file__).resolve()),
        lammps_executable=str(binary),
    )
    sources = [
        HERE / name
        for name in (
            "liquid_long.json",
            "protocol.json",
            "run.py",
            "analyze.py",
            "summarize.py",
            "verify.py",
            "check_liquid_long.py",
        )
    ]
    sources += [Path(analysis.__file__), ARCH / "diagnose_normal_pressure.py"]
    summary["sha256"] = {
        str(f.relative_to(HERE.parents[2])): sha256(f.read_bytes()).hexdigest()
        for f in sources
    }
    summary["elapsed_s"] = dict(
        md=md["elapsed_s"],
        through_verification=clock.get("charged_before_pause_s", 0)
        + time.time() - clock["start_unix"],
        budget=rules["wall_budget_s"],
    )
    write(out / "summary.json", summary)
    print(summary["elapsed_s"])
    for temp, row in summary["cases"].items():
        print(temp, row["steady_pairs"], row["resolved_pairs"])


if __name__ == "__main__":
    main()
