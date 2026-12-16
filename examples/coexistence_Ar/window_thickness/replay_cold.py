"""Extend and verify the 70 K trajectory with its original CANVAS entry point."""

import argparse
import json
from pathlib import Path
import shutil
import signal
import time

import numpy as np

from analyze import Track
from run import ARCH, RULES, write
from diagnose_normal_pressure import native, read_state


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    deadline = json.loads((args.out / "clock.json").read_text())["deadline_unix"]
    available = deadline - time.time() - 10
    if available <= 0:
        raise TimeoutError("The common pilot budget has expired.")

    def stop(signum, frame):
        raise TimeoutError("The common pilot budget has expired.")

    signal.signal(signal.SIGALRM, stop)
    signal.setitimer(signal.ITIMER_REAL, available)
    rule = RULES["cold"]
    source = ARCH / rule["source"]
    case = args.out / "70K/archive-matched"
    case.mkdir()
    shutil.copyfile(source / "initial.json", case / "initial.json")
    start = time.time()
    b, c, x = native(
        read_state(case / "initial.json"),
        "npt",
        8.0,
        rule["production_steps"],
        25,
        thermostat_fs=1800.0,
        temperature_k=70.0,
    )
    t = np.arange(len(c)) * 0.2
    np.savez(case / "canvas.npz", time_ps=t, cells=c, trajectory=x, thermo=b)
    with np.load(source / "canvas.npz") as old:
        n = len(old["time_ps"])
        values = {"cells": c[:n], "thermo": b[:n], "trajectory": x[:n]}
        differences = {k: float(abs(old[k] - v).max()) for k, v in values.items()}
        equal = {k: bool(np.array_equal(old[k], v)) for k, v in values.items()}
        np.testing.assert_allclose(t[:n], old["time_ps"], rtol=0, atol=1e-12)
    # Choose this result solely on matching all archived floating-point values.
    matched = all(equal.values())
    write(
        case / "prefix.json",
        dict(
            frames=n,
            through_ps=float(t[n - 1]),
            max_abs_differences=differences,
            equal=equal,
            matched=matched,
            start_unix=start,
            end_md_unix=time.time(),
        ),
    )
    track = Track(args.out, rule, "canvas")
    track.case = case
    for i in range(0, len(t), 12):
        idx = slice(i, i + 12)
        track.add(t[idx], b[idx, :2], c[idx], x[idx])
    track.save()
    write(case / "completion.json", dict(end_unix=time.time(), matched=matched))
    print(matched, differences)


if __name__ == "__main__":
    main()
