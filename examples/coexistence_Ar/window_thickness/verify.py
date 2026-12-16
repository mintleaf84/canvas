"""Cross-check interface geometry on the saved LJ snapshots with LAMMPS Q6."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from canvas.coexistence.analysis import _crossings
from canvas.md.ordering import compute_crystallinity
from run import ARCH, write

sys.path.insert(0, str(ARCH / "lj-matched-20261212"))
from compare_lammps import read_dump, write_data
from fresh import COMMON, ORDER


def snapshot(folder, engine, t):
    if (folder / (engine + ".npz")).exists():
        file = folder / (engine + ".npz")
    else:
        step = max(125, int(np.ceil(round(t / 0.008) / 125)) * 125)
        file = folder / "canvas-blocks" / f"step-{step:06d}.npz"
    with np.load(file) as raw:
        (index,) = np.flatnonzero(abs(raw["time_ps"] - t) < 1e-9)
        return raw["cells"][index], raw["trajectory"][index]


def compare(binary, out, cell, frame, bins, deadline):
    out.mkdir(parents=True, exist_ok=True)
    write_data(out / "initial.data", cell, frame[:, :3], frame[:, 3:], 39.95)
    deck = (
        COMMON
        + ORDER
        + (
            "dump snapshot all custom 1 bonds.dump id c_bonds\n"
            "dump_modify snapshot sort id format float %.17g\nrun 0\n"
        )
    )
    (out / "check.in").write_text(deck)
    with (out / "check.log").open("w") as log:
        subprocess.run(
            [binary, "-in", "check.in", "-log", "none"],
            cwd=out,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=max(1, deadline - time.time() - 2),
        )
    _, _, saved = read_dump(out / "bonds.dump")
    labels = compute_crystallinity(frame[None, :, :3], cell, 4.8)
    bonds = saved[0, :, 0]
    mismatches = int(np.count_nonzero(bonds != labels["solid_bonds"][0]))
    assert mismatches == 0
    z = frame[:, 2] / cell[2, 2] % 1
    edges, profile = _crossings(z, bonds >= 7, bins, 0.5)
    f = np.asarray(profile)
    above = f >= 0.5
    starts = np.flatnonzero(~above & np.roll(above, -1))
    ends = np.flatnonzero(above & ~np.roll(above, -1))
    h = float(cell[2, 2])
    solid = None
    if len(starts) == len(ends) == 1:
        i = np.r_[starts, ends]
        s = (i + 0.5 + (0.5 - f[i]) / (f[(i + 1) % bins] - f[i])) / bins
        solid = float((s[1] - s[0]) % 1 * h)
    return dict(
        atoms=len(frame),
        q6_bond_count_mismatches=mismatches,
        solid_atom_fraction=float((bonds >= 7).mean()),
        profile_min=float(f.min()),
        profile_max=float(f.max()),
        rising_crossings=len(starts),
        falling_crossings=len(ends),
        measured_solid_width_A=solid,
        measured_liquid_width_A=h - solid if solid is not None else None,
        resolved_edges=edges is not None,
        bin_A=h / bins,
        minimum_resolved_phase_width_A=4 * h / bins,
        area_A2=float(np.linalg.norm(np.cross(cell[0], cell[1]))),
        profile=f.tolist(),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--lammps", type=Path, required=True)
    p.add_argument("--replay", action="store_true")
    args = p.parse_args()
    clock = json.loads((args.out / "clock.json").read_text())
    deadline = time.time() + 900 if args.replay else clock["deadline_unix"]
    saved = {}
    cases = [
        (79, "old", "lammps", 0.0),
        (79, "new", "lammps", 0.0),
        (79, "new", "canvas", 26.0),
        (79, "new", "lammps", 26.0),
        (70, "new", "canvas", 42.0),
    ]
    for engine in ("canvas", "lammps"):
        track = json.loads((args.out / "70K" / f"{engine}-analysis.json").read_text())
        if track["first_failed_ps"] is not None:
            for t in (track["last_tracked_ps"], track["first_failed_ps"], 42.0):
                cases.append((70, "new", engine, t))
    matched = args.out / "70K/archive-matched"
    if (matched / "completion.json").exists():
        if json.loads((matched / "prefix.json").read_text())["matched"]:
            track = json.loads((matched / "canvas-analysis.json").read_text())
            times = [42.0, track["first_failed_ps"], track["last_tracked_ps"]]
            cases.extend((70, "matched", "canvas", t) for t in times if t is not None)
    for temp, age, engine, t in dict.fromkeys(cases):
        if time.time() > deadline - 5:
            raise TimeoutError("The pilot wall-time budget expired.")
        old = age == "old"
        folder = ARCH / "lj-steady/T079.00_r00" if old else args.out / f"{temp}K"
        if age == "matched":
            folder = matched
        cell, frame = snapshot(folder, engine, t)
        key = f"{temp}K-{age}-{engine}-{t:g}ps"
        saved[key] = compare(
            args.lammps.resolve(),
            args.out / "phase-check" / key,
            cell,
            frame,
            32 if old or temp == 70 else 48,
            deadline,
        )
    write(args.out / "phase-verification.json", dict(cases=saved, end_unix=time.time()))


if __name__ == "__main__":
    main()
