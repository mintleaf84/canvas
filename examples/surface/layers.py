"""Rigid-stack regression with identical shifted LJ interactions in both engines."""

import json
from pathlib import Path
import sys

import numpy as np

from canvas import Structure, SurfaceEngine
from canvas.potentials.lennard_jones import LennardJonesPotential
from reference import Reference


def build(name, n):
    """Return idealized sheets with known membership, masses and AB registry."""
    a = {"graphite": 2.46, "hBN": 2.50, "MoS2": 3.16}[name]
    cell = np.array([[a, 0, 0], [-a / 2, a * np.sqrt(3) / 2, 0], [0, 0, 60.0]])
    atoms = []
    ids = []
    xyz = []
    for i in range(n):
        shift = (i % 2) * np.array([1 / 3, 2 / 3, 0])
        if name == "MoS2":
            motif = [
                ("S", 1 / 3, 2 / 3, 0),
                ("Mo", 0, 0, 1.56),
                ("S", 1 / 3, 2 / 3, 3.12),
            ]
        else:
            x, y = ("C", "C") if name == "graphite" else ("B", "N")
            motif = [(x, 0, 0, 0), (y, 1 / 3, 2 / 3, 0)]
        for el, u, v, h in motif:
            atoms.append(el)
            ids.append(i)
            xyz.append(
                (np.array([u, v, 0]) + shift) @ cell
                + [0, 0, 8 + h + i * (3.35 + motif[-1][-1])]
            )
    host = Structure._from_native(
        lattice=cell,
        elements=atoms,
        frac_coords=np.array(xyz) @ np.linalg.inv(cell),
        pbc_dimension=2,
    )
    return host, np.array(ids)


def compare(name, n, mode, ref, out):
    host, ids = build(name, n)
    start = -10 if name == "MoS2" else -5
    folder = out / name / f"{mode}_{n}"
    result = SurfaceEngine(
        host,
        LennardJonesPotential(0.001, 3.2, 9.0),
        surface_type=mode,
        separation_range=[start / 10, 7.5],
        separation_step=0.1,
        output_prefix=str(folder / "sample"),
    ).run()
    row = result.rows[0]
    groups = (
        ids
        if mode == "binding"
        else (ids >= (n - 1 if mode == "exfoliation" else n // 2)).astype(int)
    )
    assert groups.tolist() == row["group_ids"]
    area = host.lattice[0, 0] * host.lattice[1, 1]
    scale = 16.02176634 / (area * groups.max())
    xyz = host.cartesian_coords
    cell = host.lattice
    pieces = [ref.run(cell, xyz[groups == j])["energy"] for j in np.unique(groups)]
    grid = np.arange(start, 76) / 10
    np.testing.assert_allclose(grid, row["shift_a"], atol=1e-12)
    energies = []
    traction = []
    for d in grid:
        displaced = xyz.copy()
        displaced[:, 2] += groups * d
        data = ref.run(cell, displaced)
        energies.append(data["energy"])
        traction.append(
            -10
            * scale
            * sum(
                data["forces"][groups >= j, 2].sum() for j in range(1, groups.max() + 1)
            )
        )
    work = (sum(pieces) - energies[-start]) * scale
    changes = (np.array(energies) - energies[-start]) * scale
    i = int(np.argmin(energies))
    assert (
        0 < i < len(grid) - 1 and row["peak_interior"] and row["separation_converged"]
    )
    second = (energies[i + 1] + energies[i - 1] - 2 * energies[i]) / 0.01
    gap = 3.35 + grid[i] - (energies[i + 1] - energies[i - 1]) / 0.2 / second
    peak = max(traction[i:])
    errors = dict(
        work=abs(work - row["work_j_m2"]),
        curve=max(abs(changes - row["change_j_m2"])),
        traction=max(abs(np.array(traction) - row["traction_gpa"])),
        peak=abs(peak - row["sampled_peak_gpa"]),
        gap=max(abs(gap - np.array(row["equilibrium_gaps_a"]))),
    )
    frequency = None
    if groups.max() == 1:
        mass = host.masses
        frequency = 15.6333023 * np.sqrt(
            second * (1 / mass[groups == 0].sum() + 1 / mass[groups == 1].sum())
        )
        errors["breathing"] = abs(frequency - row["breathing_thz"])
    limits = dict(
        work=1e-7, curve=1e-7, traction=1e-6, peak=1e-6, gap=1e-6, breathing=1e-5
    )
    passed = all(v < limits[k] for k, v in errors.items())
    report = dict(
        lammps=ref.lmp.version(),
        work=work,
        energies=energies,
        traction=traction,
        gap=gap,
        peak=peak,
        frequency=frequency,
        limits=limits,
        errors=errors,
        passed=passed,
    )
    (folder / "comparison.json").write_text(json.dumps(report, indent=2))
    print("COMPARE", name, n, mode, errors, passed, flush=True)
    return passed


if __name__ == "__main__":
    out = Path(sys.argv[1])
    (out / ("layers" if not sys.argv[2:] else "layers_" + sys.argv[2])).mkdir(
        parents=True, exist_ok=True
    )
    ref = Reference(out / ("layers" if not sys.argv[2:] else "layers_" + sys.argv[2]))
    ref.model()
    passed = [
        compare(name, n, mode, ref, out)
        for name in sys.argv[2:] or ("graphite", "hBN", "MoS2")
        for n, mode in [
            (4, "cleavage"),
            (4, "binding"),
            (4, "exfoliation"),
            (2, "binding"),
        ]
    ]
    assert all(passed)
