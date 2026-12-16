"""FCC aluminium regression calculations with independent LAMMPS references."""

import json
from pathlib import Path
import sys

import numpy as np

from canvas import DefectEngine, EAMPotential, Structure, SurfaceEngine
from canvas.soec import SOECEngine

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "surface"))
from reference import Reference

STRAINS = {
    0.001: 110.353,
    0.0005: 108.463,
    0.00016: 106.619,
    0.00008: 105.857,
    0.00004: 105.271,
    0.00002: 105.092,
}
FORCE = 1e-4


def elastic(out, model, check):
    """Compare stress slope and central energy curvature at each strain."""
    host = Structure.from_poscar(HERE / "Al.vasp")
    ref = Reference(out)
    try:
        ref.model(model)
        pot = EAMPotential(str(model))
        samples = {}
        for h, baseline in STRAINS.items():
            folder = out / str(h)
            folder.mkdir()
            params = dict(
                directional_analysis=False,
                auto_relax=False,
                relax_atoms=False,
                num_points=4,
                strain_range=h,
                soec_method="stress",
                auto_plot=False,
                checkpoint_file=str(folder / "check.json"),
                output_prefix=str(folder / "al"),
            )
            result = SOECEngine(host, pot, params).run()
            grid = np.array([-h, -h / 2, 0, h / 2, h])
            for x in grid:
                if x in samples:
                    continue
                cell = host.copy()
                cell.lattice = host.lattice @ np.diag([1 + x, 1, 1])
                cell.frac_coords = host.frac_coords.copy()
                data = ref.run(cell.lattice, cell.cartesian_coords, True)
                samples[x] = [
                    data["energy"],
                    data["stress"][0, 0],
                    pot.compute(cell)[0],
                ]
            e, stress, canvas_e = np.array([samples[x] for x in grid]).T
            path = folder / "raw.dat"
            np.savetxt(
                path,
                np.column_stack((grid, e, stress, canvas_e)),
                header="strain LAMMPS_eV LAMMPS_xx_GPa CANVAS_eV",
            )
            slope = float(grid @ stress / (grid @ grid))

            def curvature(values):
                return (
                    (values[-1] + values[0] - 2 * values[2])
                    * 160.2176634
                    / (host.volume * h * h)
                )

            c11 = float(result.stiffness_matrix[0, 0])
            check(str(h), "stress_C11_GPa", c11, slope, 0.001, path)
            check(
                str(h), "energy_C11_GPa", curvature(canvas_e), curvature(e), 0.01, path
            )
            check(str(h), "archived_C11_GPa", c11, baseline, 0.00051, path, "roadmap")
    finally:
        ref.lmp.close()


def excess(out, model, check, kind, size, relax):
    """Check independent vacancy or two-face slab energies at fixed cell."""
    host = Structure.from_poscar(HERE.parent / "defect/POSCAR")
    pot = EAMPotential(str(model))
    ref = Reference(out)
    try:
        ref.model(model)
        bulk = ref.run(host.lattice, host.cartesian_coords, True)
        params = dict(
            relax_atoms=relax,
            force_tol=FORCE,
            auto_plot=False,
            output_prefix=str(out / "al"),
        )
        if kind == "vacancy":
            from reference_cells import bulk as fcc, make_supercell, center_slab

            atoms = make_supercell(fcc("Al", "fcc", a=host.lattice[0, 0], cubic=True),
                (size,) * 3
            )
            control = ref.run(atoms.cell.array, atoms.positions[1:], True, relax)
            n = 4 * size**3 - 1
            result = DefectEngine(host, pot, supercell=[size] * 3, **params).run()
            (row,) = result.candidates
            final = Structure.from_extxyz(out / "al_defects/0001/final.extxyz")
            force = np.linalg.norm(pot.compute(final)[1], axis=1).max()
            energy = row["energy_ev"]
            observed = row["formation_ev"]
            reference = result.perfect_ev * n / (n + 1)
            count = len(row["origins"])
            factor = 1
            key = "vacancy_eV"
        else:
            from reference_cells import bulk as fcc, make_supercell, center_slab

            slab = make_supercell(fcc("Al", "fcc", a=host.lattice[0, 0], cubic=True),
                (1, 1, size // 2)
            )
            center_slab(slab, 7.5)
            slab.pbc = (True, True, False)
            control = ref.run(slab.cell.array, slab.positions, False, relax)
            result = SurfaceEngine(
                host, pot, layers=size, symmetric_only=True, **params
            ).run()
            (row,) = result.rows
            n = len(slab)
            force = row["force_max_ev_a"]
            energy = row["final_ev"]
            observed = row["gamma_j_m2"]
            reference = row["reference_ev"]
            count = row["atoms"]
            area = np.linalg.norm(np.cross(*slab.cell.array[:2]))
            factor = 16.02176634 / (2 * area)
            key = "surface_J_m2"
            check(
                "slab",
                "faces",
                2 if row["symmetric"] else 0,
                2,
                0,
                out / "al_surface.json",
            )
            check(
                "slab", "area_A2", row["area_a2"], area, 1e-8, out / "al_surface.json"
            )
    finally:
        ref.lmp.close()
    fref = float(np.linalg.norm(control["forces"], axis=1).max())
    base = bulk["energy"] * n / 4
    path = out / "reference.json"
    path.write_text(
        json.dumps(
            dict(
                atoms=n,
                reference_ev=base,
                energy_ev=control["energy"],
                initial_ev=control["initial"],
                fmax=fref,
                xyz=control["xyz"].tolist(),
                forces=control["forces"].tolist(),
            ),
            indent=2,
        )
    )
    check(kind, "atoms", count, n, 0, path)
    check(kind, "reference_eV", reference, base, 1e-7, path)
    if relax:
        check(
            kind,
            "Fmax_eV_A",
            force,
            fref,
            FORCE,
            path,
            converged=max(force, fref) <= FORCE,
        )
    check(kind, "total_eV", energy, control["energy"], 1e-5, path)
    check(kind, key, observed, (control["energy"] - base) * factor, 2e-5, path)
