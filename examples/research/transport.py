"""Compare 300 K MACE conductivity and check finite mesh sensitivity."""

import json
import sys
from pathlib import Path

import numpy as np

from canvas import Structure
from canvas.anharmonic import ThreePhononScatteringEngine
from canvas.convergence import assess_scan
from canvas.phonon.force_constants import StrictForceConstants

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "anharmonic_transport"))
from compare import compare, solve_reference
from real_space import reference


def verify(folder):
    """Align the primitive and supercell indices before comparing tensors."""
    s = Structure.from_poscar(folder / "POSCAR")
    sc = Structure.from_poscar(folder / "SPOSCAR")
    with np.load(folder / "force_constants.npz") as d:
        fc = StrictForceConstants(
            s, sc, np.eye(3, dtype=int) * 3, d["idx"], d["shifts"], d["fc2"]
        )
        third = d["fc3"]
    results = []
    sizes = [3, 5, 7]
    for n in sizes:
        mesh = [n] * 3
        width = 0.3 if s.elements[0] == "Si" else 0.8
        p = reference(s, [3] * 3)
        delta = p.supercell.scaled_positions[:, None] - sc.frac_coords
        dist = np.linalg.norm((delta - np.rint(delta)) @ sc.lattice, axis=-1)
        ids = dist.argmin(axis=1)
        assert len(set(ids)) == len(ids) and dist.min(axis=1).max() < 1.0e-8
        p.fc2 = fc.ifc.transpose(0, 2, 1, 3)[:, ids]
        p.fc3 = third.transpose(0, 2, 4, 1, 3, 5)[:, ids][:, :, ids]
        p.mesh_numbers = mesh
        ref = solve_reference(p, mesh, [300], width)
        solver = ThreePhononScatteringEngine(
            fc,
            third,
            fc.prim_indices,
            fc.r_lattice_shifts,
            sc,
            q_mesh=mesh,
            temperatures=[300],
            smearing_width=width,
        )
        answer = solver.run()
        check = compare(answer, ref)
        row = dict(
            mesh=n,
            width=width,
            minimum=float(answer["frequencies_thz"].min()),
            canvas=float(answer["kappa_tensors"][0, 0, 0]),
            phono3py=float(ref["kappa_tensors"][0, 0, 0]),
            errors=check,
        )
        row["matched"] = bool(
            check["kappa_tensors"]["relative"] < 1.0e-4
            and check["linewidths_thz"]["absolute"] < 1.0e-6
            and check["kappa_tensors"]["nonfinite"] == 0
            and row["minimum"] >= -0.05
        )
        results.append(row)
        print(
            folder.name, n, row["canvas"], row["phono3py"], row["matched"], flush=True
        )
        (folder / "transport.json").write_text(json.dumps(results, indent=2))
        if n == 3:
            np.savez(
                folder / "modes.npz",
                freq=answer["frequencies_thz"],
                cart=answer["q_cart"],
                reference=p.get_phonon_data()[1],
                addresses=p.thermal_conductivity.qpoints,
                points=p.thermal_conductivity.grid_points,
            )
    scan = assess_scan(
        sizes, [row["canvas"] for row in results], relative_tolerance=0.05
    )
    (folder / "mesh.json").write_text(json.dumps(scan, indent=2))


if __name__ == "__main__":
    for symbol in sys.argv[2:] or ["Si", "C"]:
        verify(Path(sys.argv[1]) / symbol)
