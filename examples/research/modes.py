"""Check site participation on the stored two-atom MACE cells."""

import sys
from pathlib import Path

import numpy as np

from canvas import Structure
from canvas.phonon.engine import PhononEngine
from canvas.phonon.force_constants import StrictForceConstants
from canvas.phonon.localization import participation
from canvas.phonon.solver import StrictPhononSolver


def check(folder):
    """Use the saved phono3py eigenstates and compare all 162 modes."""
    s = Structure.from_poscar(folder / "POSCAR")
    sc = Structure.from_poscar(folder / "SPOSCAR")
    with np.load(folder / "force_constants.npz") as d:
        fc = StrictForceConstants(
            s, sc, np.eye(3, dtype=int) * 3, d["idx"], d["shifts"], d["fc2"]
        )
    solver = StrictPhononSolver(fc)
    with np.load(folder / "modes.npz") as data:
        q = data["cart"]
        eigen = np.array([solver.solve_eigenvalues(k)[1] for k in q])
        values = participation(eigen, data["freq"])
        ids = np.argsort(
            np.ravel_multi_index(
                (np.rint(data["addresses"] * 3).astype(int) % 3).T, [3] * 3
            )
        )
        ref = data["reference"][data["points"][ids]]
        w = np.stack(
            [(abs(ref[:, i : i + 3]) ** 2).sum(axis=1) for i in (0, 3)], axis=-1
        )
        for i, f in enumerate(data["freq"]):
            for g in np.split(np.arange(6), np.where(np.diff(f) > 1e-5)[0] + 1):
                w[i, g] = w[i, g].mean(axis=0)
        ipr = (w * w).sum(axis=-1)
        print(
            folder.name,
            values["pr"].mean(),
            (0.5 / ipr).mean(),
            values["ipr"].mean(),
            ipr.mean(),
            np.max(abs(values["ipr"] - ipr)),
        )
        np.testing.assert_allclose(values["ipr"], ipr, atol=1e-8)
    if folder.name == "Si":
        path = folder / "test_fc.hdf5"
        fc.save_phonopy(path)
        result = PhononEngine(
            s,
            None,
            input_fc_file=str(path),
            ifc_supercell_file=str(folder / "SPOSCAR"),
            auto_relax=False,
            auto_kpath=False,
            qpath_segments=[["G", [0.0, 0.0, 0.0], "X", [0.5, 0.0, 0.5], 4]],
            supercell_matrix=[3] * 3,
            qpoint_mesh=[3] * 3,
            calculate_localization=True,
            output_prefix=str(folder / "si"),
            auto_plot=False,
        ).run()
        print("Path", result.participation()["pr"].shape)


if __name__ == "__main__":
    for symbol in ("C", "Si"):
        check(Path(sys.argv[1]) / symbol)
    e = np.eye(6)[:, [0, 3]][None]
    np.testing.assert_allclose(participation(e)["pr"], 0.5)
    for states in (e, e @ np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2)):
        np.testing.assert_allclose(participation(states, [[1.0, 1.0]])["pr"], 1.0)
