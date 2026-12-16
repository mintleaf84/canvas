"""Compare interpolation conventions on frozen IFCs without new force calls."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from transport import (
    StrictForceConstants,
    Structure,
    ThreePhononScatteringEngine,
    compare,
    reference,
    solve_reference,
)


def load_case(folder):
    """Load the primitive and compact displacement-cell tensors."""
    s = Structure.from_poscar(folder / "POSCAR")
    sc = Structure.from_poscar(folder / "SPOSCAR")
    matrix = np.rint(sc.lattice @ np.linalg.inv(s.lattice)).astype(int)
    with np.load(folder / "force_constants.npz") as d:
        fc = StrictForceConstants(s, sc, matrix, d["idx"], d["shifts"], d["fc2"])
        third = d["fc3"]
    return fc, third


def run(folder, root, mode, n):
    """Cache independent full-grid results by input digest, mesh and width."""
    import phono3py

    fc, third = load_case(folder)
    s, sc = fc.primitive, fc.supercell
    width = 0.3 if s.elements[0] == "Si" else 0.8
    mesh = [n] * 3
    digest = hashlib.sha256()
    for name in ("POSCAR", "SPOSCAR", "force_constants.npz"):
        digest.update((folder / name).read_bytes())
    directory = root / folder.name
    directory.mkdir(parents=True, exist_ok=True)
    key = f"{digest.hexdigest()[:16]}_{n}_{width}_300_{phono3py.__version__}"
    cache = directory / f"{key}.npz"
    if mode == "reference":
        p = reference(s, np.rint(sc.lattice @ np.linalg.inv(s.lattice)).astype(int))
        delta = p.supercell.scaled_positions[:, None] - sc.frac_coords
        dist = np.linalg.norm((delta - np.rint(delta)) @ sc.lattice, axis=-1)
        ids = dist.argmin(axis=1)
        assert len(set(ids)) == len(ids) and dist.min(axis=1).max() < 1.0e-8
        p.fc2 = fc.ifc.transpose(0, 2, 1, 3)[:, ids]
        p.fc3 = third.transpose(0, 2, 4, 1, 3, 5)[:, ids][:, :, ids]
        p.mesh_numbers = mesh
        ref = solve_reference(p, mesh, [300], width)
        assert p.phph_interaction.make_r0_average
        np.savez_compressed(cache, **ref)
        print(folder.name, n, mode, ref["kappa_tensors"][0, 0, 0], flush=True)
        return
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
    solver.configure_transport(ifc3_interpolation=mode)
    answer = solver.run()
    row = dict(
        mesh=n,
        mode=mode,
        case=key,
        canvas=float(answer["kappa_tensors"][0, 0, 0]),
        minimum=float(answer["frequencies_thz"].min()),
    )
    if cache.exists():
        with np.load(cache) as ref:
            row["phono3py"] = float(ref["kappa_tensors"][0, 0, 0])
            check = compare(answer, ref)
        row["errors"] = check
        row["matched"] = bool(
            check["kappa_tensors"]["relative"] < 1.0e-4
            and check["linewidths_thz"]["absolute"] < 1.0e-6
            and row["minimum"] >= -0.05
            and all(
                not check[k]["nonfinite"] and not check[k]["mismatched"]
                for k in ("kappa_tensors", "linewidths_thz")
            )
        )
    (directory / f"{mode}_{n}.json").write_text(
        json.dumps(row, indent=2, allow_nan=False)
    )
    print(
        folder.name,
        n,
        mode,
        row["canvas"],
        row.get("phono3py"),
        row.get("matched"),
        flush=True,
    )


if __name__ == "__main__":
    source, root, mode, symbols, *meshes = sys.argv[1:]
    for n in meshes:
        for symbol in symbols.split(","):
            run(Path(source) / symbol, Path(root), mode, int(n))
