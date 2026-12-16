"""Isolate triplet diameter sensitivity using the raw displacement cache."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from canvas.anharmonic import AnharmonicEngine, ThreePhononScatteringEngine
from interpolation import load_case


def check(folder, root):
    """Restrict support before S3/ASR and keep FC2, grid and smearing fixed."""
    root.mkdir(parents=True, exist_ok=True)
    fc, _ = load_case(folder)
    record = json.loads((folder / "third.json").read_text())
    archive = folder / "third.npz"
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == record["tensor_sha256"]
    with np.load(archive) as data:
        raw = data["ifc3"]
    a = np.linalg.norm(fc.primitive.lattice[0]) * np.sqrt(2)
    width = 0.3 if folder.name == "Si" else 0.8
    rows = []
    for ratio in (0.75, 0.88, 1.05):
        cutoff = ratio * a
        engine = AnharmonicEngine(
            fc.primitive,
            None,
            auto_relax=False,
            supercell_matrix=[3] * 3,
            pair_cutoff=record["cutoff"],
            triplet_cutoff=cutoff,
            asr_mode="iterative",
            asr_tol=1e-8,
            asr_iters=250,
            disp_step=record["disp_step"],
        )
        engine._initialize_supercell_and_pairs()
        assert engine.pairs == [tuple(pair) for pair in record["support"]["pairs"]]
        np.testing.assert_allclose(
            engine.supercell.cartesian_coords, fc.supercell.cartesian_coords, atol=1e-8
        )
        mask = np.zeros(raw.shape[:3:2], bool)
        for j, k in engine.pairs:
            mask[j, k] = True
        third, _, drift = engine._project_ifc3(raw.copy(), mask)
        row = dict(
            diameter_a=cutoff, drift=drift, active_components=np.count_nonzero(third)
        )
        if drift <= 1e-8:
            result = ThreePhononScatteringEngine(
                fc,
                third,
                fc.prim_indices,
                fc.r_lattice_shifts,
                fc.supercell,
                q_mesh=[5] * 3,
                temperatures=[300],
                smearing_width=width,
                triplet_cutoff=cutoff,
            ).run()
            row["kappa_xx"] = float(result["kappa_tensors"][0, 0, 0])
        print(folder.name, row, flush=True)
        rows.append(row)
        (root / f"{folder.name}_diameter.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    for symbol in ("Si", "C"):
        check(Path(sys.argv[1]) / symbol, Path(sys.argv[2]))
