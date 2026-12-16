"""Freeze MACE IFCs for the two diamond-structure transport examples."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from canvas import Structure
from canvas.anharmonic import AnharmonicEngine
from canvas.potentials.mace import MACEPotential


def extract(model, root, symbol, lattice, cutoff, size=3):
    """Keep fixed reference volumes and identical displacement magnitudes."""
    folder = root / symbol
    folder.mkdir(parents=True, exist_ok=True)
    cell = Structure(
        (1 - np.eye(3)) * (lattice / 2), [symbol] * 2, [[0, 0, 0], [0.25] * 3]
    )
    cell.to_poscar(folder / "POSCAR")
    engine = AnharmonicEngine(
        cell,
        model,
        supercell_matrix=[size] * 3,
        auto_relax=False,
        pair_cutoff=cutoff,
        disp_step=0.01,
        ifc2_disp=0.01,
        displacement_symmetry=True,
        asr_mode="iterative",
        asr_tol=1e-8,
        asr_iters=50,
        checkpoint_interval=10,
        checkpoint_file=str(folder / "third.json"),
        resume_calc=True,
    )
    third, pre, post = engine.extract_ifc3()
    fc = engine._ensure_harmonic_fc2()
    fc.supercell.to_poscar(folder / "SPOSCAR")
    np.savez_compressed(
        folder / "force_constants.npz",
        fc2=fc.ifc,
        fc3=third,
        shifts=fc.r_lattice_shifts,
        idx=fc.prim_indices,
    )
    settings = dict(
        symbol=symbol,
        size=size,
        lattice=lattice,
        cutoff=cutoff,
        drift_before=pre,
        drift_after=post,
        head=model.dataset_type,
        model_sha256=hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest(),
    )
    (folder / "settings.json").write_text(json.dumps(settings, indent=2))


if __name__ == "__main__":
    torch.set_num_threads(2)
    potential = MACEPotential(sys.argv[1], dataset_type="Default")
    size = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    for args in [("Si", 5.431, 2.6), ("C", 3.567, 1.85)]:
        extract(potential, Path(sys.argv[2]), *args, size=size)
