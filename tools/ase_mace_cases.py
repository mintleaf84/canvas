"""Single-head CPU MACE parity on tiny independent configurations."""

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np


HEAD = "Default"
MODES = {"serial": (1, 1), "batch": (1, 3), "worker_batch": (2, 2)}


def _model_path():
    local = Path(__file__).resolve().parents[1] / "models" / "mace_model.model"
    return Path(os.environ.get("CANVAS_ASE_MACE_MODEL", str(local))).expanduser().resolve(strict=True)


def _systems():
    """Different graph sizes, two species and repeated basis with changed PBC."""
    first = np.array([[5.4, 0, 0], [.26, 5.1, 0], [.58, -.14, 5.6]])
    slab = np.array([[5.2, 0, 0], [.35, 5.4, 0], [0, 0, 13.]])
    periodic = (True, True, True)
    return (
        (["Si", "Si"], [[.24, .38, .44], [2.03, 1.82, 1.61]], first, periodic),
        (["Si", "Si"], [[.23, .42, 6.01], [2.02, 1.71, 6.15]], slab, (True, True, False)),
        (["Al", "Al", "Al"], [[.41, .23, .59], [2.29, 1.79, .26], [1.78, .64, 2.46]], first, periodic),
        (["Si", "Si", "Si", "Si"], [[.30, .43, .25], [2.01, 1.73, 1.52],
            [1.51, 3.19, 3.02], [3.26, 2.91, .61]], 6.1*np.eye(3), periodic),
    )


def _values(energy, forces, stress):
    return {"energy_ev": float(energy), "forces_ev_a": forces, "stress_ev_a3": stress}


def _mace_batch(provider, directory):
    import torch

    torch.set_num_threads(1)
    path = _model_path()
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    fixtures = _systems()
    audit = {
        "model_path": str(path), "model_sha256": digest, "head": HEAD,
        "device": "cpu", "dtype": "float64", "force_evaluations": 0,
        "ase_version": importlib.metadata.version("ase"),
        "mace_version": importlib.metadata.version("mace-torch"),
        "torch_version": torch.__version__, "structures": [len(row[0]) for row in fixtures],
        "seconds_by_route": {},
    }
    result = {"model_sha256": digest, "head": HEAD}
    try:
        now = perf_counter()
        if provider == "ase":
            # MACE 0.3.16 calls this helper, absent from the installed torch 2.2.2.
            # The uncompiled reference uses no compiler, so process-local False is exact.
            compatibility = not hasattr(torch.compiler, "is_compiling")
            if compatibility:
                torch.compiler.is_compiling = lambda: False
            audit["torch_eager_compat_shim"] = compatibility
            from ase import Atoms
            from mace.calculators import MACECalculator

            calculator = MACECalculator(model_paths=str(path), device="cpu", default_dtype="float64", head=HEAD)
            if calculator.head != HEAD:
                raise AssertionError(f"Unexpected MACE reference head {calculator.head!r}")
            scalar = []
            for species, xyz, cell, pbc in fixtures:
                atoms = Atoms(species, positions=xyz, cell=cell, pbc=pbc, calculator=calculator)
                scalar.append(_values(atoms.get_potential_energy(), atoms.get_forces(),
                                      atoms.get_stress(voigt=False) if all(pbc) else None))
                audit["force_evaluations"] += 1
            forces = [row["forces_ev_a"] for row in scalar]
            result.update(scalar=scalar, **{mode: forces for mode in MODES})
            audit["seconds_by_route"]["ase_scalar_with_model_load"] = perf_counter() - now
        else:
            from canvas.core.execution import force_evaluator
            from canvas.core.structure import Structure
            from canvas.potentials import get_potential

            calculator = get_potential("mace", model_path=path, device="cpu", dtype="float64", dataset_type=HEAD)
            structures = [Structure(cell, species, xyz, coords_are_cartesian=True, pbc=pbc, backend="native")
                          for species, xyz, cell, pbc in fixtures]
            scalar = []
            for structure in structures:
                scalar.append(_values(*calculator.compute(structure, compute_stress=all(structure.pbc))))
                audit["force_evaluations"] += 1
            audit["seconds_by_route"]["canvas_scalar_with_model_load"] = perf_counter() - now
            result["scalar"] = scalar
            for name, (workers, batch) in MODES.items():
                now = perf_counter()
                with force_evaluator(calculator, {"num_workers": workers, "inference_batch": batch,
                                                  "cpu_threads": 1}) as evaluate:
                    result[name] = list(evaluate(structures))
                audit["force_evaluations"] += len(structures)
                audit["seconds_by_route"][name] = perf_counter() - now
    finally:
        (directory/"metrics.json").write_text(json.dumps(audit, indent=2) + "\n")
    return result


CASES = [
    ("mace-cpu-scalar-batch-workers",
     "MACEPotential.compute / force_evaluator serial, batch, two workers",
     "ase.Atoms / mace.calculators.MACECalculator CPU float64, fixed model and head",
     "ASE-shared-MACE-backend", "energies, ordered forces, fully periodic Cauchy stresses",
     "eV, eV/Å, eV/Å³", 1e-8, 1e-7, _mace_batch),
]
