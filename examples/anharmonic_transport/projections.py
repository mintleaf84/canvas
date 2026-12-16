"""Validate independent IFC projections using external symmetry operations."""

import itertools
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from phono3py.phonon3.fc3 import (
    set_permutation_symmetry_compact_fc3,
    set_translational_invariance_compact_fc3,
)
from phonopy.harmonic.force_constants import (
    set_permutation_symmetry,
    set_translational_invariance,
    symmetrize_force_constants_by_space_group,
)
from phonopy.structure.symmetry import Symmetry

from canvas.anharmonic import AnharmonicEngine, AnharmonicTripletEngine
from canvas.phonon.tdep import TDEPEngine
from canvas.potentials.lennard_jones import LennardJonesPotential
from compare import load


def cubic(folder, harmonic, primitive, ids):
    """Use unsymmetrized compact FD rows with a fixed, asymmetric perturbation."""
    raw = np.load(folder / "reduced.npz")["ifc3"]
    raw[0, 2, 0, 1, 1, 0] += 0.01
    data = raw.transpose(0, 2, 4, 1, 3, 5)[:, ids][:, :, ids]
    asr = data.copy(order="C")
    set_translational_invariance_compact_fc3(asr, primitive)
    output = []
    for enforce, permutations in itertools.product((False, True), repeat=2):
        reference = (asr if enforce else data).copy(order="C")
        if permutations:
            set_permutation_symmetry_compact_fc3(reference, primitive)
        mode = "iterative" if enforce else "none"
        engine = AnharmonicEngine(
            harmonic.primitive,
            None,
            auto_relax=False,
            calculate_scattering=False,
            asr_mode=mode,
            asr_iters=100,
            asr_tol=1.0e-11,
            s3_symmetrize=permutations,
        )
        engine.supercell = harmonic.supercell
        engine.prim_indices = harmonic.prim_indices
        engine.r_shifts = harmonic.r_lattice_shifts
        engine.ref_sc_indices = AnharmonicTripletEngine.get_home_cell_sc_indices(
            harmonic.primitive.num_atoms,
            harmonic.supercell.num_atoms,
            engine.prim_indices,
            engine.r_shifts,
        )
        actual, before, after = engine._project_ifc3(raw.copy())
        actual = actual.transpose(0, 2, 4, 1, 3, 5)[:, ids][:, :, ids]
        np.testing.assert_allclose(actual, reference, rtol=0, atol=1.0e-10)
        if enforce:
            assert after <= 1.0e-11
        if not enforce and not permutations:
            np.testing.assert_array_equal(actual, data)
        output.append(
            dict(
                asr_mode=mode,
                s3_symmetrize=permutations,
                drift_before=before,
                drift_after=after,
                canvas_peak=abs(actual).max(),
                phono3py_peak=abs(reference).max(),
                max_absolute_error=abs(actual - reference).max(),
            )
        )
    return output


def fitted_ifc2(harmonic, sc, ids, potential, temp):
    """Fit identical samples twice and compare with an external dense projection."""
    kwargs = dict(
        supercell_matrix=[3] * 3,
        baseline_fc=harmonic,
        temperature_k=temp,
        asr_mode="none",
    )
    raw = TDEPEngine(harmonic.primitive, potential, **kwargs, tdep_symmetrize=False)
    sym = TDEPEngine(harmonic.primitive, potential, **kwargs, tdep_symmetrize=True)
    coords, forces = raw.sample_stochastic_configurations(
        num_samples=16, random_seed=18
    )
    delta = coords - raw.supercell.cartesian_coords
    original = raw.fit_force_constants(delta, forces).ifc
    projected = sym.fit_force_constants(delta, forces).ifc

    def full(tensor):
        n = len(ids)
        h = sym._expand_ifc(tensor).reshape(n, 3, n, 3).transpose(0, 2, 1, 3)
        return np.ascontiguousarray(h[ids][:, ids])

    # Compare the existing IFC2 pair and sum constraints independently of
    # the TDEP space-group projection on the very same fitted tensor.
    perturbed = original.copy()
    perturbed[0, 0, 0, 1] += 0.01
    reference = full(perturbed)
    set_permutation_symmetry(reference)
    set_translational_invariance(reference)
    checks = []
    for mode in ("none", "simple", "iterative", "reciprocal"):
        fc = replace(harmonic, ifc=perturbed.copy())
        fc.apply_asr(mode)
        expected = full(perturbed) if mode == "none" else reference
        measured = full(fc.ifc)
        np.testing.assert_allclose(measured, expected, rtol=0, atol=1.0e-10)
        if mode == "none":
            np.testing.assert_array_equal(fc.ifc, perturbed)
        checks.append(
            dict(
                asr_mode=mode,
                drift_before=abs(perturbed.sum(axis=2)).max(),
                drift_after=abs(fc.ifc.sum(axis=2)).max(),
                canvas_peak=abs(measured).max(),
                phonopy_peak=abs(expected).max(),
                max_absolute_error=abs(measured - expected).max(),
            )
        )

    reference = full(original)
    actual = full(projected)
    group = Symmetry(sc)
    assert abs(actual - reference).max() > 1.0e-6
    symmetrize_force_constants_by_space_group(reference, sc.cell, group)
    np.testing.assert_allclose(actual, reference, rtol=0, atol=1.0e-10)
    return checks, dict(
        temperature_k=temp,
        samples=16,
        seed=18,
        original_peak=abs(original).max(),
        max_change=abs(original - projected).max(),
        canvas_peak=abs(actual).max(),
        phonopy_peak=abs(reference).max(),
        max_absolute_error=abs(actual - reference).max(),
        compact_operations=sym.diagnostics["compatible_symmetry_operations"],
        full_operations=len(group.atomic_permutations),
    )


def run(root):
    """Use independent Si and Ar finite-displacement archives."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "anharmonic_si"))
    from si import Silicon

    for name, temp in (("Si", 300.0), ("Ar", 8.0)):
        folder = root / "ifcs" / name
        with np.load(folder / "ifcs.npz") as data:
            ids = data["ids"]
        solver, p = load(root, name, "reduced", [3] * 3, [temp], 0.3)
        checks = cubic(folder, solver.fc2, p.primitive, ids)
        potential = Silicon(3) if name == "Si" else LennardJonesPotential(cutoff=4.5)
        try:
            pair, fit = fitted_ifc2(solver.fc2, p.supercell, ids, potential, temp)
        finally:
            if name == "Si":
                potential.engine.close()
        result = dict(ifc2=pair, ifc3=checks, tdep=fit)
        print(name, result, flush=True)
        (root / f"{name}_projections.json").write_text(
            json.dumps(result, indent=2) + "\n"
        )


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
