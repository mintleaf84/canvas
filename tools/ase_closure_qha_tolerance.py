"""Independent QHA comparison across two Hermitian drift thresholds."""

import warnings
from unittest.mock import patch

import numpy as np

from ase_schema_spectral_more_cases import (
    H_THZ_EV, QHA_SPRINGS, ToyQHA, _frequencies, _synthetic_energy,
)


def qha_hermiticity(provider, directory):
    """Isolate solver drift diagnostics without altering the Hermitian eigenvalues."""
    volume = 21.3
    grid = (4, 4, 4)
    # The triangle inequality bounds the relative Hermitian defect by two.
    thresholds = (5e-5, 2.1)
    if provider == "ase":
        from ase.dft.kpoints import monkhorst_pack

        eigenfrequencies = _frequencies(monkhorst_pack(grid), 39.95, QHA_SPRINGS)
        zero_point_energy = .5 * H_THZ_EV * eigenfrequencies.sum() / np.prod(grid)
        energy = _synthetic_energy(
            "murnaghan", volume * np.linspace(.93, 1.07, 7),
        ) + zero_point_energy
        return {"diagnostic": [True, False], "free_energy": [energy, energy]}

    from canvas.core.structure import Structure
    from canvas.phonon.engine import PhononEngine
    from canvas.qha.engine import QHAEngine

    primitive = Structure(
        np.cbrt(volume) * np.eye(3), ["Ar"], [[0., 0., 0.]], backend="native",
    )
    extract = PhononEngine.extract_ifc

    def biased_image(engine):
        fc = extract(engine)
        shifts = np.rint(fc.r_lattice_shifts @ np.linalg.inv(fc.primitive.lattice))
        plus = np.flatnonzero((shifts[:, 0] % 3 == 1) & (shifts[:, 1:] % 3 == 0).all(1))
        minus = np.flatnonzero((shifts[:, 0] % 3 == 2) & (shifts[:, 1:] % 3 == 0).all(1))
        assert plus.size == minus.size == 1, shifts
        fc.ifc[0, 0, plus, 0] += .006
        fc.ifc[0, 0, minus, 0] -= .006
        return fc

    result = {"diagnostic": [], "free_energy": []}
    for index, tolerance in enumerate(thresholds):
        settings = {
            "eos_model": "murnaghan", "relax_atoms": False, "strain_range": .07,
            "num_volumes": 7, "temp_min": 0., "temp_max": 150., "temp_step": 150.,
            "supercell_matrix": [3, 3, 3], "qpoint_mesh": list(grid),
            "qpoint_shift": [.5]*3, "smearing_method": "gaussian",
            "smearing_width": .04, "asr_type": "none", "hermitian_tol": tolerance,
            "output_prefix": f"qha-threshold-{index}",
        }
        with patch.object(PhononEngine, "extract_ifc", biased_image), \
                warnings.catch_warnings(record=True) as diagnostics:
            warnings.simplefilter("always")
            thermal = QHAEngine(primitive, ToyQHA("murnaghan"), settings).run()
        result["diagnostic"].append(any(
            "raw non-Hermitian drift" in str(warning.message) for warning in diagnostics
        ))
        result["free_energy"].append(thermal.fv_surface[:, 0])
    return result


CASES = [
    ("closure.qha-hermiticity", "canvas.qha.engine.QHAEngine",
     "ASE mesh; analytic Hermitian chain spectrum and zero-point free energy",
     "analytic", "diagnostic threshold and invariant free energy across seven volumes",
     "eV/cell", 2e-7, 1e-7, qha_hermiticity),
]
CASE_OPTIONS = {
    "closure.qha-hermiticity": (("qha", "hermitian_tol", "parameter"),),
}


def sscha_asr_budget(provider, directory):
    """Check the stochastic IFC3 projector's actual one- and four-step results."""
    if provider == "ase":
        mean = np.full(3, 1/3)
        zero_sum = np.eye(3)[0] - mean
        ground = np.einsum("i,j,k->ijk", zero_sum, zero_sum, zero_sum)
        residual = (np.einsum("i,j,k->ijk", mean, zero_sum, zero_sum)
                    + np.einsum("i,j,k->ijk", zero_sum, mean, zero_sum)
                    + np.einsum("i,j,k->ijk", zero_sum, zero_sum, mean))
        return [ground + residual/3**budget for budget in (1, 4)]

    from ase_schema_lattice_followup_cases import HarmonicPath
    from ase_zero_analysis_cases import _three_atom_ifc, _three_atom_structure
    from canvas.core.builder import StructureBuilder
    from canvas.phonon.force_constants import StrictForceConstants
    from canvas.sscha.engine import SSCHAEngine, StochasticFCExtractor

    hessian, _ = _three_atom_ifc()
    prim = _three_atom_structure()
    sc, ids, shifts = StructureBuilder.make_supercell(prim, [1, 1, 1])
    trial = StrictForceConstants(prim, sc, np.eye(3, dtype=int), ids, shifts, hessian)
    tensor = np.zeros((3, 3, 3, 3, 3, 3))
    tensor[0, 0, 0, 0, 0, 0] = 1.
    outputs = []
    for budget in (1, 4):
        params = {
            "auto_relax": False, "supercell_matrix": [1, 1, 1], "num_samples": 18,
            "max_iters": 2, "temperature_k": 325., "extract_fc3": True,
            "output_prefix": f"asr-budget-{budget}", "asr_iters": budget,
            "seed": 868, "freq_conv_tol": 1e-6,
        }
        with patch.object(StochasticFCExtractor, "extract_fc3_compact", return_value=tensor):
            result = SSCHAEngine(prim, HarmonicPath(sc.cartesian_coords, hessian),
                                 params, fc2_0k_data=trial).run()
        outputs.append(result.ifc3_compact[:, 0, :, 0, :, 0])
    return outputs


CASES.append(
    ("closure.sscha-asr-budget", "canvas.sscha.engine.SSCHAEngine",
     "closed-form successive projection of a basis rank-one third-order tensor",
     "analytic", "actual projected tensor under one and four iterations",
     "eV/Å³", 2e-12, 1e-10, sscha_asr_budget)
)
CASE_OPTIONS["closure.sscha-asr-budget"] = (("sscha", "asr_iters", "parameter"),)
