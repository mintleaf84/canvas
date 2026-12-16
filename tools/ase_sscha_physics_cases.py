"""Analytic harmonic fixed-point validation for the SSCHA workflow."""

import json

import numpy as np

from ase_zero_analysis_cases import _sscha_covariance, _three_atom_ifc, _three_atom_structure


def _harmonic_fixed_point(provider, directory):
    if provider == "ase":
        reference = _sscha_covariance(provider, directory)
        return {"initial_frequencies": reference["frequencies"], "final_frequencies": reference["frequencies"],
                "fc2": reference["ifc2"], "fc3": reference["harmonic_ifc3"], "converged": True}

    from canvas.core.builder import StructureBuilder
    from canvas.phonon.force_constants import StrictForceConstants
    from canvas.sscha.engine import SSCHAEngine

    hessian, _ = _three_atom_ifc()
    primitive = _three_atom_structure()
    sc, ids, shifts = StructureBuilder.make_supercell(primitive, [1, 1, 1])
    matrix = np.eye(3, dtype=int)
    reference = sc.cartesian_coords.copy()
    baseline = StrictForceConstants(primitive, sc, matrix, ids, shifts, hessian)
    audit = {"calculator_calls": 0, "force_evaluations": 0, "stress_evaluations": 0, "max_force_ev_a": 0.}

    class HarmonicPath:
        def compute(self, structure):
            displacement = structure.cartesian_coords - reference
            gradient = np.einsum("iajb,jb->ia", hessian, displacement)
            audit["calculator_calls"] += 1
            audit["force_evaluations"] += 1
            audit["max_force_ev_a"] = max(audit["max_force_ev_a"], np.linalg.norm(gradient, axis=1).max())
            return .5*np.sum(displacement*gradient), -gradient, np.zeros((3, 3))

    try:
        result = SSCHAEngine(primitive, HarmonicPath(), {
            "auto_relax": False, "supercell_matrix": [1, 1, 1], "temperature_k": 325.,
            "num_samples": 40, "max_iters": 3, "mixing_alpha": 1., "extract_fc3": True,
            "calculate_scattering": False, "output_prefix": str(directory/"sscha"),
        }, fc2_0k_data=baseline).run()
    finally:
        (directory/"metrics.json").write_text(json.dumps(audit, indent=2) + "\n")
    return {"initial_frequencies": result.freqs_0k_thz, "final_frequencies": result.freqs_sscha_thz,
            "fc2": result.fc2_sscha_data.ifc, "fc3": result.ifc3_compact, "converged": result.converged}


CASES = [
    ("sscha-harmonic-fixed-point", "SSCHAEngine.run",
     "closed-form three-atom harmonic path",
     "analytic", "trial and converged spectra, canonical IFC2 layout and zero harmonic IFC3",
     "THz; eV/Å²; eV/Å³", 1e-10, 1e-7, _harmonic_fixed_point),
]
