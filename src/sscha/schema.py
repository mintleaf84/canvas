"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.sscha.schema
Author: CANVAS Core Development Team

================================================================================
MODULE FUNCTIONALITY & ARCHITECTURAL SPECIFICATIONS:
================================================================================
1. Autonomous Discovery Metadata:
   - Exports TASK_NAME and TASK_DESCRIPTION for dynamic CLI introspection
     and global controller task catalog reflection.

2. Canonical Two-Word Parameter Conventions & Precondition Contracts:
   - Enforces uniform 'word1_word2' naming (supercell_matrix, temperature_k,
     num_samples, max_iters, mixing_alpha, freq_conv_tol, relax_positions,
     extract_fc3, calculate_scattering) while preserving legacy aliases.
   - Categorizes parameters into 5 logical physical sub-domains with explicit
     activation conditions ('Active only when ...') directly in descriptions.

3. Quantum Stochastic Self-Consistent Harmonic Approximation (SSOT):
   - Quantum Gaussian displacement ensemble sampling and antithetic pairing.
   - Renormalized finite-temperature second-order force constants (FC2).
   - Route B free-energy gradient minimization (<f>) for internal coordinates.
   - Stochastic third-order interatomic force constant (IFC3) extraction.
   - Direct coupling to 3-phonon Boltzmann Transport Equation (BTE).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np

from canvas.io.schema import (
    ParamSpec,
    specs_to_aliases,
    specs_to_defaults,
)

# Autonomous discovery metadata for dynamic CLI catalog reflection
TASK_NAME: str = "sscha"
TASK_ALIASES = ('scha', 'qsca', 'quantum_phonon')
TASK_DESCRIPTION: str = (
    "Quantum Self-Consistent Harmonic Approximation (SSCHA) for finite-T phonon "
    "renormalization, imaginary mode stabilization, and stochastic anharmonic IFC3."
)

# ==============================================================================
# Canonical Parameter Specifications for Quantum SSCHA Dynamics
# ==============================================================================

SSCHA_SPECS: List[ParamSpec] = [
    # --------------------------------------------------------------------------
    # Category 1: Core Engine & Supercell Construction
    # --------------------------------------------------------------------------
    ParamSpec(
        name="output_prefix",
        default="CANVAS",
        type=str,
        aliases=("prefix", "output_name"),
        section="SSCHA",
        category="1. Core Engine & Supercell Construction",
        description="Prefix prepended to generated SSCHA force constants, summary plots, and reports.",
        is_path=True,
    ),
    ParamSpec(
        name="supercell_matrix",
        default=[3, 3, 3],
        type=list,
        aliases=("supercell", "sc_matrix", "scaling_matrix"),
        section="SSCHA",
        category="1. Core Engine & Supercell Construction",
        description="Diagonal repetitions [Nx, Ny, Nz] or 3x3 expansion matrix for quantum ensemble supercells.",
    ),
    ParamSpec(
        name="auto_relax",
        default=False,
        type=bool,
        aliases=("pre_relax", "opt_first"),
        section="SSCHA",
        category="1. Core Engine & Supercell Construction",
        description="Automatically relax 0 K internal atomic coordinates prior to SSCHA trial initialization.",
    ),
    ParamSpec(
        name="force_tol",
        default=1e-4,
        type=float,
        aliases=("fmax", "ftol", "force_tolerance"),
        section="SSCHA",
        category="1. Core Engine & Supercell Construction",
        description="Atomic force and centroid mean-force convergence tolerance in eV/Angstrom.",
    ),
    ParamSpec(
        name="init_disp_delta",
        default=0.01,
        type=float,
        aliases=("disp_delta", "init_disp", "finite_disp"),
        section="SSCHA",
        category="1. Core Engine & Supercell Construction",
        description="Displacement step in Angstroms for 0 K trial harmonic Hamiltonian initialization.",
    ),
    ParamSpec(
        name="seed",
        default=42,
        type=int,
        aliases=("random_seed", "rng_seed"),
        section="SSCHA",
        category="1. Core Engine & Supercell Construction",
        description="Random seed for Gaussian quantum thermal displacement ensemble sampling.",
    ),
    # --------------------------------------------------------------------------
    # Category 2: Route A (Self-Consistent Quantum Ensemble Sampling)
    # --------------------------------------------------------------------------
    ParamSpec(
        name="temperature_k",
        default=300.0,
        type=float,
        aliases=("temperature", "temp", "t"),
        section="SSCHA",
        category="2. Route A (Self-Consistent Quantum Ensemble Sampling)",
        description="Target thermodynamic temperature in Kelvin for Bose-Einstein thermal/quantum variance.",
    ),
    ParamSpec(
        name="num_samples",
        default=100,
        type=int,
        aliases=("n_samples", "nsamples", "snapshots"),
        section="SSCHA",
        category="2. Route A (Self-Consistent Quantum Ensemble Sampling)",
        description="Number of supercell displacement configurations sampled per self-consistent iteration.",
    ),
    ParamSpec(
        name="max_iters",
        default=15,
        type=int,
        aliases=("max_iterations", "iters"),
        section="SSCHA",
        category="2. Route A (Self-Consistent Quantum Ensemble Sampling)",
        description="Maximum allowed self-consistent SSCHA iterations.",
    ),
    ParamSpec(
        name="mixing_alpha",
        default=0.40,
        type=float,
        aliases=("alpha", "mixing", "damping"),
        section="SSCHA",
        category="2. Route A (Self-Consistent Quantum Ensemble Sampling)",
        description="Damping parameter (0 < alpha <= 1) for updating effective FC2 between iterations.",
    ),
    ParamSpec(
        name="freq_conv_tol",
        default=0.02,
        type=float,
        aliases=("freq_tol", "tol", "conv_tol"),
        section="SSCHA",
        category="2. Route A (Self-Consistent Quantum Ensemble Sampling)",
        description="Root-mean-square frequency shift convergence tolerance (THz) across all supercell modes.",
    ),
    ParamSpec(
        name="cutoff_freq_thz",
        default=0.05,
        type=float,
        aliases=("cutoff_freq", "cutoff"),
        section="SSCHA",
        category="2. Route A (Self-Consistent Quantum Ensemble Sampling)",
        description="Trial sampling frequency floor (THz) for zero or imaginary internal modes. Positive modes use their own frequencies.",
    ),
    # --------------------------------------------------------------------------
    # Category 3: Route B (Variational Free-Energy Structure Relaxation)
    # --------------------------------------------------------------------------
    ParamSpec(
        name="relax_positions",
        default=False,
        type=bool,
        aliases=("relax_struct", "opt_positions"),
        section="SSCHA",
        category="3. Route B (Variational Free-Energy Structure Relaxation)",
        description="Enable mean atomic position relaxation along free-energy gradient -grad_R F = <f>.",
    ),
    ParamSpec(
        name="lr_positions",
        default=0.02,
        type=float,
        aliases=("lr_pos", "step_positions"),
        section="SSCHA",
        category="3. Route B (Variational Free-Energy Structure Relaxation)",
        description="Step size for internal coordinate updates. [Active only when relax_positions=True].",
    ),
    # --------------------------------------------------------------------------
    # Category 4: Anharmonic IFC3 Extraction & 3-Phonon BTE Coupling
    # --------------------------------------------------------------------------
    ParamSpec(
        name="extract_fc3",
        default=True,
        type=bool,
        aliases=("extract_ifc3", "fc3", "stochastic_fc3"),
        section="SSCHA",
        category="4. Anharmonic IFC3 Extraction & 3-Phonon BTE Coupling",
        description="Extract compact finite-temperature 3rd-order force constants from converged ensemble.",
    ),
    ParamSpec(
        name="asr_iters",
        default=20,
        type=int,
        aliases=("fc3_asr_iters", "asr_max_iters"),
        section="SSCHA",
        category="4. Anharmonic IFC3 Extraction & 3-Phonon BTE Coupling",
        description="Number of iterative projections for 3rd-order acoustic sum rule enforcement.",
    ),
    ParamSpec(
        name="calculate_scattering",
        default=False,
        type=bool,
        aliases=("bte", "scattering", "calc_scattering", "thermal_conductivity"),
        section="SSCHA",
        category="4. Anharmonic IFC3 Extraction & 3-Phonon BTE Coupling",
        description="Solve 3-phonon Boltzmann Transport Equation (BTE) using renormalized FC2 and IFC3.",
    ),
    ParamSpec(
        name="qpoint_mesh",
        default=[10, 10, 10],
        type=list,
        aliases=("q_mesh", "mesh", "kmesh", "qmesh"),
        section="SSCHA",
        category="4. Anharmonic IFC3 Extraction & 3-Phonon BTE Coupling",
        description="Monkhorst-Pack q-point mesh for BTE Brillouin-zone integration. [Active only when calculate_scattering=True].",
    ),
    ParamSpec(
        name="smearing_width",
        default=0.10,
        type=float,
        aliases=("sigma", "smearing"),
        section="SSCHA",
        category="4. Anharmonic IFC3 Extraction & 3-Phonon BTE Coupling",
        description="Gaussian smearing width in THz for 3-phonon delta energy conservation. [Active only when calculate_scattering=True].",
    ),
    # --------------------------------------------------------------------------
    # Category 5: Output Files & Visualization Deliverables
    # --------------------------------------------------------------------------
    ParamSpec(
        name="output_report",
        default=None,
        type=str,
        aliases=("report_file", "output_report_file"),
        section="SSCHA",
        category="5. Output Files & Visualization Deliverables",
        description="Destination path for formatted ASCII SSCHA diagnostic report (defaults to {prefix}_report.txt).",
        is_path=True,
    ),
    ParamSpec(
        name="output_plot",
        default=None,
        type=str,
        aliases=("plot_file", "summary_plot"),
        section="SSCHA",
        category="5. Output Files & Visualization Deliverables",
        description="Destination path for publication 4-panel diagnostic summary PDF (defaults to {prefix}_summary.pdf).",
        is_path=True,
    ),
]

# Additional public controls consumed by the existing engine.
SSCHA_SPECS.extend([
    ParamSpec(
        name='relax_cell', default=False, type=bool,
        section='SSCHA', description='Allow variable-cell mean-structure relaxation.',
    ),
])

SPECS: List[ParamSpec] = SSCHA_SPECS

DEFAULT_SSCHA_PARAMS: Dict[str, Any] = specs_to_defaults(SSCHA_SPECS)
SSCHA_ALIASES: Dict[str, str] = specs_to_aliases(SSCHA_SPECS)
_SPEC_MAP: Dict[str, ParamSpec] = {spec.name: spec for spec in SSCHA_SPECS}


def _parse_3int_list(val: Any, default: Sequence[int] = (3, 3, 3)) -> List[int]:
    """Helper to convert int, string, tuple, or array into a standard 3-integer list."""
    if val is None or (isinstance(val, str) and val.lower() in ("none", "null")):
        return list(default)
    if isinstance(val, (int, np.integer)):
        n = max(1, int(val))
        return [n, n, n]
    if isinstance(val, str):
        cleaned = val.strip("[]() ")
        parts = [int(p) for p in cleaned.replace(",", " ").replace("x", " ").split() if p]
        if len(parts) == 1:
            return [max(1, parts[0])] * 3
        if len(parts) >= 3:
            return [max(1, parts[0]), max(1, parts[1]), max(1, parts[2])]
        return list(default)
    if isinstance(val, (list, tuple, np.ndarray)):
        arr = np.asarray(val).flatten()
        if arr.size == 1:
            return [max(1, int(arr[0]))] * 3
        if arr.size >= 3:
            return [max(1, int(arr[0])), max(1, int(arr[1])), max(1, int(arr[2]))]
    return list(default)


def _parse_supercell_matrix(val: Any, default: Sequence[int]) -> List[Any]:
    """Preserve a full integer row matrix instead of flattening it to repeats.

    The structure builder owns determinant/PBC checks. Off-diagonal entries
    may be negative or zero; clamping them would change A_sc = M @ A_prim.
    Legacy scalar/diagonal parsing retains its existing behavior.
    """
    if isinstance(val, (list, tuple, np.ndarray)):
        array = np.asarray(val)
        if array.shape == (3, 3):
            numeric = np.asarray(val, dtype=np.float64)
            if (
                not np.isfinite(numeric).all()
                or not np.equal(numeric, np.rint(numeric)).all()
                or np.any(numeric < -(2.0**63))
                or np.any(numeric >= 2.0**63)
            ):
                raise ValueError("SSCHA supercell matrix must be finite and integer")
            return numeric.astype(np.int64).tolist()
    return _parse_3int_list(val, default=default)


def resolve_sscha_params(user_params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Normalizes user parameters against SSCHA defaults, resolves aliases,
    standardizes supercell/mesh containers, and enforces deterministic typing.
    """
    resolved = DEFAULT_SSCHA_PARAMS.copy()
    if not user_params:
        user_params = {}

    for key, val in user_params.items():
        canonical = SSCHA_ALIASES.get(str(key).strip().lower(), str(key).strip().lower())

        if canonical == "supercell_matrix":
            resolved[canonical] = _parse_supercell_matrix(
                val, default=DEFAULT_SSCHA_PARAMS[canonical]
            )

        elif canonical == "qpoint_mesh":
            resolved[canonical] = _parse_3int_list(val, default=DEFAULT_SSCHA_PARAMS[canonical])

        elif canonical in _SPEC_MAP:
            spec = _SPEC_MAP[canonical]
            if val is None or (isinstance(val, str) and val.lower() in ("none", "null")):
                resolved[canonical] = None
            else:
                resolved[canonical] = spec.cast(val)

        elif canonical in resolved:
            default_val = resolved[canonical]
            if isinstance(default_val, bool) and not isinstance(val, bool):
                resolved[canonical] = str(val).lower() in ("true", "1", "yes")
            elif isinstance(default_val, int) and not isinstance(val, int):
                resolved[canonical] = int(val)
            elif isinstance(default_val, float) and not isinstance(val, float):
                resolved[canonical] = float(val)
            else:
                resolved[canonical] = val
        else:
            resolved[canonical] = val

    # Strict physical boundary validations
    if not np.isfinite(resolved["force_tol"]) or resolved["force_tol"] <= 0:
        raise ValueError("SSCHA force_tol must be finite and positive")
    if (
        not np.isfinite(resolved["temperature_k"])
        or resolved["temperature_k"] < 0.0
    ):
        raise ValueError(
            "[SSCHA Schema] 'temperature_k' must be finite and non-negative "
            f"(got {resolved['temperature_k']} K)."
        )
    if resolved["num_samples"] < 10:
        raise ValueError(
            f"[SSCHA Schema] 'num_samples' must be >= 10 for statistical validity (got {resolved['num_samples']})."
        )
    if not (0.0 < resolved["mixing_alpha"] <= 1.0):
        raise ValueError(
            f"[SSCHA Schema] Damping parameter 'mixing_alpha' must be in (0, 1] (got {resolved['mixing_alpha']})."
        )
    if (
        not np.isfinite(resolved["freq_conv_tol"])
        or resolved["freq_conv_tol"] <= 0.0
    ):
        raise ValueError(
            "[SSCHA Schema] 'freq_conv_tol' must be finite and strictly positive "
            f"(got {resolved['freq_conv_tol']})."
        )
    if (
        not np.isfinite(resolved["init_disp_delta"])
        or resolved["init_disp_delta"] <= 0.0
    ):
        raise ValueError(
            "[SSCHA Schema] 'init_disp_delta' must be finite and strictly positive "
            f"(got {resolved['init_disp_delta']})."
        )

    # Complete backward-compatibility bridge for legacy keys and aliases
    resolved["temperature"] = resolved["temperature_k"]
    resolved["temp"] = resolved["temperature_k"]
    resolved["q_mesh"] = resolved["qpoint_mesh"]
    resolved["qmesh"] = resolved["qpoint_mesh"]
    resolved["mesh"] = resolved["qpoint_mesh"]
    resolved["supercell"] = resolved["supercell_matrix"]
    resolved["sc_matrix"] = resolved["supercell_matrix"]
    resolved["freq_tol"] = resolved["freq_conv_tol"]
    resolved["alpha"] = resolved["mixing_alpha"]
    resolved["bte"] = resolved["calculate_scattering"]
    resolved["sigma"] = resolved["smearing_width"]

    return resolved


def generate_template(output_filename: Union[str, Path] = "task.in") -> Path:
    """
    Directly generates a self-documenting configuration template for SSCHA calculations.
    """
    from canvas.io.template import generate_template as _generate
    return _generate(task="sscha", output_filename=output_filename, custom_specs=SSCHA_SPECS)


__all__ = [
    "TASK_NAME", "TASK_ALIASES",
    "TASK_DESCRIPTION",
    "SSCHA_SPECS",
    "SPECS",
    "SSCHA_ALIASES",
    "DEFAULT_SSCHA_PARAMS",
    "resolve_sscha_params",
    "generate_template",
]
