"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.tensile.schema
Author: CANVAS Core Development Team

================================================================================
MODULE FUNCTIONALITY & ARCHITECTURAL SPECIFICATIONS:
================================================================================
1. Autonomous Discovery Metadata:
   - Exports TASK_NAME and TASK_DESCRIPTION for dynamic CLI catalog reflection.

2. Canonical Two-Word Parameter Conventions & Precondition Contracts:
   - Standardizes on lattice_dim, deformation_mode, max_strain, strain_step,
     force_tol, max_iters, random_seed, resume_calc, output_report, output_plot, etc.
   - Categorizes parameters into logical physical sub-domains with explicit
     activation conditions ('Active only when ...') directly in descriptions.

3. Unambiguous Multi-Modal Deformation Taxonomy:
   - Uniaxial Tensile  : 'x', 'y', 'z'
   - Biaxial Tensile   : 'xy', 'yz', 'xz'
   - Triaxial/Hydro    : 'xyz' (and legacy alias 'hydrostatic')
   - Simple Shear      : 'shear_xy', 'shear_yz', 'shear_xz'

4. Strict Compliance with AtomSelector (canvas.core.selector):
   - Integrates declarative string specifications (select_atoms, select_species,
     select_x_range, select_y_range, select_z_range) to allow selective ionic
     relaxation, boundary clamping, or localized stochastic perturbation.

5. Quasi-Static Mechanical Loading & Poisson Transverse Relaxation:
   - Evaluates true/engineering stress-strain deformation responses under uniaxial,
     biaxial, triaxial, or shear deformation.
   - Damped iterative transverse dimension relaxation enforcing true uniaxial/biaxial
     stress boundary conditions (sigma_{perp} -> 0).
   - Injects Gaussian stochastic coordinate perturbations in real-space Angstroms
     to break bifurcation symmetry and trigger theoretical yielding.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import numpy as np

from canvas.io.schema import (
    ParamSpec,
    specs_to_aliases,
    specs_to_defaults,
)

# Autonomous discovery metadata for dynamic CLI catalog reflection
TASK_NAME: str = "tensile"
TASK_ALIASES = ('shear', 'stress_strain', 'deformation')
TASK_DESCRIPTION: str = "Ideal tensile/shear strength and stress-strain deformation curve"

# ==============================================================================
# Canonical Parameter Specifications for Quasi-Static Tensile/Shear Deformations
# ==============================================================================

TENSILE_SPECS: List[ParamSpec] = [
    # --------------------------------------------------------------------------
    # Category 1: Continuum Dimensionality & Loading Mode
    # --------------------------------------------------------------------------
    ParamSpec(
        name="output_prefix",
        default="CANVAS",
        type=str,
        aliases=("prefix",),
        section="TENSILE",
        category="1. Continuum Dimensionality & Loading Mode",
        description="Prefix prepended to generated stress-strain curves, logs, and plots.",
        is_path=True,
    ),
    ParamSpec(
        name="lattice_dim",
        default=None,
        type=str,
        choices=["3d", "2d", "1d", "auto", None],
        aliases=("dimension", "dim", "spatial_dim"),
        section="TENSILE",
        category="1. Continuum Dimensionality & Loading Mode",
        description="Dimensionality of material continuum ('3d', '2d', '1d', or leave 'none'/'auto' for automatic detection).",
    ),
    ParamSpec(
        name="deformation_mode",
        default="x",
        type=str,
        choices=[
            "x", "y", "z",
            "xy", "yz", "xz",
            "xyz",
            "shear_xy", "shear_yz", "shear_xz",
        ],
        aliases=("mode", "tensile_direction", "direction", "axis"),
        section="TENSILE",
        category="1. Continuum Dimensionality & Loading Mode",
        description=(
            "Principal loading mode: uniaxial ('x','y','z'), biaxial ('xy','yz','xz'), "
            "triaxial/hydrostatic ('xyz'), or simple shear ('shear_xy','shear_yz','shear_xz')."
        ),
    ),

    # --------------------------------------------------------------------------
    # Category 2: Engineering Strain Schedule & Convergence Criteria
    # --------------------------------------------------------------------------
    ParamSpec(
        name="max_strain",
        default=0.30,
        type=float,
        aliases=("strain_max",),
        section="TENSILE",
        category="2. Strain Schedule & Convergence Criteria",
        description="Maximum engineering/shear strain target for deformation testing (e.g., 0.30 = 30% deformation).",
    ),
    ParamSpec(
        name="strain_step",
        default=0.005,
        type=float,
        aliases=("d_eps", "step_size"),
        section="TENSILE",
        category="2. Strain Schedule & Convergence Criteria",
        description="Incremental engineering/shear strain applied at each quasi-static loading step.",
    ),
    ParamSpec(
        name="force_tol",
        default=1e-4,
        type=float,
        aliases=("fmax", "tol", "force_tolerance"),
        section="TENSILE",
        category="2. Strain Schedule & Convergence Criteria",
        description="Atomic force residual convergence tolerance (eV/Angstrom) at each strained state.",
    ),
    ParamSpec(
        name="max_iters",
        default=250,
        type=int,
        aliases=("maxiter", "max_steps"),
        section="TENSILE",
        category="2. Strain Schedule & Convergence Criteria",
        description="Maximum relaxation iterations permitted per quasi-static strain increment.",
    ),

    # --------------------------------------------------------------------------
    # Category 3: Transverse Poisson Stress Relaxation Engine
    # --------------------------------------------------------------------------
    ParamSpec(
        name="relax_transverse",
        default=True,
        type=bool,
        aliases=("transverse", "relax_trans"),
        section="TENSILE",
        category="3. Transverse Poisson Stress Relaxation",
        description="Relax transverse lattice dimensions to maintain true uniaxial/biaxial stress boundary conditions.",
    ),
    ParamSpec(
        name="transverse_damping",
        default=0.20,
        type=float,
        aliases=("trans_damping", "damping"),
        section="TENSILE",
        category="3. Transverse Poisson Stress Relaxation",
        description="Under-relaxation damping coefficient for iterative transverse strain updates. [Active only when relax_transverse=True].",
    ),
    ParamSpec(
        name="effective_modulus",
        default=800.0,
        type=float,
        aliases=("youngs_modulus", "modulus"),
        section="TENSILE",
        category="3. Transverse Poisson Stress Relaxation",
        description="Estimated effective Young's/bulk modulus (GPa) governing Poisson adjustment steps. [Active only when relax_transverse=True].",
    ),
    ParamSpec(
        name="max_trans_cycles",
        default=20,
        type=int,
        aliases=("trans_cycles", "max_cycles"),
        section="TENSILE",
        category="3. Transverse Poisson Stress Relaxation",
        description="Maximum iterative transverse stress relaxation sub-cycles per strain point. [Active only when relax_transverse=True].",
    ),
    ParamSpec(
        name="transverse_stress_tol",
        default=0.05,
        type=float,
        aliases=("stress_tol", "trans_stress_tol"),
        section="TENSILE",
        category="3. Transverse Poisson Stress Relaxation",
        description="Target threshold for transverse Cauchy stress convergence (GPa). [Active only when relax_transverse=True].",
    ),

    # --------------------------------------------------------------------------
    # Category 4: Stochastic Symmetry Breaking & Trajectory Kinematics
    # --------------------------------------------------------------------------
    ParamSpec(
        name="noise_amplitude",
        default=0.0,
        type=float,
        aliases=("perturbation", "noise"),
        section="TENSILE",
        category="4. Symmetry Breaking & Trajectory Kinematics",
        description="Gaussian random Cartesian coordinate displacement amplitude (Angstroms) to trigger plastic yielding.",
    ),
    ParamSpec(
        name="random_seed",
        default=42,
        type=int,
        aliases=("seed",),
        section="TENSILE",
        category="4. Symmetry Breaking & Trajectory Kinematics",
        description="Random seed for reproducible stochastic coordinate perturbation. [Active only when noise_amplitude > 0.0].",
    ),
    ParamSpec(
        name="unwrap_positions",
        default=False,
        type=bool,
        aliases=("unwrap",),
        section="TENSILE",
        category="4. Symmetry Breaking & Trajectory Kinematics",
        description="Unwrap atomic Cartesian coordinates across periodic boundaries in output trajectory.",
    ),

    # --------------------------------------------------------------------------
    # Category 5: Declarative AtomSelector Region & Species Constraints
    # --------------------------------------------------------------------------
    ParamSpec(
        name="select_atoms",
        default=None,
        type=str,
        aliases=("atoms", "target_atoms", "relax_atoms"),
        section="TENSILE",
        category="5. Selective Region & Species Constraints",
        description=(
            "Declarative AtomSelector expression (1-based ranges/indices/elements; ',' union, ';' multi-group) "
            "specifying mobile/relaxable atoms during deformation (unselected atoms remain clamped in fractional space)."
        ),
    ),
    ParamSpec(
        name="select_species",
        default=None,
        type=str,
        aliases=("species", "elements", "relax_species"),
        section="TENSILE",
        category="5. Selective Region & Species Constraints",
        description="Specific chemical element species expression (e.g., 'Mo, S') for selective relaxation.",
    ),
    ParamSpec(
        name="select_x_range",
        default=None,
        type=str,
        aliases=("x_range",),
        section="TENSILE",
        category="5. Selective Region & Species Constraints",
        description="Real-space Cartesian X coordinate interval 'x_min, x_max' (Angstroms) for selective relaxation.",
    ),
    ParamSpec(
        name="select_y_range",
        default=None,
        type=str,
        aliases=("y_range",),
        section="TENSILE",
        category="5. Selective Region & Species Constraints",
        description="Real-space Cartesian Y coordinate interval 'y_min, y_max' (Angstroms) for selective relaxation.",
    ),
    ParamSpec(
        name="select_z_range",
        default=None,
        type=str,
        aliases=("z_range",),
        section="TENSILE",
        category="5. Selective Region & Species Constraints",
        description="Real-space Cartesian Z coordinate interval 'z_min, z_max' (Angstroms) for selective relaxation.",
    ),

    # --------------------------------------------------------------------------
    # Category 6: Checkpoint Continuation & Output Deliverables
    # --------------------------------------------------------------------------
    ParamSpec(
        name="resume_calc",
        default=False,
        type=bool,
        aliases=("resume", "restart"),
        section="TENSILE",
        category="6. Checkpoint Continuation & Deliverables",
        description="Resume interrupted tensile/shear loading trajectory from local checkpoint.json.",
    ),
    ParamSpec(
        name="output_report",
        default=None,
        type=str,
        aliases=("output_tensile_file", "output_file", "report_file"),
        section="TENSILE",
        category="6. Checkpoint Continuation & Deliverables",
        description="Custom destination path for the formatted stress-strain summary report.",
        is_path=True,
    ),
    ParamSpec(
        name="output_plot",
        default=None,
        type=str,
        aliases=("output_tensile_plot", "plot_file"),
        section="TENSILE",
        category="6. Checkpoint Continuation & Deliverables",
        description="Custom destination path for the generated stress-strain diagnostic PDF/PNG figure.",
        is_path=True,
    ),
]

SPECS: List[ParamSpec] = TENSILE_SPECS

DEFAULT_TENSILE_PARAMS: Dict[str, Any] = specs_to_defaults(TENSILE_SPECS)
TENSILE_ALIASES: Dict[str, str] = specs_to_aliases(TENSILE_SPECS)
_SPEC_MAP: Dict[str, ParamSpec] = {spec.name: spec for spec in TENSILE_SPECS}

_SELECTOR_STR_KEYS = (
    "select_atoms",
    "select_species",
    "select_x_range",
    "select_y_range",
    "select_z_range",
)

# Legacy mode synonym table mapped to canonical deformation_mode tokens
_LEGACY_MODE_MAP: Dict[str, str] = {
    "a": "x",
    "b": "y",
    "c": "z",
    "0": "x",
    "1": "y",
    "2": "z",
    "uniaxial_x": "x",
    "uniaxial_y": "y",
    "uniaxial_z": "z",
    "biaxial": "xy",
    "biaxial_xy": "xy",
    "biaxial_yx": "xy",
    "biaxial_yz": "yz",
    "biaxial_zy": "yz",
    "biaxial_xz": "xz",
    "biaxial_zx": "xz",
    "yx": "xy",
    "zy": "yz",
    "zx": "xz",
    "triaxial": "xyz",
    "hydrostatic": "xyz",
    "isotropic": "xyz",
    "shear": "shear_xy",
    "shear_yx": "shear_xy",
    "shear_zy": "shear_yz",
    "shear_zx": "shear_xz",
}


def _normalize_selector_value(val: Any) -> Optional[str]:
    """
    Normalizes user-supplied AtomSelector arguments (str, list, tuple, or ndarray)
    into a bracket-free string compatible with AtomSelector.resolve_groups()
    and AtomSelector.parse_range().
    """
    if val is None:
        return None
    if isinstance(val, str):
        cleaned = val.strip()
        if not cleaned or cleaned.lower() in ("none", "null"):
            return None
        return cleaned
    if isinstance(val, (list, tuple, np.ndarray)):
        if len(val) == 0:
            return None
        if isinstance(val[0], (list, tuple, np.ndarray)):
            channels = [
                ", ".join(str(item).strip() for item in sub if str(item).strip())
                for sub in val
            ]
            return " ; ".join(ch for ch in channels if ch) or None
        return ", ".join(str(x).strip() for x in val if str(x).strip()) or None
    return str(val).strip()


def resolve_tensile_params(user_params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Normalizes user parameters against tensile defaults, resolves aliases,
    enforces deterministic typing, and validates mechanical loading bounds.
    """
    resolved = DEFAULT_TENSILE_PARAMS.copy()
    if not user_params:
        user_params = {}

    for key, val in user_params.items():
        canonical = TENSILE_ALIASES.get(str(key).strip().lower(), str(key).strip().lower())

        if canonical in _SELECTOR_STR_KEYS:
            resolved[canonical] = _normalize_selector_value(val)

        elif canonical == "deformation_mode":
            if val is None or (isinstance(val, str) and val.strip().lower() in ("none", "null", "")):
                resolved[canonical] = "x"
            else:
                raw_m = str(val).strip().lower()
                mapped_m = _LEGACY_MODE_MAP.get(raw_m, raw_m)
                resolved[canonical] = _SPEC_MAP[canonical].cast(mapped_m)

        elif canonical == "lattice_dim":
            if val is None or (isinstance(val, str) and val.strip().lower() in ("none", "null", "auto", "")):
                resolved[canonical] = None
            else:
                raw_d = str(val).strip().lower()
                if raw_d in ("1", "2", "3"):
                    raw_d = f"{raw_d}d"
                resolved[canonical] = _SPEC_MAP[canonical].cast(raw_d)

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

    # Physical boundary and consistency verification
    if resolved["max_strain"] <= 0.0:
        raise ValueError(
            f"[Tensile Schema] 'max_strain' must be strictly positive (got {resolved['max_strain']})."
        )
    if resolved["strain_step"] <= 0.0:
        raise ValueError(
            f"[Tensile Schema] 'strain_step' must be strictly positive (got {resolved['strain_step']})."
        )
    if resolved["strain_step"] > resolved["max_strain"]:
        raise ValueError(
            f"[Tensile Schema] 'strain_step' ({resolved['strain_step']}) cannot exceed "
            f"'max_strain' ({resolved['max_strain']})."
        )
    if resolved["force_tol"] <= 0.0:
        raise ValueError(
            f"[Tensile Schema] 'force_tol' must be strictly positive (got {resolved['force_tol']})."
        )
    if resolved["effective_modulus"] <= 0.0:
        raise ValueError(
            f"[Tensile Schema] 'effective_modulus' must be positive (got {resolved['effective_modulus']})."
        )
    if not (0.0 < resolved["transverse_damping"] <= 1.0):
        raise ValueError(
            f"[Tensile Schema] 'transverse_damping' must reside in (0.0, 1.0] "
            f"(got {resolved['transverse_damping']})."
        )

    # Backward compatibility bridge for TensileEngine and legacy callers
    resolved["dimension"] = resolved["lattice_dim"]
    resolved["dim"] = resolved["lattice_dim"]
    resolved["mode"] = resolved["deformation_mode"]
    resolved["direction"] = resolved["deformation_mode"]
    resolved["axis"] = resolved["deformation_mode"]
    resolved["fmax"] = resolved["force_tol"]
    resolved["max_steps"] = resolved["max_iters"]
    resolved["maxiter"] = resolved["max_iters"]
    resolved["strain_max"] = resolved["max_strain"]
    resolved["d_eps"] = resolved["strain_step"]
    resolved["seed"] = resolved["random_seed"]
    resolved["transverse"] = resolved["relax_transverse"]
    resolved["output_tensile_file"] = resolved["output_report"]
    resolved["output_tensile_plot"] = resolved["output_plot"]

    return resolved


def generate_template(output_filename: Union[str, Path] = "task.in") -> Path:
    """
    Directly generates a self-documenting configuration template for tensile/shear loading tests.
    """
    from canvas.io.template import generate_template as _generate
    return _generate(task="tensile", output_filename=output_filename, custom_specs=TENSILE_SPECS)


__all__ = [
    "TASK_NAME", "TASK_ALIASES",
    "TASK_DESCRIPTION",
    "TENSILE_SPECS",
    "SPECS",
    "TENSILE_ALIASES",
    "DEFAULT_TENSILE_PARAMS",
    "resolve_tensile_params",
    "generate_template",
]