"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.eos.schema
Author: CANVAS Core Development Team

================================================================================
MODULE FUNCTIONALITY & ARCHITECTURAL SPECIFICATIONS:
================================================================================
1. Autonomous Discovery Metadata:
   - Exports TASK_NAME and TASK_DESCRIPTION for dynamic CLI catalog reflection.

2. Canonical Two-Word Parameter Conventions & Precondition Contracts:
   - Standardizes on eos_model, strain_range, num_points, relax_atoms, force_tol,
     max_iters, resume_calc, output_report, output_plot, etc.
   - Categorizes parameters into 4 logical physical sub-domains with explicit
     activation conditions ('Active only when ...') directly in descriptions.

3. Analytical Equation of State (EOS) Fitting Engine:
   - Evaluates energy-volume (E-V) curves across volumetric isotropic strains.
   - Fits standard analytical models: Birch-Murnaghan (3rd/4th order), Vinet,
     Murnaghan, Parabolic (Taylor 2nd order), Stabilized Jellium (SJEOS),
     Poirier-Tarantola, and Anton-Schmidt.
   - Evaluates equilibrium volume V_0, bulk modulus B_0, and pressure derivatives.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from canvas.io.schema import (
    ParamSpec,
    specs_to_aliases,
    specs_to_defaults,
)

# Autonomous discovery metadata for dynamic CLI catalog reflection
TASK_NAME: str = "eos"
TASK_ALIASES = ('equation_of_state',)
TASK_DESCRIPTION: str = "Equation of state (EOS) volume-energy curve fitting & bulk modulus"

# ==============================================================================
# Canonical Parameter Specifications for Equation of State (EOS) Calculations
# ==============================================================================

EOS_SPECS: List[ParamSpec] = [
    # --------------------------------------------------------------------------
    # Category 1: Analytical Model & Volumetric Strain Sampling
    # --------------------------------------------------------------------------
    ParamSpec(
        name="output_prefix",
        default="CANVAS",
        type=str,
        aliases=("prefix",),
        section="EOS",
        category="1. Analytical Model & Volumetric Strain Sampling",
        description="Prefix prepended to generated files, tables, and diagnostic plots.",
        is_path=True,
    ),
    ParamSpec(
        name="eos_model",
        default="auto",
        type=str,
        choices=[
            "auto",
            "vinet",
            "bm3",
            "murnaghan",
            "bm4",
            "sj",
            "poirier_tarantola",
            "anton_schmidt",
            "parabolic",
            "taylor",
        ],
        aliases=("model", "eos_type", "type", "eos"),
        section="EOS",
        category="1. Analytical Model & Volumetric Strain Sampling",
        description="EOS analytical formulation ('auto' selects the lowest BIC).",
    ),
    ParamSpec(
        name="strain_range",
        default=0.08,
        type=float,
        aliases=("eos_strain_range", "vol_range", "strain"),
        section="EOS",
        category="1. Analytical Model & Volumetric Strain Sampling",
        description="Volumetric strain amplitude (+/- 0.08 corresponds to +/- 8.0% volume sweep).",
    ),
    ParamSpec(
        name="num_points",
        default=11,
        type=int,
        aliases=("eos_num_points", "sample_points", "npoints"),
        section="EOS",
        category="1. Analytical Model & Volumetric Strain Sampling",
        description="Total number of discrete volume sampling points across the strain range.",
    ),
    ParamSpec(
        name="compare_all",
        default=True,
        type=bool,
        aliases=("benchmark_all", "eval_all"),
        section="EOS",
        category="1. Analytical Model & Volumetric Strain Sampling",
        description="Benchmark and evaluate all analytical EOS equations simultaneously on sampled E-V points.",
    ),

    # --------------------------------------------------------------------------
    # Category 2: Clamped-Volume Internal Ionic Relaxation
    # --------------------------------------------------------------------------
    ParamSpec(
        name="relax_atoms",
        default=True,
        type=bool,
        aliases=("relax", "relax_internal", "eos_relax_atoms"),
        section="EOS",
        category="2. Clamped-Volume Internal Ionic Relaxation",
        description="Relax internal atomic coordinates at each fixed volumetric deformation.",
    ),
    ParamSpec(
        name="force_tol",
        default=1e-3,
        type=float,
        aliases=("fmax", "ftol"),
        section="EOS",
        category="2. Clamped-Volume Internal Ionic Relaxation",
        description="Atomic force convergence criterion for internal ionic relaxation (eV/Angstrom). [Active only when relax_atoms=True].",
    ),
    ParamSpec(
        name="grad_tol",
        default=1e-5,
        type=float,
        section="EOS",
        category="2. Clamped-Volume Internal Ionic Relaxation",
        description="Gradient convergence threshold for atomic coordinate optimization. [Active only when relax_atoms=True].",
    ),
    ParamSpec(
        name="max_iters",
        default=100,
        type=int,
        aliases=("maxiter", "max_steps"),
        section="EOS",
        category="2. Clamped-Volume Internal Ionic Relaxation",
        description="Maximum ionic relaxation iterations permitted per volume state. [Active only when relax_atoms=True].",
    ),

    # --------------------------------------------------------------------------
    # Category 3: Target Pressure Extrapolations & Checkpoint Continuation
    # --------------------------------------------------------------------------
    ParamSpec(
        name="pressure_eval_gpa",
        default=[0.0, 5.0, 10.0, 20.0, 50.0, 100.0],
        type=list,
        aliases=("pressures", "target_pressures"),
        section="EOS",
        category="3. Target Pressure & Checkpoint Continuation",
        description="Target extrapolation pressures (GPa) for equilibrium volume and bulk modulus evaluation.",
    ),
    ParamSpec(
        name="resume_calc",
        default=False,
        type=bool,
        aliases=("resume", "restart"),
        section="EOS",
        category="3. Target Pressure & Checkpoint Continuation",
        description="Resume interrupted EOS calculations from local checkpoint.json file.",
    ),

    # --------------------------------------------------------------------------
    # Category 4: Output Reports & Diagnostic Curves
    # --------------------------------------------------------------------------
    ParamSpec(
        name="output_report",
        default=None,
        type=str,
        aliases=("output_eos_file", "output_file", "report_file"),
        section="EOS",
        category="4. Output Reports & Diagnostic Curves",
        description="Custom destination path for the formatted ASCII EOS summary report.",
        is_path=True,
    ),
    ParamSpec(
        name="output_plot",
        default=None,
        type=str,
        aliases=("output_eos_plot", "plot_file"),
        section="EOS",
        category="4. Output Reports & Diagnostic Curves",
        description="Custom destination path for the diagnostic E-V fitting curves PDF/PNG plot.",
        is_path=True,
    ),
]

SPECS: List[ParamSpec] = EOS_SPECS

DEFAULT_EOS_PARAMS: Dict[str, Any] = specs_to_defaults(EOS_SPECS)
EOS_ALIASES: Dict[str, str] = specs_to_aliases(EOS_SPECS)
_SPEC_MAP: Dict[str, ParamSpec] = {spec.name: spec for spec in EOS_SPECS}

MODEL_NAME_ALIASES: Dict[str, str] = {
    "sjeos": "sj",
    "birchmurnaghan": "bm3",
    "birch_murnaghan": "bm3",
    "birch": "bm3",
    "pouriertarantola": "poirier_tarantola",
    "poirier-tarantola": "poirier_tarantola",
    "antonschmidt": "anton_schmidt",
    "anton-schmidt": "anton_schmidt",
    "taylor": "parabolic",
    "harmonic": "parabolic",
}


def resolve_eos_params(user_params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Normalizes user parameters against EOS defaults, resolves aliases,
    standardizes model names, and enforces deterministic typing.
    """
    resolved = DEFAULT_EOS_PARAMS.copy()
    if user_params:
        for key, val in user_params.items():
            canonical = EOS_ALIASES.get(str(key).strip().lower(), str(key).strip().lower())

            if canonical == "pressure_eval_gpa":
                if isinstance(val, (list, tuple)):
                    resolved[canonical] = [float(p) for p in val]
                elif isinstance(val, str):
                    cleaned = val.strip("[]() ")
                    resolved[canonical] = (
                        [float(p.strip()) for p in cleaned.replace(",", " ").split() if p.strip()]
                        if cleaned
                        else []
                    )
                elif isinstance(val, (int, float)):
                    resolved[canonical] = [float(val)]
                else:
                    resolved[canonical] = val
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

    raw_model = str(resolved.get("eos_model", "auto")).lower().strip()
    resolved["eos_model"] = MODEL_NAME_ALIASES.get(raw_model, raw_model)

    allowed_models = set(_SPEC_MAP["eos_model"].choices)
    if resolved["eos_model"] not in allowed_models:
        raise ValueError(f"Unknown EOS model: {resolved['eos_model']}")
    if resolved["eos_model"] == "bm4" and resolved["num_points"] < 5:
        raise ValueError("BM4 requires at least five distinct volume samples for five parameters")
    if resolved["num_points"] < 4:
        raise ValueError(
            f"[EOS Schema] 'num_points' must be >= 4 for multiparameter EOS fitting (got {resolved['num_points']})."
        )
    if resolved["strain_range"] <= 0.0 or resolved["strain_range"] >= 0.80:
        raise ValueError(
            f"[EOS Schema] 'strain_range' must reside in (0.0, 0.80) (got {resolved['strain_range']})."
        )

    # Backward compatibility bridge for EOS engines & scripts
    resolved["model"] = resolved["eos_model"]
    resolved["eos"] = resolved["eos_model"]
    resolved["num_volumes"] = resolved["num_points"]
    resolved["n_volumes"] = resolved["num_points"]
    resolved["npoints"] = resolved["num_points"]
    resolved["sample_points"] = resolved["num_points"]
    resolved["vol_range"] = resolved["strain_range"]
    resolved["fmax"] = resolved["force_tol"]
    resolved["output_eos_file"] = resolved["output_report"]
    resolved["output_eos_plot"] = resolved["output_plot"]

    return resolved


def generate_template(output_filename: Union[str, Path] = "task.in") -> Path:
    """
    Directly generates a self-documenting configuration template for EOS calculations.
    """
    from canvas.io.template import generate_template as _generate
    return _generate(task="eos", output_filename=output_filename, custom_specs=EOS_SPECS)


__all__ = [
    "TASK_NAME", "TASK_ALIASES",
    "TASK_DESCRIPTION",
    "EOS_SPECS",
    "SPECS",
    "DEFAULT_EOS_PARAMS",
    "EOS_ALIASES",
    "MODEL_NAME_ALIASES",
    "resolve_eos_params",
    "generate_template",
]