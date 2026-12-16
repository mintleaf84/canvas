"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Equation of State (EOS) Package Interfaces.
"""

from __future__ import annotations

from canvas.eos.engine import EOSEngine
from canvas.eos.models import (
    EOS_REGISTRY,
    birch_murnaghan,
    eos_anton_schmidt_energy,
    eos_anton_schmidt_pressure,
    eos_bm3_energy,
    eos_bm3_pressure,
    eos_bm4_energy,
    eos_bm4_pressure,
    eos_murnaghan_energy,
    eos_murnaghan_pressure,
    eos_parabolic_energy,
    eos_parabolic_pressure,
    eos_poirier_tarantola_energy,
    eos_poirier_tarantola_pressure,
    eos_sj_energy,
    eos_sj_pressure,
    eos_vinet_energy,
    eos_vinet_pressure,
    fit_sjeos,
    get_eos_bounds,
    get_eos_initial_guess,
    vinet,
)
from canvas.eos.plotter import EOSPlotter, plot_eos
from canvas.eos.result import EOSResult
from canvas.eos.schema import (
    DEFAULT_EOS_PARAMS,
    EOS_ALIASES,
    EOS_SPECS,
    MODEL_NAME_ALIASES,
    SPECS,
    TASK_DESCRIPTION,
    TASK_NAME,
    generate_template,
    resolve_eos_params,
)

__all__ = [
    # Task Discovery & Schema
    "TASK_NAME",
    "TASK_DESCRIPTION",
    "EOS_SPECS",
    "SPECS",
    "DEFAULT_EOS_PARAMS",
    "EOS_ALIASES",
    "MODEL_NAME_ALIASES",
    "resolve_eos_params",
    "generate_template",
    # Core Engine, Result & Plotter
    "EOSEngine",
    "EOSResult",
    "EOSPlotter",
    "plot_eos",
    # Analytical Models & Priors
    "EOS_REGISTRY",
    "birch_murnaghan",
    "vinet",
    "fit_sjeos",
    "get_eos_initial_guess",
    "get_eos_bounds",
    "eos_parabolic_energy",
    "eos_parabolic_pressure",
    "eos_murnaghan_energy",
    "eos_murnaghan_pressure",
    "eos_bm3_energy",
    "eos_bm3_pressure",
    "eos_bm4_energy",
    "eos_bm4_pressure",
    "eos_vinet_energy",
    "eos_vinet_pressure",
    "eos_poirier_tarantola_energy",
    "eos_poirier_tarantola_pressure",
    "eos_sj_energy",
    "eos_sj_pressure",
    "eos_anton_schmidt_energy",
    "eos_anton_schmidt_pressure",
]