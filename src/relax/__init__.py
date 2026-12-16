"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Structural Relaxation and Geometry Optimization Package.
"""

from __future__ import annotations

from canvas.relax.engine import RelaxEngine
from canvas.relax.filter import FrechetCellFilter, UnitCellFilter
from canvas.relax.gradients import SymmetryProjector, get_analytical_gradients
from canvas.relax.optimizer import StructureOptimizer
from canvas.relax.plotter import RelaxPlotter, plot_convergence, plot_relax
from canvas.relax.precon import ExpPrecon, estimate_nearest_neighbor_distance
from canvas.relax.result import RelaxResult
from canvas.relax.schema import (
    DEFAULT_RELAX_PARAMS,
    RELAX_ALIASES,
    RELAX_SPECS,
    SPECS,
    TASK_DESCRIPTION,
    TASK_NAME,
    generate_template,
    resolve_relax_params,
)
from canvas.relax.solvers import FireSolver, LineSolvers, QuickMinSolver

__all__ = [
    # Task Metadata & Schema
    "TASK_NAME",
    "TASK_DESCRIPTION",
    "RELAX_SPECS",
    "SPECS",
    "DEFAULT_RELAX_PARAMS",
    "RELAX_ALIASES",
    "resolve_relax_params",
    "generate_template",
    # Core Engines & Optimizers
    "RelaxEngine",
    "StructureOptimizer",
    "UnitCellFilter",
    "FrechetCellFilter",
    "SymmetryProjector",
    "get_analytical_gradients",
    # Solvers & Preconditioners
    "LineSolvers",
    "FireSolver",
    "QuickMinSolver",
    "ExpPrecon",
    "estimate_nearest_neighbor_distance",
    # Results & Visualization
    "RelaxResult",
    "RelaxPlotter",
    "plot_relax",
    "plot_convergence",
]