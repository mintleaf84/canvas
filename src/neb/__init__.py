"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.neb
Author: CANVAS Core Development Team

File Capabilities & Features:
=============================
1. Unified Public API Gateway:
   - Exposes primary Nudged Elastic Band execution engines, path interpolators,
     force engines, parameter resolvers, and analysis suites.

2. Full Post-Processing Suite Integration:
   - Exports the mass-weighted Hessian transition state analyzer (TSVibrationalAnalyzer).
   - Exports the publication-grade Force-Hermite / PCHIP visualization pipeline (NEBPlotter).
"""

from canvas.neb.analysis import TSVibrationalAnalyzer, TSVibrationalResult
from canvas.neb.engine import NEBEngine
from canvas.neb.interpolator import NEBInterpolator
from canvas.neb.optimizer import NEBFIREOptimizer, NEBQuickMinOptimizer
from canvas.neb.path import NEBEndpointLoader, NEBForceEngine
from canvas.neb.plotter import NEBPlotter, plot_mep, plot_neb
from canvas.neb.result import NEBResult
from canvas.neb.schema import DEFAULT_NEB_PARAMS, NEB_ALIASES, resolve_neb_params

__all__ = [
    "NEBEngine",
    "NEBResult",
    "NEBEndpointLoader",
    "NEBForceEngine",
    "NEBInterpolator",
    "NEBFIREOptimizer",
    "NEBQuickMinOptimizer",
    "NEBPlotter",
    "TSVibrationalAnalyzer",
    "TSVibrationalResult",
    "DEFAULT_NEB_PARAMS",
    "NEB_ALIASES",
    "resolve_neb_params",
    "plot_mep",
    "plot_neb",
]