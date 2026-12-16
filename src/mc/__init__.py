"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.mc
Author: CANVAS Core Development Team

================================================================================
MODULE OVERVIEW & TOP-LEVEL EXPORTS:
================================================================================
The canvas.mc subpackage provides modular, zero-dependency Monte Carlo,
Simulated Annealing, Parallel Tempering, Genetic Algorithm, and Kinetic
Monte Carlo (KMC) tools designed for compositional ground-state exploration,
diffusion kinetics, and Warren-Cowley Short-Range Order (WC-SRO) analysis.
"""

from __future__ import annotations

from canvas.mc.engine import MCEngine
from canvas.mc.genetic import GeneticAlgorithm
from canvas.mc.kmc import KMCEngine, KMCEvent
from canvas.mc.plotter import MCPlotter
from canvas.mc.result import MCResult
from canvas.mc.schema import (
    DEFAULT_MC_PARAMS,
    MC_ALIASES,
    MC_SPECS,
    SCHEDULE_ALIASES,
    SWAP_MODE_ALIASES,
    MCParams,
    generate_template,
    resolve_mc_params,
    sanitize_mc_params,
)
from canvas.mc.sgcmc import SGCMCEngine
from canvas.mc.sro import MultiShellSROAnalyzer, compute_multishell_sro
from canvas.mc.tempering import ParallelTempering
from canvas.mc.wang_landau import WangLandauMC

__all__ = [
    # Core Engines
    "MCEngine",
    "KMCEngine",
    "KMCEvent",
    "ParallelTempering",
    "GeneticAlgorithm",
    "SGCMCEngine",
    "WangLandauMC",
    # Structure & SRO Analyzers
    "MultiShellSROAnalyzer",
    "compute_multishell_sro",
    # Result & Visualization
    "MCResult",
    "MCPlotter",
    # Schema & Specification
    "MC_SPECS",
    "DEFAULT_MC_PARAMS",
    "MC_ALIASES",
    "SCHEDULE_ALIASES",
    "SWAP_MODE_ALIASES",
    "MCParams",
    "resolve_mc_params",
    "sanitize_mc_params",
    "generate_template",
]