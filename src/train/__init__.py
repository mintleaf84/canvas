"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.train
Author: CANVAS Core Development Team

File Capabilities & Architecture Overview:
==========================================
Serves as the canonical namespace aggregation layer for the machine-learning
interatomic potential training and fine-tuning subpackage.

Exports:
    - TrainEngine: Master execution controller for model training and fine-tuning.
    - TrainResult: Immutable data contract encapsulating metrics, losses, and parity data.
    - resolve_train_params: Autonomous schema resolver and type-sanitizer.
    - plot_train_loss: Publication-grade loss convergence renderer.
    - plot_train_parity: Multi-panel parity scatter plot generator.
"""

from __future__ import annotations

from canvas.train.engine import TrainEngine
from canvas.train.plotter import plot_train_loss, plot_train_parity
from canvas.train.result import TrainResult
from canvas.train.schema import resolve_train_params

__all__ = [
    "TrainEngine",
    "TrainResult",
    "resolve_train_params",
    "plot_train_loss",
    "plot_train_parity",
]
