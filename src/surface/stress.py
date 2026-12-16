"""Excess in-plane virial at a common imposed lattice."""

import numpy as np

from canvas.constants import EV_PER_ANGSTROM_CUBED_TO_GPA

J_M2 = EV_PER_ANGSTROM_CUBED_TO_GPA / 10


def excess_stress(slab, bulk, frame, ratio, area):
    """Subtract bulk virial before dividing by the single-face area in Å²."""
    projected = frame.T @ bulk @ frame
    return ((slab - ratio * projected)[:2, :2] * J_M2 / area).tolist()
