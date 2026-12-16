"""Scientific adsorption shared operations."""

from __future__ import annotations
from numbers import Real
import numpy as np


def _scalar(value, name, minimum=0.0, positive=False):
    if (not isinstance(value, Real) or isinstance(value, (bool, np.bool_))
            or not np.isfinite(value) or value < minimum or (positive and value == minimum)):
        raise ValueError(f'{name} must be a finite {"positive" if positive else "nonnegative"} number.')
    return float(value)



def _geometry(structure, name):
    positions = np.asarray(structure.cart_coords)
    lattice = np.asarray(structure.lattice_vectors)
    if (not len(positions) or positions.shape != (structure.num_atoms, 3)
            or not np.isfinite(positions).all() or lattice.shape != (3, 3)
            or not np.isfinite(lattice).all() or np.linalg.cond(lattice) > 1e8):
        raise ValueError(f'{name} requires finite nonempty coordinates and an independent, well-conditioned cell.')



def _orientations(values):
    try:
        raw = np.asarray(values, dtype=object)
        if raw.shape == (0,):
            return []
        if (raw.ndim != 2 or raw.shape[1] != 3
                or any(not isinstance(x, Real) or isinstance(x, (bool, np.bool_)) for x in raw.flat)):
            raise ValueError
        angles = np.asarray(raw, dtype=float)
        if not np.isfinite(angles).all():
            raise ValueError
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError('orientations require finite [x, y, z] angle triples.') from error
    return angles.tolist()
