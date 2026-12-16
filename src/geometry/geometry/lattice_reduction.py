"""Integer lattice-basis reductions without rotating or straining the structure."""

from __future__ import annotations

from copy import deepcopy
from numbers import Real

import numpy as np
import spglib
from canvas.core.geometry import reduced_basis

from canvas.geometry.geometry.cell_geometry import CellGeometry
from canvas.geometry.structures.model import Structure


def reduce_cell(structure: Structure, method: str = 'niggli', eps: float = 1e-5) -> Structure:
    """Reduce a nonsingular 3D row basis, retaining Cartesian positions and site order.

    ``niggli`` uses spglib with its absolute ``eps`` tolerance; ``minkowski``
    uses shortest independent vectors of the Delaunay superbase.
    A verified integer unimodular matrix changes the lattice basis only. Fractional
    coordinates may lie outside the unit cell to preserve the physical Cartesian
    frame exactly; indexed vectors, selection and history remain independent copies.
    """
    if method not in ('niggli', 'minkowski'):
        raise ValueError("Reduction method must be 'niggli' or 'minkowski'.")
    if isinstance(eps, (bool, np.bool_)) or not isinstance(eps, Real) or not np.isfinite(eps) or eps <= 0:
        raise ValueError('eps must be a finite positive number.')
    validated = CellGeometry._working_structure(structure)
    cell = validated.lattice_vectors
    if method == 'niggli':
        reduced = spglib.niggli_reduce(cell, eps=float(eps))
        if reduced is None:
            raise ValueError('Niggli reduction did not converge for this lattice and eps.')
        mapping = reduced @ np.linalg.inv(cell)
    else:
        reduced, mapping = reduced_basis(cell)
    reduced = np.asarray(reduced, dtype=float)
    transform = np.rint(mapping).astype(np.int64)
    if (not np.allclose(mapping, transform, atol=1e-7, rtol=0)
            or abs(round(np.linalg.det(transform))) != 1
            or not np.allclose(transform @ cell, reduced, atol=1e-8, rtol=1e-10)):
        raise ValueError('Reduction did not produce an integer unimodular basis transformation.')
    result = deepcopy(structure)
    result.lattice_vectors = transform @ cell
    if not result._cartesian:
        result.atomic_coords = validated.frac_coords @ np.linalg.inv(transform)
    result._reciprocal_lattice = None
    result.record_history('reduce_cell', {
        'method': method, 'eps': float(eps), 'transformation_matrix': transform.tolist(),
    })
    return result
