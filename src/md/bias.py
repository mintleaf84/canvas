"""Cartesian gradients of minimum-image collective variables."""

import numpy as np

from canvas.core.geometry import minimum_image


def harmonic_bias(structure, atoms, center, stiffness):
    """Return distance or angle, energy and Cartesian forces for one-based IDs."""
    if not np.isfinite([center, stiffness]).all() or stiffness <= 0:
        raise ValueError("Use a finite center and positive finite stiffness.")
    cv, gradient = _bond_coordinate(structure, atoms)
    offset = cv - center
    return float(cv), float(0.5 * stiffness * offset**2), -stiffness * offset * gradient


def _bond_coordinate(structure, atoms):
    """Return the value and Jacobian shared by all bias methods."""
    ids = np.asarray(atoms)
    if (
        ids.shape not in ((2,), (3,))
        or ids.dtype.kind not in "iu"
        or min(ids) < 1
        or max(ids) > structure.num_atoms
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("Use two or three distinct, in-range one-based cv_atoms.")
    ids = ids - 1
    xyz = structure.cartesian_coords
    vectors = minimum_image(
        xyz[ids[::2]] - xyz[ids[1]], structure.lattice, structure.pbc
    )
    lengths = np.linalg.norm(vectors, axis=1)
    if min(lengths) < 1e-12:
        raise ValueError("Coincident sites have no distance gradient.")
    unit = vectors / lengths[:, None]
    gradient = np.zeros_like(xyz, dtype=float)
    if len(ids) == 2:
        cv = lengths[0]
        gradient[ids[0]] = unit[0]
    else:
        u, v = unit
        sine = np.linalg.norm(np.cross(u, v))
        if sine < 1e-12:
            raise ValueError("Collinear sites have no unique angle gradient.")
        cosine = u @ v
        cv = np.arctan2(sine, cosine)
        gradient[ids[::2]] = (cosine * unit - unit[::-1]) / (sine * lengths[:, None])
    gradient[ids[1]] = -gradient.sum(axis=0)
    return float(cv), gradient
