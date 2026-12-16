"""Native tensor barostat geometry and exact affine matrix subflows.

Cell vectors and Cartesian particle coordinates are rows: Hdot=H@rate.
Symmetric strain removes independent rigid rotation from barostat momenta.
"""
from __future__ import annotations
import numpy as np
from scipy.special import exprel

CELL_MODE_ALIASES = {
    'iso': 'isotropic', 'isotropic': 'isotropic',
    'normal': 'normal',
    'aniso': 'anisotropic', 'anisotropic': 'anisotropic',
    'tri': 'flexible', 'triclinic': 'flexible', 'flexible': 'flexible',
}


def resolve_cell_mode(value):
    key = str(value).strip().lower()
    if key not in CELL_MODE_ALIASES:
        raise ValueError("cell_mode must be isotropic, anisotropic, flexible or normal.")
    return CELL_MODE_ALIASES[key]


def strain_basis(cell, mode):
    """Frobenius-orthonormal strain generators, in Cartesian coordinates."""
    mode = resolve_cell_mode(mode)
    if mode == 'isotropic':
        return np.eye(3)[None] / np.sqrt(3.)
    if mode == 'normal':
        normal = np.cross(cell[0], cell[1])
        normal /= np.linalg.norm(normal)
        axis = cell[2] / np.linalg.norm(cell[2])
        if not np.allclose(np.cross(normal, axis), 0., atol=1e-10, rtol=0):
            raise ValueError("Normal cell dynamics requires c perpendicular to a and b.")
        return np.outer(normal, normal)[None]
    if mode == 'anisotropic':
        frame = cell / np.linalg.norm(cell, axis=1)[:, None]
        if not np.allclose(frame @ frame.T, np.eye(3), atol=1e-8, rtol=0):
            raise ValueError("Independent cell-axis dynamics requires orthogonal initial cell vectors; use flexible for nonorthogonal cells.")
        return np.array([np.outer(axis, axis) for axis in frame])
    result = [np.diag(row) for row in np.eye(3)]
    for i, j in ((0, 1), (0, 2), (1, 2)):
        element = np.zeros((3, 3));element[i, j] = element[j, i] = 1 / np.sqrt(2.)
        result.append(element)
    return np.array(result)


def affine_matrices(generator, interval):
    """Return exp(A*dt) and phi_1(A*dt) without inverting singular A.

    Generators are real symmetric; eigh handles repeated/zero eigenvalues and
    avoids unstable eigenvector inversion or scalar division at zero strain.
    """
    values, vectors = np.linalg.eigh(generator)
    scaled = values * interval
    if not np.all(np.isfinite(scaled)) or np.max(np.abs(scaled)) > 50:
        raise ValueError("Excessive barostat strain in one MD step; reduce timestep or increase taup_fs.")
    return ((vectors * np.exp(scaled)) @ vectors.T,
            (vectors * exprel(scaled)) @ vectors.T)
