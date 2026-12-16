"""Periodic GSFE interpolation and Cartesian restoring-stress derivatives.

Lattice vectors are rows. For ``r = u @ lattice``, Cartesian row gradients are
``gradient_u @ inverse(lattice).T``. Input energies are mJ/m^2; differentiation
with respect to distances in Angstrom gives GPa after multiplication by 0.01.
Interpolation refines a representation; it does not add physical samples or
certify convergence of the original energy surface.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy.signal import resample


def _validate_lattice(lattice):
    """Return a finite, nonsingular two-dimensional row-vector basis."""
    basis = np.asarray(lattice, dtype=float)
    if basis.shape != (2, 2) or not np.isfinite(basis).all():
        raise ValueError('lattice_2d must be a finite (2, 2) matrix')
    if np.linalg.cond(basis) > 1e8:
        raise ValueError('The in-plane lattice is singular or ill-conditioned')
    return basis


def _validate_grid(data):
    """Require a finite periodic grid with at least three nodes per axis."""
    grid = np.asarray(data, dtype=float)
    if grid.ndim != 2 or min(grid.shape) < 3 or not np.isfinite(grid).all():
        raise ValueError('The periodic grid must be finite and at least 3 x 3')
    return grid


def spacing_to_grid_size(
    lattice_2d_or_3d: np.ndarray,
    spacing: float = 0.04,
) -> Tuple[int, int]:
    """Choose a display/interpolation resolution from real-space spacing."""
    lattice = np.asarray(lattice_2d_or_3d, dtype=float)
    if lattice.shape not in ((2, 2), (3, 3)) or not np.isfinite(lattice).all():
        raise ValueError('Expected a finite (2, 2) or (3, 3) lattice')
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError('spacing must be finite and positive')
    lengths = np.linalg.norm(lattice[:2], axis=1)
    if np.any(lengths <= 0):
        raise ValueError('In-plane lattice vectors must have nonzero length')
    shape = tuple(max(int(np.ceil(length / spacing)), 6) for length in lengths)
    if shape[0] * shape[1] > 4_000_000:
        raise ValueError('Requested interpolation grid exceeds 4 million nodes')
    return shape


def fft_interpolate_2d(
    data_grid: np.ndarray,
    target_nx: int,
    target_ny: int,
) -> np.ndarray:
    """Resample an endpoint-excluded periodic grid without clipping energies."""
    grid = _validate_grid(data_grid)
    for size in (target_nx, target_ny):
        if isinstance(size, (bool, np.bool_)) or int(size) != size or size < 3:
            raise ValueError('Interpolation dimensions must be integers >= 3')
    if target_nx * target_ny > 4_000_000:
        raise ValueError('Requested interpolation grid exceeds 4 million nodes')
    return resample(resample(grid, int(target_nx), axis=0),
                    int(target_ny), axis=1).real


def compute_shear_stress_field(
    gamma_surface: np.ndarray,
    lattice_2d: np.ndarray,
    method: str = 'fft_gradient',
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Return Cartesian restoring stresses and their sampled maximum norm.

    The maximum norm is a local surface statistic, not a direction-independent
    depinning threshold. Inputs must sample [0, 1) along both fractional axes.
    """
    gamma = _validate_grid(gamma_surface)
    lattice = _validate_lattice(lattice_2d)
    n1, n2 = gamma.shape
    method = str(method).lower()
    if method == 'fft_gradient':
        wave1 = 2 * np.pi * np.fft.fftfreq(n1, d=1 / n1)
        wave2 = 2 * np.pi * np.fft.fftfreq(n2, d=1 / n2)
        spectrum = np.fft.fftn(gamma)
        grad1 = np.fft.ifftn(1j * wave1[:, None] * spectrum).real
        grad2 = np.fft.ifftn(1j * wave2[None, :] * spectrum).real
    elif method == 'finite_diff':
        grad1 = (np.roll(gamma, -1, 0) - np.roll(gamma, 1, 0)) * (n1 / 2)
        grad2 = (np.roll(gamma, -1, 1) - np.roll(gamma, 1, 1)) * (n2 / 2)
    else:
        raise ValueError(f'Unknown stress differentiation method: {method}')
    gradients = np.stack([grad1, grad2], axis=-1)
    stress = -(gradients @ np.linalg.inv(lattice).T) * 0.01
    magnitude = np.linalg.norm(stress, axis=-1)
    return stress[..., 0], stress[..., 1], magnitude, float(magnitude.max())


__all__ = [
    'spacing_to_grid_size', 'fft_interpolate_2d', 'compute_shear_stress_field',
]
