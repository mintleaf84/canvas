"""Bulk fixed-strain elastic dipoles and linear response volumes."""

import numpy as np

from canvas.constants import EV_PER_ANGSTROM_CUBED_TO_GPA
from canvas.soec.deformations import voigt_to_elastic_tensor


def elastic_dipole(volume, host_stress, defect_stress):
    """Return P in eV for tensile-positive Cauchy stresses in eV/Angstrom^3."""
    if np.shape(host_stress) != (3, 3) or np.shape(defect_stress) != (3, 3):
        raise ValueError("Both stresses must have shape (3, 3)")
    delta = np.asarray(defect_stress) - np.asarray(host_stress)
    if not np.isfinite(volume) or not np.isfinite(delta).all() or volume <= 0:
        raise ValueError("Expected positive volume and two finite stress tensors")
    return -volume * (delta + delta.T) / 2


def relaxation_volume(dipole, stiffness_gpa):
    """Return trace of the relaxation volume tensor in cubic Angstrom."""
    c = np.asarray(stiffness_gpa, dtype=float)
    if (
        c.shape != (6, 6)
        or not np.isfinite(c).all()
        or not np.allclose(c, c.T)
        or np.min(np.linalg.eigvalsh(c)) <= 0
    ):
        raise ValueError("Expected a stable symmetric 6x6 bulk stiffness")
    compliance = voigt_to_elastic_tensor(np.linalg.inv(c), compliance=True)
    return float(
        np.einsum("iikl,kl", compliance, dipole) * EV_PER_ANGSTROM_CUBED_TO_GPA
    )


def formation_volume(relaxed_volume, delta_atoms, atomic_volumes):
    """Include the signed volume exchange with atomic reservoirs."""
    return relaxed_volume - sum(n * atomic_volumes[k] for k, n in delta_atoms.items())
