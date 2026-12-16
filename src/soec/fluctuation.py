"""Isothermal Cauchy stress derivative at fixed fractional coordinates."""

import numpy as np

from canvas.constants import BOLTZMANN_CONSTANT_EV_K, EV_PER_ANGSTROM_CUBED_TO_GPA
from canvas.soec.deformations import apply_affine_strain, stress_tensor_to_voigt


def stress_response(frames, potential, temperature, step, fix_com=True):
    """Estimate the canonical response and report separate terms in GPa."""
    if temperature <= 0 or not 0 < step < 1:
        raise ValueError("Use positive temperature and a strain between zero and one.")
    stresses = []
    tangent = np.zeros((6, 6))
    derivatives = []
    for frame in frames:
        if not stresses:
            volume = frame.volume
            particles = frame.num_atoms - int(fix_com)
        if not np.isclose(frame.volume, volume, rtol=1e-10):
            raise ValueError("Stress fluctuations require a fixed volume.")

        def stress(structure):
            return stress_tensor_to_voigt(potential.compute(structure)[2])

        stresses.append(stress(frame))
        derivative = np.empty_like(tangent)
        for j, eta in enumerate(step * np.eye(6)):
            plus = stress(apply_affine_strain(frame, eta))
            minus = stress(apply_affine_strain(frame, -eta))
            derivative[:, j] = (plus - minus) / (2 * step)
            tangent[:, j] += derivative[:, j]
        derivatives.append(derivative)
    n = len(stresses)
    if n < 2 or not np.isfinite(stresses).all() or not np.isfinite(tangent).all():
        raise ValueError("At least two finite stress samples are required.")
    tangent /= n
    thermal = (
        BOLTZMANN_CONSTANT_EV_K * temperature * EV_PER_ANGSTROM_CUBED_TO_GPA / volume
    )
    covariance = np.cov(stresses, rowvar=False, ddof=0) / thermal
    kinetic = np.zeros((6, 6))
    kinetic[:3, :3] = particles * thermal
    total = tangent - covariance + kinetic
    blocks = []
    if n >= 16:
        for idx in np.array_split(np.arange(n), 4):
            block = np.asarray(derivatives)[idx].mean(axis=0) + kinetic
            block -= np.cov(np.asarray(stresses)[idx], rowvar=False, ddof=0) / thermal
            blocks.append((block + block.T) / 2)
    return dict(
        stress_samples_gpa=np.asarray(stresses),
        block_tensors_gpa=blocks,
        samples=n,
        affine_gpa=tangent,
        covariance_gpa=covariance,
        kinetic_gpa=kinetic,
        mean_stress_gpa=np.mean(stresses, axis=0) - kinetic[0],
        stiffness_gpa=(total + total.T) / 2,
    )
