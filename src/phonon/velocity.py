"""CANVAS phonon group velocities, directional sound speeds, and Cahill bound.

All pre-existing public method names, argument lists, return values, and units
are preserved. Wavevectors are Cartesian reciprocal coordinates (Angstrom^-1),
phonon frequencies are *cyclic* frequencies (THz), and velocities are m/s.

Mathematical conventions
------------------------
For a positive, nondegenerate eigenvalue lambda of the mass-weighted dynamical
matrix D(q), the Hellmann--Feynman group velocity is

    v_g = [e^H (grad_q D) e / (2 sqrt(lambda))] * C_v,

where C_v = 9822.690748064 m/s converts sqrt(eV/(amu Angstrom^2)) Angstrom.
The derivative is provided by StrictPhononSolver, including its Wigner--Seitz
phase prescription. Imaginary branches have no real harmonic group velocity.

At exactly Gamma, individual acoustic group velocity vectors are direction-
dependent and branch eigenvectors are degenerate; returning a vector based on
an arbitrary Cartesian eigenbasis is *not* physically meaningful. This module
returns a zero vector at exact Gamma and offers directional acoustic sound
speeds through compute_acoustic_sound_velocities(). A zero output at Gamma
must not be interpreted as a zero physical sound speed.
"""
from __future__ import annotations

import math
from pathlib import Path  # Retained for compatibility with module consumers.
import sys  # Retained for compatibility with module consumers.
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from canvas.constants import (
    BOLTZMANN_CONSTANT_EV_K,
    EV_AMU_ANG2_TO_THZ,
    HBAR_PLANCK_EV_PER_THZ,
)
from canvas.phonon.solver import StrictPhononSolver

SQRT_EV_AMU_ANG2_TO_M_PER_S: float = 9822.690748064
BOLTZMANN_SI: float = 1.380649e-23
HBAR_SI: float = 1.054571817e-34


class PhononVelocityEngine:
    """Harmonic phonon group velocities, acoustic slopes, and Cahill bound."""

    def __init__(self, solver: StrictPhononSolver) -> None:
        """Initialize from the existing StrictPhononSolver public contract."""
        self.solver = solver
        self.fc = solver.fc
        self.num_prim = solver.num_prim
        self.num_sc = solver.num_sc
        self.dim = solver.dim

    def analytical_gradient_tensor(self, q_cart: np.ndarray) -> np.ndarray:
        """Return dD/dq in Cartesian coordinates; shape (3, dim, dim)."""
        return self.solver.d_dynamical_matrix_dq(q_cart)

    @staticmethod
    def _validate_wavevector(q_cart: np.ndarray) -> np.ndarray:
        q = np.asarray(q_cart, dtype=np.float64)
        if q.shape != (3,) or not np.all(np.isfinite(q)):
            raise ValueError("q_cart must be a finite Cartesian three-vector in Angstrom^-1")
        return q

    def compute_group_velocities(
        self,
        q_cart: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (signed frequencies [THz], group velocities [m/s]).

        The returned array shapes remain (3*N_prim,) and (3*N_prim, 3).
        Frequencies below zero indicate imaginary modes. Their real group
        velocities are undefined, so they receive zero in the numeric output.

        Exact Gamma acoustic velocities require a propagation direction. We
        return zero there rather than report divergent optical velocities or
        arbitrary degenerate-eigenvector derivatives. For directional acoustic
        speeds use compute_acoustic_sound_velocities().

        At finite q, the standard Hellmann--Feynman expectation is used. At an
        *exact* finite-q degeneracy, the individually labeled velocities may
        depend on eigenspace gauge. A subspace-diagonalized directional
        derivative would be necessary to label those branches uniquely.
        """
        q = self._validate_wavevector(q_cart)
        # Use the solver's authoritative frequency convention (negative for
        # imaginary branches) instead of silently clipping negative lambda.
        frequencies, eigvecs = self.solver.solve_eigenvalues(q)
        return self._group_velocities_from_modes(q, frequencies, eigvecs)

    def _group_velocities_from_modes(self, q_cart, frequencies, eigvecs):
        """Reuse a caller's eigenpairs without changing their eigenspace gauge."""
        q = self._validate_wavevector(q_cart)
        frequencies = np.asarray(frequencies, dtype=np.float64)
        eigvecs = np.asarray(eigvecs, dtype=np.complex128)
        if frequencies.shape != (self.dim,) or eigvecs.shape != (self.dim, self.dim):
            raise ValueError("Solver returned incompatible phonon eigenmode dimensions")
        if not np.all(np.isfinite(frequencies)) or not np.all(np.isfinite(eigvecs)):
            raise ValueError("Solver returned non-finite phonon eigenmodes")

        velocities = np.zeros((self.dim, 3), dtype=np.float64)
        if float(np.linalg.norm(q)) < 1e-12:
            return frequencies, velocities

        grad = np.asarray(self.analytical_gradient_tensor(q), dtype=np.complex128)
        if grad.shape != (3, self.dim, self.dim) or not np.all(np.isfinite(grad)):
            raise ValueError("Invalid dynamical matrix gradient tensor")

        # D eigenvalues carry units of eV/(amu Angstrom^2). Derivatives are
        # with respect to q in Angstrom^-1. Dividing by 2 sqrt(lambda), then
        # multiplying by C_v, yields m/s without any extra 2*pi factor.
        conversion = SQRT_EV_AMU_ANG2_TO_M_PER_S
        frequency_conversion = float(EV_AMU_ANG2_TO_THZ)
        for mode, nu in enumerate(frequencies):
            if nu <= 1e-8:  # Exclude imaginary or numerically zero modes.
                continue
            root_lambda = nu / frequency_conversion
            eig = eigvecs[:, mode]
            for direction in range(3):
                derivative = float(np.vdot(eig, grad[direction] @ eig).real)
                velocities[mode, direction] = (
                    conversion * derivative / (2.0 * root_lambda)
                )
        return frequencies, velocities

    def compute_acoustic_sound_velocities(
        self,
        direction: Sequence[float] = (1.0, 0.0, 0.0),
        dq: float = 1e-4,
    ) -> Dict[str, float]:
        """Return directional acoustic sound speeds in m/s.

        The small-q **phase-velocity limit** nu(q)/|q|, with a separate Gamma
        intercept subtraction, is used for acoustic modes; this avoids the
        arbitrary eigenvector gauge in the triple acoustic degeneracy at Gamma.
        We sample both +dq and -dq to reduce odd numerical interpolation noise.

        IMPORTANT: A scalar directional spectrum alone generally cannot label
        longitudinal vs transverse polarizations in anisotropic crystals.
        This legacy API preserves the historical ordered names v_T1, v_T2,
        v_L, by assigning ascending acoustic speeds. They are approximate
        speed-order labels, not rigorous polarization identifications. For a
        symmetry direction in an isotropic/cubic crystal, this is conventional.
        """
        n_hat = np.asarray(direction, dtype=np.float64)
        if n_hat.shape != (3,) or not np.all(np.isfinite(n_hat)):
            raise ValueError("direction must be a finite three-vector")
        norm = float(np.linalg.norm(n_hat))
        if norm < 1e-14:
            raise ValueError("direction must be nonzero")
        n_hat = n_hat / norm
        dq = float(dq)
        if not np.isfinite(dq) or dq <= 0.0:
            raise ValueError("dq must be strictly positive and finite")
        if self.dim < 3:
            raise ValueError("The crystal must have at least three phonon branches")

        w_gamma, _ = self.solver.solve_eigenvalues(np.zeros(3))
        w_plus, _ = self.solver.solve_eigenvalues(n_hat * dq)
        w_minus, _ = self.solver.solve_eigenvalues(-n_hat * dq)
        w_gamma = np.asarray(w_gamma, dtype=float)
        w_plus = np.asarray(w_plus, dtype=float)
        w_minus = np.asarray(w_minus, dtype=float)
        if any(arr.shape != (self.dim,) or not np.all(np.isfinite(arr))
               for arr in (w_gamma, w_plus, w_minus)):
            raise ValueError("Invalid phonon spectrum in sound-speed calculation")
        if np.min(w_gamma[:3]) < -1e-3:
            raise ValueError("Imaginary Gamma acoustic modes: sound speed is undefined")
        if np.any(w_plus[:3] <= 0.0) or np.any(w_minus[:3] <= 0.0):
            raise ValueError("Nonpositive acoustic frequencies at sampled q")

        # Convert d(nu)/dq from THz*Angstrom to m/s:
        # omega = 2*pi*nu, 1 THz*Angstrom = 100 m/s.
        slope_to_ms = 2.0 * math.pi * 100.0
        # A small positive Gamma residual can contaminate nu(q)/q. Subtract
        # it only as a residual intercept; true acoustic frequency is zero.
        gamma_baseline = np.maximum(w_gamma[:3], 0.0)
        slopes = (w_plus[:3] + w_minus[:3] - 2.0 * gamma_baseline) / (2.0 * dq)
        speeds = np.sort(slope_to_ms * slopes)
        if not np.all(np.isfinite(speeds)) or np.any(speeds <= 0.0):
            raise ValueError(
                "Invalid acoustic slopes; reduce dq, converge IFC2/ASR, "
                "or check for dynamical instabilities"
            )
        v_t1, v_t2, v_l = (float(v) for v in speeds)
        v_average = (3.0 / sum(1.0 / v**3 for v in speeds)) ** (1.0 / 3.0)
        return {"v_T1": v_t1, "v_T2": v_t2,
                "v_L": v_l, "v_average": float(v_average)}

    @staticmethod
    def _cahill_integral(xmax: float) -> float:
        """Stable numerical integral int_0^x t^3 exp(t)/(exp(t)-1)^2 dt.

        exp(-t)/(1-exp(-t))^2 avoids overflow for large t. At small t,
        exp(t)/(exp(t)-1)^2 ~ 1/t^2, so integrand ~ t; define f(0)=0.
        """
        if xmax <= 0:
            return 0.0
        xx = np.linspace(0.0, min(float(xmax), 100.0), 801)
        yy = np.zeros_like(xx)
        t = xx[1:]
        exp_neg = np.exp(-t)
        yy[1:] = t**3 * exp_neg / (-np.expm1(-t))**2
        # Use trapezoidal integration for NumPy 1.x / 2.x compatibility.
        return float(np.trapz(yy, xx))

    def compute_cahill_minimum_thermal_conductivity(
        self,
        temperatures: Sequence[float],
        sound_velocities: Optional[Dict[str, float]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute Cahill--Pohl minimum conductivity [W/(m K)] for a 3-D solid.

        Preserve the original (temperature_array, kappa_array) return contract.
        Temperatures are Kelvin; speeds are m/s; density is atoms/m^3.
        This formula is a 3-D isotropic/disordered-limit estimate and should
        not be directly interpreted as an intrinsic 2-D sheet conductivity.
        """
        if sound_velocities is None:
            sound_velocities = self.compute_acoustic_sound_velocities((1, 1, 1))
        speeds = np.asarray(
            [sound_velocities[k] for k in ("v_T1", "v_T2", "v_L")], dtype=float
        )
        if np.any(~np.isfinite(speeds)) or np.any(speeds <= 0.0):
            raise ValueError("All three acoustic sound speeds must be positive and finite")
        volume_ang3 = abs(float(np.linalg.det(self.fc.primitive.lattice)))
        if not np.isfinite(volume_ang3) or volume_ang3 <= 0:
            raise ValueError("Primitive unit cell has invalid volume")
        n_density = self.num_prim / (volume_ang3 * 1e-30)
        prefactor = (math.pi / 6.0) ** (1.0 / 3.0) * BOLTZMANN_SI * n_density ** (2 / 3)
        cutoff_q = (6.0 * math.pi**2 * n_density) ** (1.0 / 3.0)
        theta = speeds * HBAR_SI * cutoff_q / BOLTZMANN_SI

        t_arr = np.asarray(temperatures, dtype=float)
        if t_arr.ndim != 1 or not np.all(np.isfinite(t_arr)) or np.any(t_arr < 0):
            raise ValueError("temperatures must be a one-dimensional array of nonnegative Kelvin values")
        kappa = np.zeros_like(t_arr)
        for it, temp in enumerate(t_arr):
            if temp == 0:
                continue
            subtotal = 0.0
            for speed, theta_i in zip(speeds, theta):
                subtotal += (speed * (temp / theta_i)**2
                             * self._cahill_integral(theta_i / temp))
            kappa[it] = prefactor * subtotal
        return t_arr, kappa


__all__ = ["PhononVelocityEngine"]
