"""Phonon-mode animations and frozen-mode crystal structures for CANVAS.

The mass-weighted phonon eigenproblem is D(q)e(q,s) = omega(q,s)^2 e(q,s).
The physical Cartesian displacement of atom kappa in cell R is proportional to

    u(R,kappa,t) = Re[A * e(kappa,q,s) / sqrt(M_kappa)
                          * exp(i * (q.R - omega*t))].

Here the dynamical-matrix convention places the Bloch phase on the *Bravais
translation* R; the intracell basis position is not included in that phase.
This module deliberately uses the same convention as StrictPhononSolver.

All public APIs and return types are retained from the original implementation.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Optional, Sequence, Tuple, Union

import numpy as np

from canvas.core.builder import StructureBuilder
from canvas.core.structure import Structure
from canvas.phonon.force_constants import StrictForceConstants
from canvas.phonon.solver import StrictPhononSolver


class PhononModulationEngine:
    """Create Bloch-periodic animated displacements and frozen normal modes."""

    def __init__(self, fc_data: StrictForceConstants) -> None:
        """Initialize the module using the existing IFC2 object and solver API."""
        self.fc = fc_data
        self.primitive = fc_data.primitive
        self.solver = StrictPhononSolver(fc_data, quiet=True)
        self.b_recip = self.primitive.reciprocal_lattice
        self.num_prim = self.primitive.num_atoms
        self.dim = 3 * self.num_prim

    @staticmethod
    def _validate_q(q_frac: Sequence[float]) -> np.ndarray:
        """Return a finite, three-component fractional reciprocal-space vector."""
        q = np.asarray(q_frac, dtype=np.float64)
        if q.shape != (3,) or not np.all(np.isfinite(q)):
            raise ValueError("qpoint must contain exactly three finite numbers")
        return q

    @staticmethod
    def _find_commensurate_supercell(
        q_frac: np.ndarray, max_denominator: int = 12
    ) -> Tuple[int, int, int]:
        """Find the smallest *diagonal* supercell compatible with a rational q.

        Each size N_i must satisfy exp(2*pi*i*q_i*N_i) = 1. A finite
        supercell cannot be made exactly periodic at an irrational q point;
        rather than silently creating a discontinuity at the boundary, this
        routine rejects q values that lack a rational representation with
        denominator <= max_denominator (within the stated tolerance).

        This diagonal construction is not necessarily the smallest general
        integer 3x3 supercell, but it is consistent with the existing API.
        """
        q = PhononModulationEngine._validate_q(q_frac)
        if not isinstance(max_denominator, (int, np.integer)) or max_denominator < 1:
            raise ValueError("max_denominator must be a positive integer")
        tolerance = 1e-6
        dims = []
        for value in q:
            # Integers are reciprocal lattice vectors and require one cell.
            frac_value = float(value - np.round(value))
            matched = next(
                (n for n in range(1, max_denominator + 1)
                 if abs(frac_value * n - round(frac_value * n)) <= tolerance),
                None,
            )
            if matched is None:
                raise ValueError(
                    f"q component {value:.12g} is incommensurate with a "
                    f"diagonal supercell of at most {max_denominator} repetitions; "
                    "pass an exactly commensurate qpoint or a larger explicit supercell"
                )
            dims.append(matched)
        return tuple(dims)  # type: ignore[return-value]

    @staticmethod
    def _validate_supercell(supercell: Sequence[int], q_frac: np.ndarray) -> Tuple[int, int, int]:
        """Verify the requested supercell and periodic Bloch boundary closure."""
        raw = np.asarray(supercell)
        if raw.shape != (3,) or not np.all(np.isfinite(raw)):
            raise ValueError("supercell must contain three positive integer repetitions")
        if np.any(raw != np.round(raw)) or np.any(raw < 1):
            raise ValueError("supercell repetitions must be positive integers")
        dims = tuple(int(x) for x in raw)
        mismatch = q_frac * np.asarray(dims, dtype=float)
        if np.max(np.abs(mismatch - np.round(mismatch))) > 1e-6:
            raise ValueError(
                f"qpoint {q_frac.tolist()} is not commensurate with supercell {dims}: "
                "each q_i * N_i must be an integer"
            )
        return dims

    @staticmethod
    def _validate_amplitude(amplitude: float) -> float:
        """Amplitude denotes the maximum Cartesian atom-displacement length (Angstrom)."""
        value = float(amplitude)
        if not math.isfinite(value) or value < 0:
            raise ValueError("amplitude must be finite and nonnegative")
        return value

    def _normalized_cartesian_eigenvectors(self, eigenvector: np.ndarray) -> np.ndarray:
        """Convert mass-weighted eigenvectors to physical Cartesian displacements.

        Eigenvectors of the mass-weighted dynamical matrix are not physical
        displacements when atomic masses differ. Divide each atomic block by
        sqrt(mass), then use a *single* global scalar normalization to keep
        relative atomic amplitudes unchanged.

        The overall complex gauge is arbitrary. Rotate it so that the largest
        Cartesian component is real and positive. This avoids the accidental
        zero-displacement snapshot that may result from a purely imaginary
        eigenvector at time/phase zero.
        """
        blocks = np.asarray(eigenvector, dtype=np.complex128).reshape(self.num_prim, 3)
        masses = np.asarray(self.primitive.masses, dtype=np.float64)
        if masses.shape != (self.num_prim,) or np.any(masses <= 0) or not np.all(np.isfinite(masses)):
            raise ValueError("primitive atomic masses must be finite and positive")
        cart = blocks / np.sqrt(masses)[:, None]
        if not np.all(np.isfinite(cart)):
            raise ValueError("mode eigenvector contains NaN or Inf")
        largest = cart.flat[int(np.argmax(np.abs(cart)))]
        if abs(largest) < 1e-14:
            raise ValueError("mode eigenvector has zero norm")
        cart *= np.exp(-1j * np.angle(largest))
        maximum = float(np.max(np.linalg.norm(cart, axis=1)))
        return cart / maximum

    def resolve_mode(
        self,
        band: int,
        q_frac: Sequence[float],
    ) -> Tuple[float, np.ndarray, np.ndarray]:
        """Return (frequency_THZ, mass-weighted_eigenvector, q_cart_A^-1).

        The returned eigenvector remains in the solver's *original* convention
        for backward compatibility. The mass correction is performed only when
        constructing real-space displacement patterns.
        """
        if not isinstance(band, (int, np.integer)) or not (1 <= band <= self.dim):
            raise ValueError(f"Invalid 1-based band index {band}; expected 1..{self.dim}")
        q_f = self._validate_q(q_frac)
        q_c = q_f @ self.b_recip
        freqs, eigvecs = self.solver.solve_eigenvalues(q_c)
        return float(freqs[band - 1]), np.asarray(eigvecs[:, band - 1]).copy(), q_c

    def _prepare_supercell(
        self, q_frac: np.ndarray, supercell: Optional[Tuple[int, int, int]]
    ) -> Tuple[Structure, np.ndarray, np.ndarray]:
        """Construct a commensurate supercell and validate its atom mappings."""
        dims = (
            self._find_commensurate_supercell(q_frac)
            if supercell is None
            else self._validate_supercell(supercell, q_frac)
        )
        sc_struct, prim_idx, r_shifts = StructureBuilder.make_supercell(self.primitive, list(dims))
        idx = np.asarray(prim_idx, dtype=int)
        shifts = np.asarray(r_shifts, dtype=float)
        n_sc = sc_struct.num_atoms
        if idx.shape != (n_sc,) or np.any(idx < 0) or np.any(idx >= self.num_prim):
            raise ValueError("invalid supercell-to-primitive atom mapping")
        if shifts.shape != (n_sc, 3) or not np.all(np.isfinite(shifts)):
            raise ValueError("invalid Bravais translation vectors for supercell")
        return sc_struct, idx, shifts

    def export_vibration_animation(
        self,
        band: int,
        qpoint: Sequence[float] = (0.0, 0.0, 0.0),
        supercell: Optional[Tuple[int, int, int]] = None,
        amplitude: float = 0.4,
        num_frames: int = 30,
        filename: str = "vibration_mode.xyz",
    ) -> Path:
        """Export a multi-frame XYZ trajectory showing one harmonic normal mode.

        The phase varies by 2*pi/num_frames between frames. For imaginary
        eigenfrequencies, the frames depict an illustrative oscillatory
        *spatial pattern*, not a physical time evolution of an unstable mode.
        A negative solver frequency is therefore kept in the XYZ annotation.
        """
        q_f = self._validate_q(qpoint)
        amp = self._validate_amplitude(amplitude)
        if not isinstance(num_frames, (int, np.integer)) or num_frames < 1:
            raise ValueError("num_frames must be a positive integer")
        freq_thz, e_vec, q_c = self.resolve_mode(band, q_f)
        sc_struct, prim_idx, r_shifts = self._prepare_supercell(q_f, supercell)
        normalized = self._normalized_cartesian_eigenvectors(e_vec)
        n_sc = sc_struct.num_atoms
        base_coords = np.asarray(sc_struct.cartesian_coords, dtype=float)
        elements = sc_struct.elements
        # Compute spatial Bloch phases using *lattice shifts*, not atom positions.
        spatial_phase = np.exp(1j * (r_shifts @ q_c))
        out_path = Path(filename).expanduser().resolve()
        phases = np.linspace(0.0, 2.0 * math.pi, int(num_frames), endpoint=False)

        with out_path.open("w", encoding="utf-8") as f_out:
            for frame_idx, time_phase in enumerate(phases):
                f_out.write(f"{n_sc}\n")
                f_out.write(
                    f"Frame {frame_idx + 1}/{num_frames} | Mode #{band:02d} "
                    f"({freq_thz:.3f} THz) | q = [{q_f[0]:.3f}, "
                    f"{q_f[1]:.3f}, {q_f[2]:.3f}] | Phase = {time_phase:.2f} rad\n"
                )
                atom_displacements = amp * np.real(
                    normalized[prim_idx] * (spatial_phase * np.exp(-1j * time_phase))[:, None]
                )
                for species, pos in zip(elements, base_coords + atom_displacements):
                    f_out.write(f"{species:<4} {pos[0]:14.6f} {pos[1]:14.6f} {pos[2]:14.6f}\n")

        sys.stdout.write(
            f">>> [PhononModulationEngine] Vibration animation exported to: '{out_path}' "
            f"({n_sc} atoms, {num_frames} frames).\n"
        )
        sys.stdout.flush()
        return out_path

    def create_modulated_structure(
        self,
        band: int,
        qpoint: Sequence[float] = (0.0, 0.0, 0.0),
        supercell: Optional[Tuple[int, int, int]] = None,
        amplitude: float = 0.2,
    ) -> Structure:
        """Freeze the real part of a commensurate Bloch mode into a structure.

        Unlike a dynamical propagation, this is a static distortion. Positive
        frequencies are accepted for API compatibility, although soft/imaginary
        modes are normally the physically useful choices for phase searches.
        For a generic complex eigenvector, selecting its global phase changes
        the origin of the modulation; an equivalent sine-phase distortion may
        also be useful for structural relaxation studies.
        """
        q_f = self._validate_q(qpoint)
        amp = self._validate_amplitude(amplitude)
        freq_thz, e_vec, q_c = self.resolve_mode(band, q_f)
        sc_struct, prim_idx, r_shifts = self._prepare_supercell(q_f, supercell)
        normalized = self._normalized_cartesian_eigenvectors(e_vec)
        spatial_phase = np.exp(1j * (r_shifts @ q_c))
        displacement_cart = amp * np.real(normalized[prim_idx] * spatial_phase[:, None])

        strained = sc_struct.copy()
        # For row-vector lattice conventions: r_cart = r_frac @ lattice.
        # Thus delta_r_frac = delta_r_cart @ inv(lattice).
        inv_lattice = np.linalg.inv(np.asarray(strained.lattice, dtype=float))
        strained.frac_coords = (
            np.asarray(strained.frac_coords, dtype=float)
            + displacement_cart @ inv_lattice
        )
        strained.comment = (
            f"Frozen_Mode_{band}_q[{q_f[0]:.2f}_{q_f[1]:.2f}_{q_f[2]:.2f}]_"
            f"freq_{freq_thz:.2f}THz_amp_{amp:.2f}A"
        )
        sys.stdout.write(
            f">>> [PhononModulationEngine] Modulated low-symmetry structure created: "
            f"Mode #{band} ({freq_thz:.3f} THz), Amplitude = {amp:.3f} Å.\n"
        )
        sys.stdout.flush()
        return strained


__all__ = ["PhononModulationEngine"]
