"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.potentials.lennard_jones
Author: CANVAS Core Development Team

Description:
============
Energy-shifted 12-6 Lennard-Jones potential with periodic image enumeration.
The force has the usual truncated-potential discontinuity at the cutoff.
"""

from __future__ import annotations

from typing import Any, Optional, Tuple
import numpy as np
from scipy.spatial import cKDTree

from canvas.core.structure import Structure
from canvas.core.geometry import image_translations, minimum_image
from canvas.potentials.base import BasePotential


class LennardJonesPotential(BasePotential):
    """
    Standard truncated and shifted 12-6 Lennard-Jones interatomic pair potential.

    Potential Formulation:
        V(r) = 4 * epsilon * [ (sigma / r)^12 - (sigma / r)^6 ]
    """

    def __init__(
        self,
        epsilon: float = 0.01032,
        sigma: float = 3.405,
        cutoff: float = 10.0,
        **kwargs: Any,
    ) -> None:
        """
        Initializes Lennard-Jones potential parameters.

        Args:
            epsilon (float): Depth of the potential well in electron-volts (eV).
            sigma (float): Distance at which the inter-particle potential is zero (Angstroms).
            cutoff (float): Real-space interaction truncation distance (Angstroms).
            **kwargs (Any): Forwarded to `BasePotential` configuration dictionary.
        """
        super().__init__(epsilon=epsilon, sigma=sigma, cutoff=cutoff, **kwargs)
        from .precision import resolve_dtype

        self.dtype = resolve_dtype(
            kwargs.get("tensor_dtype", kwargs.get("dtype", "auto")), "float64"
        )
        self.epsilon = float(epsilon)
        self.sigma = float(sigma)
        self.cutoff = float(cutoff)
        if (
            not all(np.isfinite([self.epsilon, self.sigma, self.cutoff]))
            or min(self.epsilon, self.sigma, self.cutoff) <= 0
        ):
            raise ValueError("LJ epsilon, sigma and cutoff must be finite and positive")
        self.cutoff_sq = self.cutoff ** 2

        # Precompute shift constant for energy continuity at r = cutoff
        sig_rc_6 = (self.sigma / self.cutoff) ** 6
        self.v_shift = 4.0 * self.epsilon * (sig_rc_6 ** 2 - sig_rc_6)

    def compute(
        self,
        struct: Structure,
        compute_forces: bool = True,
        compute_stress: bool = True,
    ) -> Tuple[float, Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Calculates total energy, pairwise forces, and virial stress tensor under periodic
        or open boundary conditions.

        Args:
            struct (Structure): Target atomic configuration.
            compute_forces (bool): Whether to calculate analytical forces.
            compute_stress (bool): Whether to evaluate symmetric Cauchy stress tensor.

        Returns:
            Tuple[float, Optional[np.ndarray], Optional[np.ndarray]]:
                Scalar energy, (N, 3) forces array, and (3, 3) stress tensor.
        """
        return self._evaluate(struct, compute_forces, compute_stress)

    def atomic_energy_virial(self, struct):
        """Return half-pair site energies and configurational virials in eV."""
        return self._evaluate(struct, False, False, atomic=True)

    def _evaluate(self, struct, compute_forces, compute_stress, atomic=False):
        if "Vac" in struct.elements:
            raise ValueError("Pass physical atoms, not vacancy occupancies, to LJ")
        count = struct.num_atoms
        flags = np.asarray(struct.pbc, dtype=bool)
        cell = np.asarray(struct.lattice, dtype=float)
        coordinates = struct.cartesian_coords
        forces = np.zeros((count, 3), dtype=self.dtype) if compute_forces else None
        virial = np.zeros((3, 3), dtype=self.dtype)
        energy = 0.0
        if atomic:
            from .capabilities import atomic_terms

            site = np.zeros(count, dtype=self.dtype)
            tensors = np.zeros((count, 3, 3), dtype=self.dtype)
        # This conservative bound guarantees at most one interacting image.
        unique = True
        if flags.any():
            heights = 1.0 / np.linalg.norm(np.linalg.inv(cell), axis=0)
            unique = self.cutoff < 0.5 * min(heights[flags])
        if unique:
            lengths = np.diag(cell)
            if flags.all() and np.all(lengths > 0) and np.array_equal(
                cell, np.diag(lengths)
            ):
                # Coexistence uses elongated orthogonal cells. Enumerate only
                # nearby pairs, then keep the existing exact cutoff and sum order.
                wrapped = coordinates % lengths
                wrapped[wrapped >= lengths] = 0.
                pairs = cKDTree(wrapped, boxsize=lengths).query_pairs(
                    self.cutoff * (1 + 1e-12), output_type="ndarray",
                )
                ii, jj = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))].T
            else:
                ii, jj = np.triu_indices(count, 1)
            displacements = minimum_image(
                coordinates[ii] - coordinates[jj], cell, flags
            )
            batches = [(ii, jj, displacements, 1.0)]
        else:
            frac = struct.frac_coords.copy()
            frac[:, flags] %= 1.0
            positions = frac @ cell
            pair_i, pair_j = np.indices((count, count))
            pair_i, pair_j = pair_i.ravel(), pair_j.ravel()

            def images():
                for shift in image_translations(cell, flags, self.cutoff):
                    active = (
                        (pair_i != pair_j)
                        if not np.any(shift)
                        else np.ones(len(pair_i), bool)
                    )
                    yield (
                        pair_i[active],
                        pair_j[active],
                        positions[pair_i[active]]
                        - positions[pair_j[active]]
                        - shift @ cell,
                        0.5,
                    )

            batches = images()
        for ii, jj, displacement, weight in batches:
            displacement = displacement.astype(self.dtype, copy=False)
            radius2 = np.einsum("ij,ij->i", displacement, displacement)
            if np.any(radius2 < 1e-20):
                raise ValueError(
                    "Coincident atoms are invalid for a divergent LJ potential"
                )
            active = radius2 < self.cutoff_sq
            ii, jj = ii[active], jj[active]
            dr, radius2 = displacement[active], radius2[active]
            sixth = (self.sigma**2 / radius2) ** 3
            pair_energy = 4 * self.epsilon * (sixth**2 - sixth) - self.v_shift
            energy += weight * float(np.sum(pair_energy))
            if compute_forces or compute_stress or atomic:
                pair_force = (24 * self.epsilon * (2 * sixth**2 - sixth) / radius2)[
                    :, None
                ] * dr
                if atomic:
                    pe, vir = atomic_terms(
                        count, ii, jj, pair_energy, dr, pair_force, weight
                    )
                    site += pe
                    tensors += vir
                if compute_forces:
                    np.add.at(forces, ii, weight * pair_force)
                    np.add.at(forces, jj, -weight * pair_force)
                if compute_stress:
                    virial += weight * dr.T @ pair_force
        if atomic:
            return site, tensors
        stress = -virial / struct.volume if compute_stress and flags.any() else None
        return energy, forces, stress


__all__ = ["LennardJonesPotential"]
