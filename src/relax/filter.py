"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.relax.filter
Author: CANVAS Core Development Team

Description:
============
Provides UnitCellFilter (9-DOF direct lattice basis) and FrechetCellFilter
(6-DOF rotation-free logarithmic Mandel-Voigt strain) classes that map coupled
crystal lattice and fractional atomic coordinates into unconstrained 1D vectors.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple, Union
import numpy as np

from canvas.constants import EV_PER_ANGSTROM_CUBED_TO_GPA
from canvas.core.structure import Structure
from canvas.potentials.base import BasePotential
from canvas.relax.gradients import (
    _normalize_stress_tensor,
    get_analytical_gradients,
    pack_frechet_strain,
    resolve_target_stress_au,
    unpack_frechet_strain,
)


class UnitCellFilter:
    """
    Transforms coupled structural degrees of freedom (9-DOF direct lattice basis
    + internal fractional coordinates) into a continuous 1D optimization vector.
    """

    def __init__(
        self,
        struct: Structure,
        potential: BasePotential,
        mode: str = "both",
        target_p_gpa: float = 0.0,
        free_idx: Optional[np.ndarray] = None,
        fix_volume: bool = False,
        external_stress_gpa: Optional[Sequence[float]] = None,
        cell_filter: str = "direct",
    ) -> None:
        self.struct: Structure = struct
        self.init_lattice: np.ndarray = struct.lattice.copy()
        self.potential: BasePotential = potential
        self.mode: str = mode.lower()
        self.target_p_gpa: float = float(target_p_gpa)
        self.fix_volume: bool = bool(fix_volume)
        self.external_stress_gpa: Optional[Sequence[float]] = external_stress_gpa
        self.cell_filter: str = cell_filter.lower()
        self.free_idx: np.ndarray = (
            free_idx
            if free_idx is not None
            else np.where(self.struct.selective_mask.flatten())[0]
        )
        self.relax_cell: bool = self.mode in ("both", "cell", "lattice")
        self.relax_atoms: bool = self.mode in ("both", "positions")
        self.lat_scale: float = float(np.cbrt(self.struct.volume))
        self.cell_dof_count: int = (6 if self.cell_filter == "frechet" else 9) if self.relax_cell else 0
        resolve_target_stress_au(self.target_p_gpa, self.external_stress_gpa)


    def get_positions(self) -> np.ndarray:
        """Packs active degrees of freedom into a unified 1D parameter array."""
        components = []
        if self.relax_cell:
            if self.cell_filter == "frechet":
                components.append(pack_frechet_strain(self.struct.lattice, self.init_lattice))
            else:
                components.append(self.struct.lattice.flatten() / self.lat_scale)
        if self.relax_atoms:
            components.append(self.struct.frac_coords.flatten()[self.free_idx])
        return np.concatenate(components)

    def set_positions(self, x: np.ndarray) -> None:
        """Unpacks 1D parameter array into unit cell lattice vectors and atom positions."""
        self._raw_positions = np.array(x, copy=True)
        unp_idx = 0
        # Frozen components are fractional DOFs regardless of input storage.
        # Capture them before assigning a cell to Cartesian-backed structures.
        fractional = np.array(self.struct.frac_coords, copy=True)
        if self.relax_cell:
            if self.cell_filter == "frechet":
                new_lat = unpack_frechet_strain(x[:6], self.init_lattice)
                unp_idx = 6
            else:
                new_lat = (x[:9] * self.lat_scale).reshape(3, 3)
                unp_idx = 9

            if self.fix_volume:
                v_init = abs(float(np.linalg.det(self.init_lattice)))
                v_curr = abs(float(np.linalg.det(new_lat)))
                if v_curr > 1e-8:
                    new_lat *= (v_init / v_curr) ** (1.0 / 3.0)

            self.struct.lattice = new_lat

        if self.relax_atoms:
            pos = fractional.flatten()
            pos[self.free_idx] = x[unp_idx:]
            self.struct.frac_coords = pos.reshape(-1, 3)
            self.struct.wrap_positions()
        elif self.relax_cell:
            self.struct.frac_coords = fractional

    def get_forces(self) -> np.ndarray:
        """Returns negative analytical gradient: forces = -grad(Enthalpy)."""
        _, forces_gen, _, _ = self.evaluate()
        return forces_gen

    def evaluate(self) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        """Evaluates physical observables and exact thermodynamic enthalpy gradients."""
        energy, raw_forces, raw_stress = self.potential.compute(self.struct)
        forces = (
            np.asarray(raw_forces, dtype=np.float64)
            if raw_forces is not None
            else np.zeros_like(self.struct.cartesian_coords)
        )
        stress = _normalize_stress_tensor(raw_stress)

        cell_vol = self.struct.volume
        sigma_target_au = resolve_target_stress_au(self.target_p_gpa, self.external_stress_gpa)
        p_eff_au = 0.0 if self.fix_volume else (-float(np.trace(sigma_target_au)) / 3.0)
        enthalpy = float(energy + p_eff_au * cell_vol)

        grad = get_analytical_gradients(
            struct=self.struct,
            forces=forces,
            stress=stress,
            target_p_gpa=self.target_p_gpa,
            mode=self.mode,
            free_idx=self.free_idx,
            fix_volume=self.fix_volume,
            external_stress_gpa=self.external_stress_gpa,
            cell_filter=self.cell_filter,
            ref_lattice=self.init_lattice,
        )

        if self.relax_cell:
            if self.cell_filter == "frechet":
                grad[:6] /= max(self.lat_scale, 1e-8)
            else:
                grad[:9] *= self.lat_scale

        if self.relax_cell and self.fix_volume:
            from canvas.relax.gradients import volume_constrained_cell_gradient

            parameters = getattr(self, "_raw_positions", self.get_positions())
            grad[: self.cell_dof_count] = volume_constrained_cell_gradient(
                parameters[: self.cell_dof_count],
                self.init_lattice,
                stress,
                self.cell_filter,
                np.ones((3, 3), dtype=bool),
            )
        return enthalpy, -grad, forces, stress


class FrechetCellFilter(UnitCellFilter):
    """
    6-DOF Rotation-Free Logarithmic Strain Cell Filter:
        L(epsilon) = L_0 @ exp(epsilon)
    Eliminates rotational zero-modes and improves quasi-Newton Hessian conditioning.
    """

    def __init__(
        self,
        struct: Structure,
        potential: BasePotential,
        mode: str = "both",
        target_p_gpa: float = 0.0,
        free_idx: Optional[np.ndarray] = None,
        fix_volume: bool = False,
        external_stress_gpa: Optional[Sequence[float]] = None,
    ) -> None:
        super().__init__(
            struct=struct,
            potential=potential,
            mode=mode,
            target_p_gpa=target_p_gpa,
            free_idx=free_idx,
            fix_volume=fix_volume,
            external_stress_gpa=external_stress_gpa,
            cell_filter="frechet",
        )


__all__ = ["UnitCellFilter", "FrechetCellFilter"]
