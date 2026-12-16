"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.crystor.distance
Author: CANVAS Core Development Team

Theoretical Foundations & Distance Filtering (0D - 3D):
=========================================================
1. Multi-Dimensional Minimum Image Convention (MIC):
   For periodic fractional coordinate displacement delta_s = s_i - s_j:
       delta_s[k] = delta_s[k] - round(delta_s[k])   if pbc[k] is True
       delta_s[k] = delta_s[k]                       if pbc[k] is False
   The real-space Cartesian displacement is obtained via:
       delta_r = delta_s @ L
       distance = ||delta_r||_2

2. Non-Periodic Cartesian Metric (0D Isolated Clusters):
   For isolated molecular clusters without boundary periodicity:
       delta_r = r_i - r_j  (direct Cartesian vectors in Angstroms)
       distance = ||delta_r||_2
   Bypasses MIC wrapping and lattice projection entirely, eliminating fictitious
   periodic ghost bonding across artificial vacuum bounding boxes.

3. Adaptive Chemical Steric Excluded-Volume Hierarchy:
   - Primary: Directly loads empirical pair bonding limits from 'bonds.json'.
   - Secondary: Fallback to 'atomic_chemical_constraints.json' pair_bond_limits.
   - Fallback: Sum of Pyykko-Otsuki / Cordero covalent radii.
   Minimum acceptable distance:
       d_min(A, B) = min_distance_ratio * R_bond(A, B)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
from canvas.crystor.geometry import nearest_displacement, image_shifts, validate_lattice


# Standard Pyykko-Otsuki / Cordero covalent radii in Angstroms (Z=1 to 96)
COVALENT_RADII: Dict[str, float] = {
    "H": 0.31, "He": 0.28, "Li": 1.28, "Be": 0.96, "B": 0.84, "C": 0.76,
    "N": 0.71, "O": 0.66, "F": 0.57, "Ne": 0.58, "Na": 1.66, "Mg": 1.41,
    "Al": 1.21, "Si": 1.11, "P": 1.07, "S": 1.05, "Cl": 1.02, "Ar": 1.06,
    "K": 2.03, "Ca": 1.76, "Sc": 1.70, "Ti": 1.60, "V": 1.53, "Cr": 1.39,
    "Mn": 1.39, "Fe": 1.32, "Co": 1.26, "Ni": 1.24, "Cu": 1.32, "Zn": 1.22,
    "Ga": 1.22, "Ge": 1.20, "As": 1.19, "Se": 1.20, "Br": 1.20, "Kr": 1.16,
    "Rb": 2.20, "Sr": 1.95, "Y": 1.90, "Zr": 1.75, "Nb": 1.64, "Mo": 1.54,
    "Tc": 1.47, "Ru": 1.46, "Rh": 1.42, "Pd": 1.39, "Ag": 1.45, "Cd": 1.44,
    "In": 1.42, "Sn": 1.39, "Sb": 1.39, "Te": 1.38, "I": 1.39, "Xe": 1.40,
    "Cs": 2.44, "Ba": 2.15, "La": 2.07, "Ce": 2.04, "Pr": 2.03, "Nd": 2.01,
    "Pm": 1.99, "Sm": 1.98, "Eu": 1.98, "Gd": 1.96, "Tb": 1.94, "Dy": 1.92,
    "Ho": 1.92, "Er": 1.89, "Tm": 1.90, "Yb": 1.87, "Lu": 1.87, "Hf": 1.75,
    "Ta": 1.70, "W": 1.62, "Re": 1.51, "Os": 1.44, "Ir": 1.41, "Pt": 1.36,
    "Au": 1.36, "Hg": 1.32, "Tl": 1.45, "Pb": 1.46, "Bi": 1.48, "Po": 1.40,
    "At": 1.50, "Rn": 1.50, "Fr": 2.60, "Ra": 2.21, "Ac": 2.15, "Th": 2.06,
    "Pa": 2.00, "U": 1.96, "Np": 1.90, "Pu": 1.87, "Am": 1.80, "Cm": 1.69,
}

DEFAULT_COVALENT_RADIUS: float = 1.40


class DistanceChecker:
    """
    Evaluates vectorized periodic and non-periodic inter-atomic distances,
    enforcing minimum contact thresholds and symmetry degeneracy exclusion.
    """

    def __init__(
        self,
        min_distance_ratio: float = 0.70,
        custom_radii: Optional[Dict[str, float]] = None,
        data_dir: Optional[Union[str, Path]] = None,
    ) -> None:
        self.min_distance_ratio = float(min_distance_ratio)
        if not np.isfinite(self.min_distance_ratio) or self.min_distance_ratio <= 0:
            raise ValueError("min_distance_ratio must be finite and positive.")
        self.radii: Dict[str, float] = dict(COVALENT_RADII)
        self.pair_bond_limits: Dict[str, float] = {}

        # 1. Resolve data directory (canvas/crystor/data/ -> cwd)
        if data_dir is not None:
            resolved_data_dir = Path(data_dir).resolve()
        else:
            default_dir = Path(__file__).resolve().parent / "data"
            resolved_data_dir = default_dir if default_dir.is_dir() else Path.cwd()

        # 2. Level 1: Load standalone bonds.json if present
        bonds_file = resolved_data_dir / "bonds.json"
        if not bonds_file.is_file():
            bonds_file = Path.cwd() / "bonds.json"

        if bonds_file.is_file():
            try:
                with open(bonds_file, "r", encoding="utf-8") as f:
                    raw_bonds = json.load(f)
                for k, v in raw_bonds.items():
                    if isinstance(v, (int, float)):
                        self.pair_bond_limits[str(k).strip()] = float(v)
            except Exception:
                pass

        # 3. Level 2: Fallback/Supplement from atomic_chemical_constraints.json
        constraints_file = resolved_data_dir / "atomic_chemical_constraints.json"
        if not constraints_file.is_file():
            constraints_file = Path.cwd() / "atomic_chemical_constraints.json"

        if constraints_file.is_file():
            try:
                with open(constraints_file, "r", encoding="utf-8") as f:
                    c_data = json.load(f)
                props = c_data.get("elements_properties", {})
                for sym, info in props.items():
                    if "covalent_radius" in info and info["covalent_radius"] is not None:
                        self.radii[sym] = float(info["covalent_radius"])
                pair_limits = c_data.get("pair_bond_limits", {})
                for k, v in pair_limits.items():
                    if k not in self.pair_bond_limits and isinstance(v, (int, float)):
                        self.pair_bond_limits[str(k).strip()] = float(v)
            except Exception:
                pass

        # 4. User-provided manual overrides
        if custom_radii:
            self.radii.update(custom_radii)
        if any(not np.isfinite(v) or v <= 0 for v in self.radii.values()):
            raise ValueError("Covalent radii must be finite and positive.")
        if any(not np.isfinite(v) or v <= 0 for v in self.pair_bond_limits.values()):
            raise ValueError("Bond cutoffs must be finite and positive.")

    def get_cutoff(self, elem1: str, elem2: str) -> float:
        """
        Computes the minimum permissible physical distance between two elements.
        Uses bonds.json pair limit * min_distance_ratio, or falls back to covalent radii sum.
        """
        k1 = f"{elem1}-{elem2}"
        k2 = f"{elem2}-{elem1}"

        if k1 in self.pair_bond_limits:
            return self.pair_bond_limits[k1] * self.min_distance_ratio
        if k2 in self.pair_bond_limits:
            return self.pair_bond_limits[k2] * self.min_distance_ratio

        r1 = self.radii.get(elem1, DEFAULT_COVALENT_RADIUS)
        r2 = self.radii.get(elem2, DEFAULT_COVALENT_RADIUS)
        return self.min_distance_ratio * (r1 + r2)

    def compute_distance_matrix(
        self,
        coords1: np.ndarray,
        coords2: np.ndarray,
        lattice_matrix: Optional[np.ndarray] = None,
        pbc: Tuple[bool, bool, bool] = (True, True, True),
        is_cartesian: bool = False,
    ) -> np.ndarray:
        """
        Computes pairwise real-space Euclidean distance matrix (in Angstroms).
        Supports both fractional space with periodic boundary conditions (1D-3D)
        and pure Cartesian space without boundary wrapping (0D).
        """
        coords1, coords2 = np.asarray(coords1, dtype=float), np.asarray(coords2, dtype=float)
        if (coords1.ndim != 2 or coords2.ndim != 2 or coords1.shape[1] != 3
                or coords2.shape[1] != 3 or not np.all(np.isfinite(coords1))
                or not np.all(np.isfinite(coords2))):
            raise ValueError("Coordinates must be finite arrays with shape (N,3).")
        if lattice_matrix is None:
            return np.linalg.norm(coords1[:,None,:]-coords2[None,:,:], axis=-1)
        lattice = validate_lattice(lattice_matrix)
        if is_cartesian:
            coords1, coords2 = coords1 @ np.linalg.inv(lattice), coords2 @ np.linalg.inv(lattice)
        result = np.empty((len(coords1), len(coords2)))
        for i, first in enumerate(coords1):
            for j, second in enumerate(coords2):
                result[i,j] = np.linalg.norm(nearest_displacement(first-second, lattice, pbc))
        return result

    def check_intra_site_clash(
        self,
        coords: np.ndarray,
        element: str,
        lattice_matrix: Optional[np.ndarray] = None,
        pbc: Tuple[bool, bool, bool] = (True, True, True),
        is_cartesian: bool = False,
    ) -> bool:
        """
        Checks whether symmetry-equivalent points within a single Wyckoff site self-clash.
        """
        num_pts = len(coords)
        if num_pts == 0:
            return False
        cutoff = self.get_cutoff(element, element)
        if lattice_matrix is not None and any(pbc):
            lattice = validate_lattice(lattice_matrix)
            for shift in image_shifts(lattice, pbc, cutoff):
                if any(shift) and np.linalg.norm(np.asarray(shift) @ lattice) < cutoff:
                    return True
        if num_pts == 1:
            return False

        dists = self.compute_distance_matrix(
            coords, coords, lattice_matrix=lattice_matrix, pbc=pbc, is_cartesian=is_cartesian
        )
        np.fill_diagonal(dists, np.inf)

        cutoff = self.get_cutoff(element, element)
        return bool(np.any(dists < cutoff))

    def check_inter_site_clash(
        self,
        new_coords: np.ndarray,
        new_element: str,
        existing_coords: np.ndarray,
        existing_elements: List[str],
        lattice_matrix: Optional[np.ndarray] = None,
        pbc: Tuple[bool, bool, bool] = (True, True, True),
        is_cartesian: bool = False,
    ) -> bool:
        """
        Checks whether newly proposed Wyckoff orbit points clash with existing atoms.
        """
        if len(existing_coords) == 0:
            return False

        dists = self.compute_distance_matrix(
            new_coords, existing_coords, lattice_matrix=lattice_matrix, pbc=pbc, is_cartesian=is_cartesian
        )
        cutoffs = np.array([self.get_cutoff(new_element, el) for el in existing_elements])

        clash_mask = dists < cutoffs[np.newaxis, :]
        return bool(np.any(clash_mask))


__all__ = ["COVALENT_RADII", "DistanceChecker"]