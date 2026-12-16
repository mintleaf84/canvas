r"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.crystor.lattice
Author: CANVAS Core Development Team

Theoretical Foundations & Multi-Dimensional Mechanics (0D - 3D):
==================================================================
1. Spatial Dimensional Topology Classification:
   - 3D Bulk Crystals  (Space Groups 1 - 230):
     Fully tri-periodic boundary conditions (PBC: [True, True, True]).
     Parameterized via 7 standard crystal systems (Triclinic to Cubic).
   - 2D Layer / Slabs  (Layer Groups 1 - 80):
     Bi-periodic in-plane boundary conditions (PBC: [True, True, False]).
     Parameterized via 5 planar systems (Oblique, Rectangular, Centered-Rectangular,
     Square, Hexagonal) with an orthogonal vacuum buffer along the Z-axis.
   - 1D Rod / Polymers (Rod Groups 1 - 75):
     Mono-periodic axial boundary conditions (PBC: [False, False, True]).
     Parameterized via axial elongation along the Z-axis with transverse vacuum padding.
   - 0D Clusters / Molecules (Point Groups 1 - 56):
     Non-periodic isolated systems (PBC: [False, False, False]).
     Embedded in a symmetric macro-vacuum bounding container centered at the box center.

2. Metric-Preserving Cartesian Basis Compilation:
   Translates scalar lengths $(a, b, c)$ and inter-axial angles $(\alpha, \beta, \gamma)$
   into standard upper-triangular $3 \times 3$ Cartesian basis matrices $\mathbf{L}$:
       \mathbf{a} = (a, 0, 0)
       \mathbf{b} = (b \cos\gamma, b \sin\gamma, 0)
       \mathbf{c} = \left(c \cos\beta, \; c \frac{\cos\alpha - \cos\beta\cos\gamma}{\sin\gamma}, \; c \frac{\Omega}{\sin\gamma}\right)
   where the angular volume factor $\Omega$ must satisfy the positive-definite metric
   determinant condition:
       \Omega^2 = 1 - \cos^2\alpha - \cos^2\beta - \cos^2\gamma + 2\cos\alpha\cos\beta\cos\gamma > 0.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple, Union
import numpy as np


# =============================================================================
# Empirical Atomic Volume Reference Table (Angstrom^3 / atom)
# =============================================================================

EMPIRICAL_ATOMIC_VOLUMES: Dict[str, float] = {
    # Non-metals and Light Elements
    "H": 7.0, "He": 18.0, "Li": 21.6, "Be": 8.1, "B": 7.3, "C": 5.7,
    "N": 14.0, "O": 14.0, "F": 16.0, "Ne": 22.0, "Na": 39.5, "Mg": 23.2,
    "Al": 16.6, "Si": 20.0, "P": 17.0, "S": 25.7, "Cl": 28.0, "Ar": 35.0,
    # 3d Transition Metals & Metalloids
    "K": 75.3, "Ca": 43.4, "Sc": 25.0, "Ti": 17.7, "V": 14.0, "Cr": 12.0,
    "Mn": 12.2, "Fe": 11.8, "Co": 11.1, "Ni": 10.9, "Cu": 11.8, "Zn": 15.2,
    "Ga": 19.6, "Ge": 22.6, "As": 21.5, "Se": 27.3, "Br": 32.0, "Kr": 42.0,
    # 4d Transition Metals & Heavy Main Group
    "Rb": 92.8, "Sr": 56.3, "Y": 33.0, "Zr": 23.3, "Nb": 18.0, "Mo": 15.6,
    "Tc": 14.3, "Ru": 13.6, "Rh": 13.8, "Pd": 14.7, "Ag": 17.1, "Cd": 21.6,
    "In": 26.2, "Sn": 27.0, "Sb": 30.2, "Te": 34.0, "I": 42.0, "Xe": 50.0,
    # 5d Transition Metals, Alkali, Alkaline Earth
    "Cs": 116.0, "Ba": 63.4, "La": 37.4, "Ce": 34.4, "Pr": 34.6, "Nd": 34.2,
    "Pm": 33.8, "Sm": 33.2, "Eu": 48.1, "Gd": 33.1, "Tb": 32.1, "Dy": 31.6,
    "Ho": 31.1, "Er": 30.7, "Tm": 30.1, "Yb": 41.3, "Lu": 29.5, "Hf": 22.3,
    "Ta": 18.0, "W": 15.8, "Re": 14.7, "Os": 14.0, "Ir": 14.1, "Pt": 15.1,
    "Au": 17.0, "Hg": 23.2, "Tl": 28.6, "Pb": 30.3, "Bi": 35.4, "Po": 38.0,
    "At": 42.0, "Rn": 52.0,
    # Actinides
    "Fr": 120.0, "Ra": 68.0, "Ac": 37.5, "Th": 32.9, "Pa": 25.0, "U": 20.8,
    "Np": 19.2, "Pu": 20.0, "Am": 29.3, "Cm": 30.0,
}

DEFAULT_ATOMIC_VOLUME: float = 20.0


# =============================================================================
# Spatial Dimension Normalization & Symmetry Verification
# =============================================================================

DIMENSION_BOUNDS: Dict[str, Tuple[int, int, str]] = {
    "0D": (1, 56, "Point Groups (Molecules / Clusters)"),
    "1D": (1, 75, "Rod Groups (Nanowires / Polymers)"),
    "2D": (1, 80, "Layer Groups (2D Slabs / Monolayers)"),
    "3D": (1, 230, "Space Groups (3D Bulk Crystals)"),
}


def normalize_dimension(dim: Union[str, int]) -> str:
    """
    Standardizes user-provided spatial dimension arguments to '0D', '1D', '2D', or '3D'.
    """
    s = str(dim).strip().upper()
    if not s.endswith("D"):
        s += "D"
    if s not in DIMENSION_BOUNDS:
        raise ValueError(
            f"[Lattice] Unsupported dimension '{dim}'. Must be one of: 0D, 1D, 2D, 3D."
        )
    return s


def validate_symmetry_group(dimension: str, group_number: int) -> None:
    """
    Validates whether the symmetry group number falls within legal bounds for that dimension.
    """
    dim_key = normalize_dimension(dimension)
    min_idx, max_idx, desc = DIMENSION_BOUNDS[dim_key]
    if not isinstance(group_number,(int,np.integer)) or not (min_idx <= group_number <= max_idx):
        raise ValueError(
            f"[Lattice] Invalid group index No.{group_number} for {desc}. "
            f"Allowed range is strictly [{min_idx} - {max_idx}]."
        )


def get_3d_crystal_system(space_group: int) -> str:
    """Maps 3D Space Group index (1-230) to its corresponding 3D crystal system."""
    validate_symmetry_group("3D", space_group)
    if space_group <= 2:
        return "triclinic"
    elif space_group <= 15:
        return "monoclinic"
    elif space_group <= 74:
        return "orthorhombic"
    elif space_group <= 142:
        return "tetragonal"
    elif space_group <= 167:
        return "trigonal"
    elif space_group <= 194:
        return "hexagonal"
    else:
        return "cubic"


def get_2d_planar_system(layer_group: int) -> str:
    """Maps 2D Layer Group index (1-80) to its corresponding planar lattice system."""
    validate_symmetry_group("2D", layer_group)
    if layer_group <= 7:
        return "oblique"
    elif layer_group <= 18:
        return "rectangular_monoclinic"
    elif layer_group <= 48:
        return "rectangular_orthorhombic"
    elif layer_group <= 64:
        return "square"
    else:
        return "hexagonal"


# =============================================================================
# Volume, Basal Area, and Vacuum Enclosure Estimators
# =============================================================================

def estimate_volume(
    species_counts: Dict[str, int],
    num_formula_units: int = 1,
    volume_factor: float = 1.0,
) -> float:
    """
    Estimates the intrinsic 3D volume occupied by atoms in Angstrom^3:
        V_est = max(10.0, Z * volume_factor * sum_i N_i * V_emp(i))
    """
    total_vol = 0.0
    for el, count in species_counts.items():
        v = EMPIRICAL_ATOMIC_VOLUMES.get(el, DEFAULT_ATOMIC_VOLUME)
        total_vol += count * v
    return max(10.0, float(total_vol * num_formula_units * volume_factor))


def estimate_basal_area(
    species_counts: Dict[str, int],
    num_formula_units: int = 1,
    area_factor: float = 1.0,
) -> float:
    """
    Estimates 2D planar basal cross-sectional area (Angstrom^2) for slab generation:
        A_est = max(8.0, 1.5 * area_factor * (V_est)^(2/3))
    """
    v_total = estimate_volume(species_counts, num_formula_units, volume_factor=1.0)
    base_area = (v_total ** (2.0 / 3.0)) * 1.5 * area_factor
    return max(8.0, float(base_area))


def estimate_axial_length(
    species_counts: Dict[str, int],
    num_formula_units: int = 1,
    length_factor: float = 1.0,
) -> float:
    """
    Estimates 1D periodic axial repeat length (Angstrom) along the Z-axis:
        L_z = max(2.5, 1.8 * length_factor * (V_est)^(1/3))
    """
    v_total = estimate_volume(species_counts, num_formula_units, volume_factor=1.0)
    base_length = (v_total ** (1.0 / 3.0)) * 1.8 * length_factor
    return max(2.5, float(base_length))


# =============================================================================
# Mathematical Metric Matrix Conversions
# =============================================================================

def lattice_parameters_to_matrix(
    a: float,
    b: float,
    c: float,
    alpha: float,
    beta: float,
    gamma: float,
) -> np.ndarray:
    """
    Constructs a standard right-handed Cartesian 3x3 basis matrix from scalar parameters.
    Row 0: vector a along X.
    Row 1: vector b in XY-plane.
    Row 2: vector c completing the right-handed system.
    """
    alpha_r = math.radians(alpha)
    beta_r = math.radians(beta)
    gamma_r = math.radians(gamma)

    cos_a = math.cos(alpha_r)
    cos_b = math.cos(beta_r)
    cos_g = math.cos(gamma_r)
    sin_g = math.sin(gamma_r)

    val = 1.0 - cos_a**2 - cos_b**2 - cos_g**2 + 2.0 * cos_a * cos_b * cos_g
    if not all(np.isfinite([a,b,c,alpha,beta,gamma])) or min(a,b,c) <= 0:
        raise ValueError("Lattice parameters must be finite with positive lengths.")
    if not all(0 < angle < 180 for angle in (alpha,beta,gamma)) or val <= 1e-12:
        raise ValueError("Lattice angles do not define a positive-definite metric.")
    vol_factor = math.sqrt(val)

    va = [a, 0.0, 0.0]
    vb = [b * cos_g, b * sin_g, 0.0]

    cx = c * cos_b
    cy = c * (cos_a - cos_b * cos_g) / max(sin_g, 1e-8)
    cz = c * vol_factor / max(sin_g, 1e-8)
    vc = [cx, cy, cz]

    return np.array([va, vb, vc], dtype=np.float64)


def matrix_to_lattice_parameters(
    matrix: np.ndarray,
) -> Tuple[float, float, float, float, float, float]:
    """Extracts scalar lattice lengths (a, b, c) and angles (alpha, beta, gamma in degrees)."""
    va, vb, vc = matrix[0], matrix[1], matrix[2]

    a = float(np.linalg.norm(va))
    b = float(np.linalg.norm(vb))
    c = float(np.linalg.norm(vc))

    cos_alpha = float(np.clip(np.dot(vb, vc) / max(b * c, 1e-12), -1.0, 1.0))
    cos_beta = float(np.clip(np.dot(va, vc) / max(a * c, 1e-12), -1.0, 1.0))
    cos_gamma = float(np.clip(np.dot(va, vb) / max(a * b, 1e-12), -1.0, 1.0))

    alpha = math.degrees(math.acos(cos_alpha))
    beta = math.degrees(math.acos(cos_beta))
    gamma = math.degrees(math.acos(cos_gamma))

    return a, b, c, alpha, beta, gamma


# =============================================================================
# Universal Multi-Dimensional Lattice Generator (0D - 3D)
# =============================================================================

class LatticeGenerator:
    """
    Universal multi-dimensional lattice generator supporting 0D, 1D, 2D, and 3D systems.
    """

    def __init__(
        self,
        min_ratio: float = 0.6,
        max_ratio: float = 1.8,
        min_angle: float = 60.0,
        max_angle: float = 120.0,
        vacuum_buffer: float = 18.0,
        random_seed: Optional[int] = None,
    ) -> None:
        self.min_ratio = float(min_ratio)
        self.max_ratio = float(max_ratio)
        self.min_angle = float(min_angle)
        self.max_angle = float(max_angle)
        self.vacuum_buffer = float(vacuum_buffer)
        if (not all(np.isfinite([self.min_ratio,self.max_ratio,self.min_angle,self.max_angle,self.vacuum_buffer]))
                or not 0 < self.min_ratio <= self.max_ratio
                or not 0 < self.min_angle <= self.max_angle < 180 or self.vacuum_buffer <= 0):
            raise ValueError("Invalid lattice length/angle/vacuum sampling bounds.")
        self.rng = np.random.default_rng(random_seed)

    def generate(
        self,
        dimension: Union[str, int],
        group_number: int,
        species_counts: Dict[str, int],
        num_formula_units: int = 1,
        volume_factor: float = 1.0,
        vacuum_override: Optional[float] = None,
    ) -> Tuple[np.ndarray, Tuple[float, float, float, float, float, float], Tuple[bool, bool, bool], np.ndarray]:
        """
        Samples a dimension-aware Cartesian lattice matrix satisfying exact symmetry laws.
        """
        dim_key = normalize_dimension(dimension)
        vac = float(vacuum_override) if vacuum_override is not None else self.vacuum_buffer
        if not np.isfinite(vac) or vac <= 0:
            raise ValueError("Vacuum enclosure must be finite and positive.")

        if dim_key == "3D":
            return self._generate_3d(group_number, species_counts, num_formula_units, volume_factor)
        elif dim_key == "2D":
            return self._generate_2d(group_number, species_counts, num_formula_units, volume_factor, vac)
        elif dim_key == "1D":
            return self._generate_1d(group_number, species_counts, num_formula_units, volume_factor, vac)
        else:  # 0D
            return self._generate_0d(group_number, species_counts, num_formula_units, volume_factor, vac)

    def _generate_3d(
        self,
        space_group: int,
        species_counts: Dict[str, int],
        num_fu: int,
        vol_factor: float,
    ) -> Tuple[np.ndarray, Tuple[float, float, float, float, float, float], Tuple[bool, bool, bool], np.ndarray]:
        system = get_3d_crystal_system(space_group)
        vol = estimate_volume(species_counts, num_fu, vol_factor)

        if system == "cubic":
            a = vol ** (1.0 / 3.0)
            a, b, c, alpha, beta, gamma = a, a, a, 90.0, 90.0, 90.0
        elif system == "tetragonal":
            r = self.rng.uniform(self.min_ratio, self.max_ratio)
            a = (vol / r) ** (1.0 / 3.0)
            a, b, c, alpha, beta, gamma = a, a, a * r, 90.0, 90.0, 90.0
        elif system in ("hexagonal", "trigonal"):
            r = self.rng.uniform(self.min_ratio, self.max_ratio)
            sin60 = math.sqrt(3.0) / 2.0
            a = (vol / (r * sin60)) ** (1.0 / 3.0)
            a, b, c, alpha, beta, gamma = a, a, a * r, 90.0, 90.0, 120.0
        elif system == "orthorhombic":
            r1 = self.rng.uniform(self.min_ratio, self.max_ratio)
            r2 = self.rng.uniform(self.min_ratio, self.max_ratio)
            a = (vol / (r1 * r2)) ** (1.0 / 3.0)
            a, b, c, alpha, beta, gamma = a, a * r1, a * r2, 90.0, 90.0, 90.0
        elif system == "monoclinic":
            r1 = self.rng.uniform(self.min_ratio, self.max_ratio)
            r2 = self.rng.uniform(self.min_ratio, self.max_ratio)
            beta = self.rng.uniform(self.min_angle, self.max_angle)
            if abs(beta - 90.0) < 5.0:
                beta = 96.0
            sin_b = math.sin(math.radians(beta))
            a = (vol / (r1 * r2 * sin_b)) ** (1.0 / 3.0)
            a, b, c, alpha, beta, gamma = a, a * r1, a * r2, 90.0, beta, 90.0
        else:  # triclinic
            r1 = self.rng.uniform(self.min_ratio, self.max_ratio)
            r2 = self.rng.uniform(self.min_ratio, self.max_ratio)
            # Bug Fix: Enforce spherical triangle inequality so metric determinant > 0.15
            alpha, beta, gamma = 85.0, 85.0, 85.0
            for _ in range(50):
                a_try = float(self.rng.uniform(self.min_angle, self.max_angle))
                b_try = float(self.rng.uniform(self.min_angle, self.max_angle))
                g_try = float(self.rng.uniform(self.min_angle, self.max_angle))
                ca, cb, cg = math.cos(math.radians(a_try)), math.cos(math.radians(b_try)), math.cos(math.radians(g_try))
                omega2 = 1.0 - ca**2 - cb**2 - cg**2 + 2.0 * ca * cb * cg
                if omega2 > 0.15:
                    alpha, beta, gamma = a_try, b_try, g_try
                    break
            l_trial = lattice_parameters_to_matrix(1.0, r1, r2, alpha, beta, gamma)
            v_trial = abs(float(np.linalg.det(l_trial)))
            scale = (vol / max(v_trial, 1e-4)) ** (1.0 / 3.0)
            a, b, c = scale, scale * r1, scale * r2

        lat_mat = lattice_parameters_to_matrix(a, b, c, alpha, beta, gamma)
        params = (a, b, c, alpha, beta, gamma)
        pbc = (True, True, True)
        shift = np.zeros(3, dtype=np.float64)
        return lat_mat, params, pbc, shift

    def _generate_2d(
        self,
        layer_group: int,
        species_counts: Dict[str, int],
        num_fu: int,
        vol_factor: float,
        vacuum: float,
    ) -> Tuple[np.ndarray, Tuple[float, float, float, float, float, float], Tuple[bool, bool, bool], np.ndarray]:
        planar_system = get_2d_planar_system(layer_group)
        area = estimate_basal_area(species_counts, num_fu, area_factor=vol_factor)
        c = vacuum

        if planar_system == "square":
            a = math.sqrt(area)
            a, b, gamma = a, a, 90.0
        elif planar_system == "hexagonal":
            a = math.sqrt(area / (math.sqrt(3.0) / 2.0))
            a, b, gamma = a, a, 120.0
        elif planar_system.startswith("rectangular"):
            r = self.rng.uniform(self.min_ratio, self.max_ratio)
            a = math.sqrt(area / r)
            a, b, gamma = a, a * r, 90.0
        else:  # oblique
            r = self.rng.uniform(self.min_ratio, self.max_ratio)
            gamma = self.rng.uniform(self.min_angle, self.max_angle)
            if abs(gamma - 90.0) < 5.0:
                gamma = 100.0
            sin_g = math.sin(math.radians(gamma))
            a = math.sqrt(area / (r * sin_g))
            a, b = a, a * r

        alpha, beta = 90.0, 90.0
        lat_mat = lattice_parameters_to_matrix(a, b, c, alpha, beta, gamma)
        params = (a, b, c, alpha, beta, gamma)
        pbc = (True, True, False)
        shift = np.array([0.0, 0.0, c / 2.0], dtype=np.float64)
        return lat_mat, params, pbc, shift

    def _generate_1d(
        self,
        rod_group: int,
        species_counts: Dict[str, int],
        num_fu: int,
        vol_factor: float,
        vacuum: float,
    ) -> Tuple[np.ndarray, Tuple[float, float, float, float, float, float], Tuple[bool, bool, bool], np.ndarray]:
        validate_symmetry_group("1D", rod_group)
        c_period = estimate_axial_length(species_counts, num_fu, length_factor=vol_factor)
        a_vac = vacuum
        b_vac = vacuum

        a, b, c = a_vac, b_vac, c_period
        alpha, beta, gamma = 90.0, 90.0, (120.0 if rod_group >= 42 else 90.0)

        lat_mat = lattice_parameters_to_matrix(a, b, c, alpha, beta, gamma)
        params = (a, b, c, alpha, beta, gamma)
        pbc = (False, False, True)
        shift = np.array([a / 2.0, b / 2.0, 0.0], dtype=np.float64)
        return lat_mat, params, pbc, shift

    def _generate_0d(
        self,
        point_group: int,
        species_counts: Dict[str, int],
        num_fu: int,
        vol_factor: float,
        vacuum: float,
    ) -> Tuple[np.ndarray, Tuple[float, float, float, float, float, float], Tuple[bool, bool, bool], np.ndarray]:
        validate_symmetry_group("0D", point_group)
        v_cluster = estimate_volume(species_counts, num_fu, vol_factor)
        r_cluster = (3.0 * v_cluster / (4.0 * math.pi)) ** (1.0 / 3.0)
        box_length = max(vacuum, (r_cluster * 2.0) + vacuum)

        a, b, c = box_length, box_length, box_length
        alpha, beta, gamma = 90.0, 90.0, 90.0

        lat_mat = lattice_parameters_to_matrix(a, b, c, alpha, beta, gamma)
        params = (a, b, c, alpha, beta, gamma)
        pbc = (False, False, False)
        shift = np.array([a / 2.0, b / 2.0, c / 2.0], dtype=np.float64)
        return lat_mat, params, pbc, shift


__all__ = [
    "EMPIRICAL_ATOMIC_VOLUMES",
    "DIMENSION_BOUNDS",
    "normalize_dimension",
    "validate_symmetry_group",
    "get_3d_crystal_system",
    "get_2d_planar_system",
    "estimate_volume",
    "estimate_basal_area",
    "estimate_axial_length",
    "lattice_parameters_to_matrix",
    "matrix_to_lattice_parameters",
    "LatticeGenerator",
]