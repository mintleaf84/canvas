"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.core.symmetry
Author: CANVAS Core Development Team

================================================================================
MODULE FUNCTIONALITY & THEORETICAL FOUNDATION:
================================================================================
1. Unified Crystallographic Symmetry Interface (Spglib + Periodic Table SSOT):
   - Queries spglib using elemental atomic numbers resolved deterministically
     from canvas.constants.ATOMIC_NUMBER_MAP.
   - Audits space groups, point groups, international indices (1-230), and maps
     them into the 7 canonical crystal lattice systems.

2. Generalized Bond Strain Transformation Matrices:
   - Evaluates the 6x6 Bond matrix K(R) representing the transformation of
     second-rank symmetric Green-Lagrange strain tensors under 3D orthogonal
     Cartesian rotation operators R:
         eta' = R @ eta @ R^T  ==>  eta'_voigt = K(R) @ eta_voigt

3. Group-Theoretical Reynolds Projection & Invariant SVD Subspaces:
   - SOEC Projector (Rank-4 Tensor / 21-Voigt Subspace):
     Averaged stiffness transformation: C_rot = inv(K)^T @ C @ inv(K).
     Reduces the 21 unique elastic stiffness moduli to the exact crystal
     independent set (e.g., 3 for cubic, 5 for hexagonal, 21 for triclinic).
   - TOEC Projector (Rank-6 Tensor / 56-Voigt Subspace):
     Averaged 3rd-order tensor contraction under triadic inverse Bond operations:
     C'_{rst} = sum C_{abc} * inv(K)_{a,r} * inv(K)_{b,s} * inv(K)_{c,t}.
     Reduces 56 unique third-order moduli down to the exact irreducible subspace
     (e.g., 6 for cubic, 10 for hexagonal, 56 for triclinic).
"""

from __future__ import annotations

from typing import Dict, List, Literal, Sequence, Tuple
import numpy as np

try:
    import spglib
except ImportError:
    spglib = None

from canvas.constants import ATOMIC_NUMBER_MAP
from canvas.core.geometry import axial_periodic_direction
from canvas.core.structure import Structure


# ==============================================================================
# Crystallographic Point Group to Crystal System Mapping
# ==============================================================================
POINT_GROUP_TO_SYSTEM: Dict[str, str] = {
    # Triclinic System (21 SOEC, 56 TOEC)
    "1": "Triclinic", "-1": "Triclinic", "C1": "Triclinic", "Ci": "Triclinic",
    # Monoclinic System (13 SOEC, 32 TOEC)
    "2": "Monoclinic", "m": "Monoclinic", "2/m": "Monoclinic",
    "C2": "Monoclinic", "Cs": "Monoclinic", "C2h": "Monoclinic",
    # Orthorhombic System (9 SOEC, 20 TOEC)
    "222": "Orthorhombic", "mm2": "Orthorhombic", "mmm": "Orthorhombic",
    "D2": "Orthorhombic", "C2v": "Orthorhombic", "D2h": "Orthorhombic",
    # Tetragonal System
    "4": "Tetragonal", "-4": "Tetragonal", "4/m": "Tetragonal",
    "C4": "Tetragonal", "S4": "Tetragonal", "C4h": "Tetragonal",
    "422": "Tetragonal", "4mm": "Tetragonal", "-42m": "Tetragonal", "4/mmm": "Tetragonal",
    "D4": "Tetragonal", "C4v": "Tetragonal", "D2d": "Tetragonal", "D4h": "Tetragonal",
    # Trigonal System
    "3": "Trigonal", "-3": "Trigonal", "C3": "Trigonal", "C3i": "Trigonal", "S6": "Trigonal",
    "32": "Trigonal", "3m": "Trigonal", "-3m": "Trigonal",
    "D3": "Trigonal", "C3v": "Trigonal", "D3d": "Trigonal",
    # Hexagonal System
    "6": "Hexagonal", "-6": "Hexagonal", "6/m": "Hexagonal",
    "622": "Hexagonal", "6mm": "Hexagonal", "-6m2": "Hexagonal", "6/mmm": "Hexagonal",
    "C6": "Hexagonal", "C3h": "Hexagonal", "C6h": "Hexagonal",
    "D6": "Hexagonal", "C6v": "Hexagonal", "D3h": "Hexagonal", "D6h": "Hexagonal",
    # Cubic System (3 SOEC, 6 TOEC)
    "23": "Cubic", "m-3": "Cubic", "432": "Cubic", "-43m": "Cubic", "m-3m": "Cubic",
    "T": "Cubic", "Th": "Cubic", "O": "Cubic", "Td": "Cubic", "Oh": "Cubic",
}

# Standard Independent SOEC Representations
INDEP_SOEC_LABELS: Dict[str, List[str]] = {
    "Cubic": ["C11", "C12", "C44"],
    "Hexagonal": ["C11", "C12", "C13", "C33", "C44"],
    "Tetragonal": ["C11", "C12", "C13", "C33", "C44", "C66"],
    "Trigonal": ["C11", "C12", "C13", "C14", "C33", "C44"],
    "Orthorhombic": ["C11", "C22", "C33", "C44", "C55", "C66", "C12", "C13", "C23"],
    "Monoclinic": ["C11", "C22", "C33", "C44", "C55", "C66", "C12", "C13", "C23", "C15", "C25", "C35", "C46"],
    "Triclinic": ["All 21 components"],
}

# Standard Independent TOEC Representations
INDEP_TOEC_LABELS: Dict[str, List[str]] = {
    "Cubic": ["C111", "C112", "C123", "C144", "C166", "C456"],
    "Hexagonal": ["C111", "C112", "C113", "C123", "C133", "C155", "C222", "C333", "C344", "C355"],
    "Tetragonal": ["C111", "C112", "C113", "C123", "C133", "C144", "C155", "C166", "C333", "C344", "C366", "C456"],
    "Trigonal": ["C111", "C112", "C113", "C114", "C123", "C124", "C133", "C134", "C144", "C155", "C222", "C333", "C344", "C444"],
    "Orthorhombic": [
        "C111", "C112", "C113", "C122", "C123", "C133", "C144", "C155", "C166",
        "C222", "C223", "C233", "C244", "C255", "C266", "C333", "C344", "C355", "C366", "C456"
    ],
    "Monoclinic": ["32 independent components"],
    "Triclinic": ["All 56 independent components"],
}


# ==============================================================================
# Tensor Transformation Primitives & Kinematics
# ==============================================================================

def voigt_to_strain_tensor(eta: np.ndarray) -> np.ndarray:
    """
    Converts a 6-component engineering strain vector in Voigt notation into
    a 3x3 symmetric strain tensor.

    Args:
        eta (np.ndarray): 6-element Voigt engineering strain array
            [eta_1, eta_2, eta_3, eta_4, eta_5, eta_6].

    Returns:
        np.ndarray: 3x3 symmetric Cartesian strain tensor.
    """
    return np.array([
        [eta[0], 0.5 * eta[5], 0.5 * eta[4]],
        [0.5 * eta[5], eta[1], 0.5 * eta[3]],
        [0.5 * eta[4], 0.5 * eta[3], eta[2]],
    ], dtype=np.float64)


def compute_bond_matrix(rotation: np.ndarray) -> np.ndarray:
    """
    Computes the 6x6 Bond strain transformation matrix K(R) representing the
    rotation of second-order symmetric strain tensors:
        eta'_voigt = K(R) @ eta_voigt

    Args:
        rotation (np.ndarray): 3x3 orthogonal Cartesian rotation matrix R.

    Returns:
        np.ndarray: 6x6 transformation matrix K(R).
    """
    k_mat = np.zeros((6, 6), dtype=np.float64)
    for col in range(6):
        unit_v = np.zeros(6, dtype=np.float64)
        unit_v[col] = 1.0
        eps_tensor = voigt_to_strain_tensor(unit_v)
        # Tensor rotation under orthogonal group operation
        eps_rot = rotation @ eps_tensor @ rotation.T
        k_mat[:, col] = np.array([
            eps_rot[0, 0],
            eps_rot[1, 1],
            eps_rot[2, 2],
            2.0 * eps_rot[1, 2],
            2.0 * eps_rot[0, 2],
            2.0 * eps_rot[0, 1],
        ], dtype=np.float64)
    return k_mat


# ==============================================================================
# Master Crystallographic Structure Symmetry Auditor
# ==============================================================================

class CrystalSymmetry:
    """
    Master crystallographic symmetry auditor querying spglib and mapping
    spatial rotation groups into Cartesian transformation representations.
    """

    def __init__(self, structure: Structure, symprec: float = 1e-5) -> None:
        """
        Initializes the crystal symmetry auditor.

        Args:
            structure (Structure): Target atomic structure configuration.
            symprec (float): Tolerance threshold for symmetry detection in Å.
        """
        self.structure = structure
        self.symprec = symprec

        (
            self.rotations,
            self.point_group,
            self.space_group,
            self.space_group_number,
        ) = self._extract_symmetry_dataset()

        self.crystal_system = POINT_GROUP_TO_SYSTEM.get(self.point_group, "Unknown")

    def _extract_symmetry_dataset(self) -> Tuple[np.ndarray, str, str, int]:
        """
        Extracts Cartesian point group rotation operations, international space
        group symbol, space group number, and point group notation using spglib.

        Returns:
            Tuple[np.ndarray, str, str, int]:
                - rotations: (N_ops, 3, 3) Cartesian rotation matrices.
                - point_group: Point group symbol (e.g., 'm-3m').
                - space_group: Space group international symbol (e.g., 'Fm-3m').
                - space_group_number: International space group index (1-230).
        """
        if spglib is None:
            return np.array([np.eye(3, dtype=np.float64)]), "C1", "P1", 1

        lattice = self.structure.lattice
        positions = self.structure.frac_coords

        # Deterministic elemental atomic number resolution via canvas.constants SSOT
        atomic_numbers = [ATOMIC_NUMBER_MAP[str(el)] for el in self.structure.elements]
        cell = (lattice, positions, atomic_numbers)

        dataset = spglib.get_symmetry_dataset(cell, symprec=self.symprec)
        if dataset is None:
            return np.array([np.eye(3, dtype=np.float64)]), "C1", "P1", 1

        rotations_frac = dataset["rotations"]
        spg_symbol = str(dataset["international"])
        spg_number = int(dataset["number"])
        ptg_symbol = str(dataset["pointgroup"])

        # Basis transformation: R_cart = L^T @ R_frac @ (L^T)^(-1)
        rot_cart_list = []
        inv_lat_t = np.linalg.inv(lattice.T)
        for r_frac in rotations_frac:
            r_c = lattice.T @ r_frac @ inv_lat_t
            rot_cart_list.append(r_c)

        return np.array(rot_cart_list, dtype=np.float64), ptg_symbol, spg_symbol, spg_number


# ==============================================================================
# SOEC (Second-Order Elastic Constants) Symmetry Infrastructure
# ==============================================================================

def _build_voigt_21_keys() -> List[Tuple[int, int]]:
    """
    Generates all 21 unique upper-triangular Voigt index pairs sorted
    lexicographically: (i, j) with 0 <= i <= j <= 5.

    Returns:
        List[Tuple[int, int]]: List of 21 unique Voigt index pairs.
    """
    keys = []
    for i in range(6):
        for j in range(i, 6):
            keys.append((i, j))
    return keys


def _build_voigt_6_2d_keys() -> List[Tuple[int, int]]:
    """
    Generates the 6 unique in-plane Voigt index pairs for 2D materials
    from active indices {0, 1, 5} corresponding to {xx, yy, xy}.

    Returns:
        List[Tuple[int, int]]: In-plane index pairs.
    """
    active = [0, 1, 5]
    keys = []
    for i in active:
        for j in active:
            if j >= i:
                keys.append((i, j))
    return keys


VOIGT_21_KEYS: List[Tuple[int, int]] = _build_voigt_21_keys()
VOIGT_6_2D_KEYS: List[Tuple[int, int]] = _build_voigt_6_2d_keys()


def soec_vector_to_matrix_6x6(
    soec_vec: np.ndarray,
    keys: Sequence[Tuple[int, int]],
) -> np.ndarray:
    """
    Expands a 1D vector of unique SOEC components into a full 6x6 symmetric
    Voigt stiffness matrix.

    Args:
        soec_vec (np.ndarray): 1D array of unique component values.
        keys (Sequence[Tuple[int, int]]): Corresponding pair keys.

    Returns:
        np.ndarray: Full 6x6 symmetric elastic stiffness matrix.
    """
    c_mat = np.zeros((6, 6), dtype=np.float64)
    for val, (i, j) in zip(soec_vec, keys):
        c_mat[i, j] = val
        c_mat[j, i] = val
    return c_mat


def soec_matrix_to_vector(
    c_mat: np.ndarray,
    keys: Sequence[Tuple[int, int]],
) -> np.ndarray:
    """
    Extracts a 1D vector of unique components from a 6x6 stiffness matrix.

    Args:
        c_mat (np.ndarray): 6x6 stiffness matrix.
        keys (Sequence[Tuple[int, int]]): Tuple keys identifying unique elements.

    Returns:
        np.ndarray: Extracted 1D component vector.
    """
    return np.array([c_mat[i, j] for i, j in keys], dtype=np.float64)


class CrystalSOECSymmetry:
    """
    Group-theoretical Reynolds projector and SVD null-space auditor for
    second-order elastic constants (SOEC).
    """

    def __init__(
        self,
        structure: Structure,
        dimension: Literal["1d", "2d", "3d"] = "3d",
        symprec: float = 1e-5,
    ) -> None:
        """
        Audits SOEC crystal symmetry degrees of freedom.

        Args:
            structure (Structure): Undeformed equilibrium crystal structure.
            dimension (Literal["1d", "2d", "3d"]): Spatial periodicity class.
            symprec (float): Symmetry tolerance in Å.
        """
        self.structure = structure
        self.dimension = dimension
        self.symprec = symprec

        self.csym = CrystalSymmetry(structure, symprec=symprec)
        self.rotations = self.csym.rotations
        self.point_group = self.csym.point_group
        self.space_group = self.csym.space_group
        self.space_group_number = self.csym.space_group_number
        self.crystal_system = self.csym.crystal_system

        if dimension == "1d":
            axis = axial_periodic_direction(structure.lattice, structure.pbc, 0)
            self.keys = [(axis, axis)]
            self.num_unique = 1
            self.basis = np.ones((1, 1), dtype=np.float64)
            return

        if dimension == "2d":
            self.keys = VOIGT_6_2D_KEYS
            self.num_unique = len(self.keys)
        else:
            self.keys = VOIGT_21_KEYS
            self.num_unique = len(self.keys)

        self.key_to_idx = {k: i for i, k in enumerate(self.keys)}
        self.basis = self._build_symmetry_basis()

    def _build_symmetry_basis(self) -> np.ndarray:
        """
        Constructs the orthonormal basis matrix V_sym of the irreducible symmetry
        subspace for second-order elastic tensors via Reynolds group averaging.

        Returns:
            np.ndarray: Orthonormal basis matrix of shape (num_unique, num_independent).
        """
        n_unique = self.num_unique
        proj_matrix = np.zeros((n_unique, n_unique), dtype=np.float64)
        num_ops = len(self.rotations)

        # Elastic coefficients are dual to engineering strain: pull back each
        # tensor index with the transpose of the inverse strain transform.
        dual_ops = [np.linalg.inv(compute_bond_matrix(r)).T for r in self.rotations]

        for col, (u_i, u_j) in enumerate(self.keys):
            c_base = np.zeros((6, 6), dtype=np.float64)
            c_base[u_i, u_j] = 1.0
            c_base[u_j, u_i] = 1.0

            # Reynolds group average of the energy coefficients.
            c_avg = np.zeros((6, 6), dtype=np.float64)
            for dual in dual_ops:
                c_rot = dual @ c_base @ dual.T
                c_avg += c_rot
            c_avg /= float(num_ops)

            # Map symmetric averaged tensor back into unique vector representation
            for row, (r_i, r_j) in enumerate(self.keys):
                proj_matrix[row, col] = c_avg[r_i, r_j]

        # Orthonormal basis extraction via SVD on the idempotent projector
        u_mat, s_vals, _ = np.linalg.svd(proj_matrix)
        indep_mask = s_vals > 0.5
        n_indep = int(np.sum(indep_mask))
        return u_mat[:, :max(1, n_indep)]

    @property
    def num_independent(self) -> int:
        """Returns the number of symmetry-independent SOEC components."""
        return self.basis.shape[1]

    @property
    def independent_soec_labels(self) -> List[str]:
        """Returns the list of canonical independent SOEC component labels."""
        return INDEP_SOEC_LABELS.get(self.crystal_system, [])


# ==============================================================================
# TOEC (Third-Order Elastic Constants) Symmetry Infrastructure
# ==============================================================================

def _build_voigt_3d_keys() -> List[Tuple[int, int, int]]:
    """
    Generates all 56 unique, non-redundant 3D Voigt triplets sorted in
    lexicographical order: (i, j, k) with 0 <= i <= j <= k <= 5.

    Returns:
        List[Tuple[int, int, int]]: List of 56 index triplets.
    """
    keys = []
    for i in range(6):
        for j in range(i, 6):
            for k in range(j, 6):
                keys.append((i, j, k))
    return keys


def _build_voigt_2d_keys() -> List[Tuple[int, int, int]]:
    """
    Generates all 10 in-plane 2D Voigt triplets from active deformation
    indices {0, 1, 5} corresponding to {xx, yy, xy}.

    Returns:
        List[Tuple[int, int, int]]: List of 10 in-plane index triplets.
    """
    active = [0, 1, 5]
    keys = []
    for i in active:
        for j in active:
            if j < i:
                continue
            for k in active:
                if k < j:
                    continue
                keys.append((i, j, k))
    return keys


VOIGT_3D_KEYS: List[Tuple[int, int, int]] = _build_voigt_3d_keys()
VOIGT_2D_KEYS: List[Tuple[int, int, int]] = _build_voigt_2d_keys()


def toec_vector_to_tensor_6x6x6(
    toec_vec: np.ndarray,
    keys: Sequence[Tuple[int, int, int]],
) -> np.ndarray:
    """
    Expands a 1D vector of unique TOEC components into a full 6x6x6
    symmetric Voigt third-order tensor.

    Args:
        toec_vec (np.ndarray): 1D array of unique component values.
        keys (Sequence[Tuple[int, int, int]]): Triplet indexing keys.

    Returns:
        np.ndarray: Symmetric (6, 6, 6) Voigt tensor.
    """
    c_tensor = np.zeros((6, 6, 6), dtype=np.float64)
    for val, (i, j, k) in zip(toec_vec, keys):
        perms = {
            (i, j, k), (i, k, j), (j, i, k),
            (j, k, i), (k, i, j), (k, j, i),
        }
        for p_i, p_j, p_k in perms:
            c_tensor[p_i, p_j, p_k] = val
    return c_tensor


class CrystalTOECSymmetry:
    """
    Group-theoretical Reynolds projector and SVD null-space auditor for
    third-order elastic constants (TOEC).
    """

    def __init__(
        self,
        structure: Structure,
        dimension: Literal["1d", "2d", "3d"] = "3d",
        symprec: float = 1e-5,
    ) -> None:
        """
        Audits TOEC crystal symmetry degrees of freedom.

        Args:
            structure (Structure): Undeformed equilibrium crystal structure.
            dimension (Literal["1d", "2d", "3d"]): Spatial periodicity class.
            symprec (float): Symmetry tolerance in Å.
        """
        self.structure = structure
        self.dimension = dimension
        self.symprec = symprec

        self.csym = CrystalSymmetry(structure, symprec=symprec)
        self.rotations = self.csym.rotations
        self.point_group = self.csym.point_group
        self.space_group = self.csym.space_group
        self.space_group_number = self.csym.space_group_number
        self.crystal_system = self.csym.crystal_system

        if dimension == "1d":
            axis = axial_periodic_direction(structure.lattice, structure.pbc, 0)
            self.keys = [(axis, axis, axis)]
            self.num_unique = 1
            self.basis = np.ones((1, 1), dtype=np.float64)
            return

        if dimension == "2d":
            self.keys = VOIGT_2D_KEYS
            self.num_unique = len(self.keys)
        else:
            self.keys = VOIGT_3D_KEYS
            self.num_unique = len(self.keys)

        self.key_to_idx = {k: i for i, k in enumerate(self.keys)}
        self.basis = self._build_symmetry_basis()

    def _build_symmetry_basis(self) -> np.ndarray:
        """
        Constructs the orthonormal basis matrix V_sym of the irreducible symmetry
        subspace for third-order elastic tensors via Reynolds group averaging.

        Returns:
            np.ndarray: Orthonormal basis matrix of shape (num_unique, num_independent).
        """
        n_unique = self.num_unique
        proj_matrix = np.zeros((n_unique, n_unique), dtype=np.float64)
        num_ops = len(self.rotations)

        # Elastic coefficients are dual to engineering strain: pull back each
        # tensor index with the transpose of the inverse strain transform.
        dual_ops = [np.linalg.inv(compute_bond_matrix(r)).T for r in self.rotations]

        for col, (u_i, u_j, u_k) in enumerate(self.keys):
            c_base = np.zeros((6, 6, 6), dtype=np.float64)
            perms = {
                (u_i, u_j, u_k), (u_i, u_k, u_j), (u_j, u_i, u_k),
                (u_j, u_k, u_i), (u_k, u_i, u_j), (u_k, u_j, u_i),
            }
            for p_i, p_j, p_k in perms:
                c_base[p_i, p_j, p_k] = 1.0

            # Reynolds group average: C_avg = (1 / |G|) * sum_R T(R)[C_base]
            c_avg = np.zeros((6, 6, 6), dtype=np.float64)
            for dual in dual_ops:
                c_rot = np.einsum("abc,ia,jb,kc->ijk", c_base, dual, dual, dual)
                c_avg += c_rot
            c_avg /= float(num_ops)

            # Map symmetric tensor back into unique vector representation
            for row, (r_i, r_j, r_k) in enumerate(self.keys):
                proj_matrix[row, col] = c_avg[r_i, r_j, r_k]

        # Orthonormal basis extraction via SVD on the idempotent projector
        u_mat, s_vals, _ = np.linalg.svd(proj_matrix)
        indep_mask = s_vals > 0.5
        n_indep = int(np.sum(indep_mask))
        return u_mat[:, :max(1, n_indep)]

    @property
    def num_independent(self) -> int:
        """Returns the number of symmetry-independent TOEC components."""
        return self.basis.shape[1]

    @property
    def independent_toec_labels(self) -> List[str]:
        """Returns the list of canonical independent TOEC component labels."""
        return INDEP_TOEC_LABELS.get(self.crystal_system, [])

    @property
    def independent_soec_labels(self) -> List[str]:
        """Returns the list of canonical independent SOEC component labels."""
        return INDEP_SOEC_LABELS.get(self.crystal_system, [])
