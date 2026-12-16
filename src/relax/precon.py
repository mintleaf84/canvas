"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.relax.precon
Author: CANVAS Core Development Team

Mathematical Foundations & Coupled Block-Diagonal Preconditioning:
==================================================================
1. Distance-Decaying Graph Laplacian Preconditioner (ExpPrecon):
   Constructs an isotropic elastic network matrix P_atoms over atomic pair connections
   r_ij < r_cut:
       c(r_ij) = -mu * exp( -A * (r_ij / r_NN - 1.0) )
   with diagonal regularization and translational zero-mode stabilization:
       P_ii = - sum_{j != i} c(r_ij) + mu * c_stab

2. Coupled Cell + Atomic Block-Diagonal Metric:
   When variable-cell relaxation is active (relax_cell=True), the optimization state
   vector x = [x_cell, x_atoms] contains N_cell (6 for Frechet or 9 for Direct)
   dimensionless lattice degrees of freedom followed by M = len(free_idx) atomic
   fractional degrees of freedom.
   The total preconditioner operator is formulated as a block-diagonal metric:
       P_total = diag( mu_cell * I_{N_cell},  P_atoms )
   where mu_cell = 2.0 * mu provides balanced bulk-modulus preconditioning for the
   cell strain block while P_atoms preconditions the internal atomic coordinates.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu, spsolve

from canvas.core.geometry import minimum_image

if TYPE_CHECKING:
    from canvas.core.structure import Structure
    from canvas.potentials.base import BasePotential


def compute_mic_displacement_matrix(
    struct: Structure,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes pairwise Euclidean distance matrix and displacement vectors under the
    Minimum Image Convention (MIC) across periodic boundaries.
    """
    frac = struct.frac_coords
    lattice = struct.lattice

    ds = frac[np.newaxis, :, :] - frac[:, np.newaxis, :]
    dr_matrix = minimum_image(ds @ lattice, lattice, struct.pbc)
    distances = np.linalg.norm(dr_matrix, axis=-1)

    return distances, dr_matrix


def estimate_nearest_neighbor_distance(struct: Structure) -> float:
    """
    Estimates the characteristic nearest-neighbor bond distance r_NN across the system.
    """
    distances, _ = compute_mic_displacement_matrix(struct)
    n_atoms = len(distances)
    if n_atoms <= 1:
        return 2.50

    np.fill_diagonal(distances, np.inf)
    min_per_atom = np.min(distances, axis=1)
    r_nn = float(np.max(min_per_atom))

    return max(r_nn, 0.80)


class ExpPrecon:
    """
    Exponential cutoff graph-Laplacian preconditioner supporting full 3N coordinates,
    Selective-Dynamics compressed subspaces, and coupled Cell + Atom optimization vectors.
    """

    def __init__(
        self,
        A: float = 3.0,
        r_cut: Optional[float] = None,
        r_nn: Optional[float] = None,
        mu: Optional[float] = None,
        mu_cell: Optional[float] = None,
        c_stab: float = 0.10,
    ) -> None:
        self.A: float = float(A)
        self.r_cut: Optional[float] = float(r_cut) if r_cut is not None else None
        self.r_nn: Optional[float] = float(r_nn) if r_nn is not None else None
        self.mu: Optional[float] = float(mu) if mu is not None else None
        self.mu_cell: Optional[float] = float(mu_cell) if mu_cell is not None else None
        self.c_stab: float = float(c_stab)

        self.P_sparse: Optional[sparse.csc_matrix] = None
        self.lu_solver = None
        self.last_positions: Optional[np.ndarray] = None
        self.n_atoms: int = 0
        self.free_idx: Optional[np.ndarray] = None

    def estimate_mu(
        self,
        struct: Structure,
        potential: BasePotential,
        H_scale: float = 1e-2,
    ) -> float:
        """
        Calibrates optimal stiffness scale mu via finite-difference probing of low-frequency modes.
        """
        if self.r_nn is None:
            self.r_nn = estimate_nearest_neighbor_distance(struct)

        cart = struct.cartesian_coords
        box_min = np.min(cart, axis=0)
        box_max = np.max(cart, axis=0)
        lengths = np.maximum(box_max - box_min, 1.0)

        h_amp = H_scale * self.r_nn
        sine_term = np.sin(np.pi * (cart - box_min) / lengths)
        v = h_amp * sine_term

        if struct.selective_mask is not None:
            v = np.where(struct.selective_mask, v, 0.0)

        v_flat = v.reshape(-1)
        if np.linalg.norm(v_flat) < 1e-10:
            self.mu = 1.0
            self.mu_cell = 2.0
            return self.mu

        try:
            _, f_orig, _ = potential.compute(struct)

            probe_struct = struct.copy()
            probe_struct.cartesian_coords = cart + v
            _, f_probe, _ = potential.compute(probe_struct)

            delta_f = (f_probe - f_orig).reshape(-1)
            lhs = -float(np.dot(delta_f, v_flat))
        except Exception:
            self.mu = 10.0
            self.mu_cell = 20.0
            return self.mu

        self.mu = 1.0
        self.build(struct)
        p1_v = self._dot_atoms_only(v)
        rhs = float(np.dot(p1_v.reshape(-1), v_flat))

        if rhs > 1e-12 and lhs > 0.0:
            self.mu = max(1.0, lhs / rhs)
        else:
            self.mu = 10.0

        self.mu_cell = 2.0 * self.mu
        self.P_sparse = None
        self.lu_solver = None
        return self.mu

    def build(self, struct: Structure) -> None:
        """
        Assembles the sparse N x N graph-Laplacian preconditioner matrix and caches
        the active selective dynamics index mapping.
        """
        if self.r_nn is None:
            self.r_nn = estimate_nearest_neighbor_distance(struct)
        if self.r_cut is None:
            self.r_cut = 2.0 * self.r_nn
        if self.mu is None:
            self.mu = 10.0
        if self.mu_cell is None:
            self.mu_cell = 2.0 * self.mu

        self.n_atoms = struct.num_atoms
        if struct.selective_mask is not None:
            self.free_idx = np.where(struct.selective_mask.flatten())[0]
        else:
            self.free_idx = np.arange(3 * self.n_atoms)

        distances, _ = compute_mic_displacement_matrix(struct)

        mask = (distances < self.r_cut) & (distances > 1e-6)
        i_idx, j_idx = np.where(mask)

        rij = distances[i_idx, j_idx]
        coeffs = -self.mu * np.exp(-self.A * (rij / self.r_nn - 1.0))

        if struct.selective_mask is not None:
            is_atom_mobile = np.any(struct.selective_mask, axis=1)
            valid_bonds = is_atom_mobile[i_idx] & is_atom_mobile[j_idx]
            i_idx = i_idx[valid_bonds]
            j_idx = j_idx[valid_bonds]
            coeffs = coeffs[valid_bonds]

        diag_entries = np.zeros(self.n_atoms, dtype=np.float64)
        np.add.at(diag_entries, i_idx, -coeffs)
        diag_entries += self.mu * self.c_stab

        if struct.selective_mask is not None:
            fixed_atoms = ~np.any(struct.selective_mask, axis=1)
            diag_entries[fixed_atoms] = 1.0

        rows = np.concatenate([i_idx, np.arange(self.n_atoms)])
        cols = np.concatenate([j_idx, np.arange(self.n_atoms)])
        data = np.concatenate([coeffs, diag_entries])

        p_coo = sparse.coo_matrix((data, (rows, cols)), shape=(self.n_atoms, self.n_atoms))
        self.P_sparse = p_coo.tocsc()

        try:
            self.lu_solver = splu(self.P_sparse)
        except Exception:
            self.lu_solver = None

        self.last_positions = struct.cartesian_coords.copy()

    def should_rebuild(self, struct: Structure, threshold_fraction: float = 0.40) -> bool:
        """
        Determines whether atomic displacement warrants rebuilding the preconditioner.
        """
        if self.P_sparse is None or self.last_positions is None or self.r_nn is None:
            return True
        max_dr = float(np.max(np.linalg.norm(struct.cartesian_coords - self.last_positions, axis=1)))
        return max_dr > (threshold_fraction * self.r_nn)

    def _split_cell_and_atoms(self, vec: np.ndarray) -> Tuple[Optional[np.ndarray], np.ndarray]:
        """
        Detects whether a 1D optimization vector contains leading cell DOFs (6 or 9)
        followed by atomic DOFs, and splits them cleanly.
        """
        n_free = len(self.free_idx) if self.free_idx is not None else 3 * self.n_atoms
        if vec.ndim == 1:
            if vec.size == 6 + n_free:
                return vec[:6], vec[6:]
            if vec.size == 9 + n_free:
                return vec[:9], vec[9:]
            if n_free > 0 and vec.size in (6, 9) and vec.size != n_free:
                return vec, np.zeros(0, dtype=np.float64)
        return None, vec

    def _expand_to_3n(self, vec: np.ndarray) -> Tuple[np.ndarray, bool]:
        """
        Embeds a potentially compressed 1D selective-dynamics vector into full (N, 3) space.
        """
        full_size = 3 * self.n_atoms
        if vec.ndim == 1 and vec.size != full_size and self.free_idx is not None and vec.size == len(self.free_idx):
            full_vec = np.zeros(full_size, dtype=np.float64)
            full_vec[self.free_idx] = vec
            return full_vec.reshape(self.n_atoms, 3), True
        return vec.reshape(self.n_atoms, 3), False

    def _solve_atoms_only(self, atom_forces: np.ndarray) -> np.ndarray:
        """Solves P_atoms * f_tilde = atom_forces on the atomic block."""
        if atom_forces.size == 0:
            return atom_forces
        orig_shape = atom_forces.shape
        f_mat, is_subspace = self._expand_to_3n(atom_forces)
        f_tilde = np.zeros_like(f_mat)

        for d in range(3):
            b = f_mat[:, d]
            if self.lu_solver is not None:
                f_tilde[:, d] = self.lu_solver.solve(b)
            else:
                f_tilde[:, d] = spsolve(self.P_sparse, b)

        if is_subspace and self.free_idx is not None:
            return f_tilde.flatten()[self.free_idx]
        return f_tilde.reshape(orig_shape)

    def _dot_atoms_only(self, atom_vec: np.ndarray) -> np.ndarray:
        """Evaluates P_atoms * v on the atomic block."""
        if atom_vec.size == 0:
            return atom_vec
        orig_shape = atom_vec.shape
        v_mat, is_subspace = self._expand_to_3n(atom_vec)
        pv = np.zeros_like(v_mat)

        for d in range(3):
            pv[:, d] = self.P_sparse.dot(v_mat[:, d])

        if is_subspace and self.free_idx is not None:
            return pv.flatten()[self.free_idx]
        return pv.reshape(orig_shape)

    def solve(self, forces: np.ndarray) -> np.ndarray:
        """
        Solves P_total * f_tilde = forces across coupled cell and atomic degrees of freedom.
        """
        if self.P_sparse is None:
            raise RuntimeError("Preconditioner has not been built. Call .build(struct) first.")

        cell_part, atom_part = self._split_cell_and_atoms(forces)
        atom_solved = self._solve_atoms_only(atom_part)

        if cell_part is not None:
            c_scale = max(self.mu_cell or 10.0, 1.0)
            cell_solved = cell_part / c_scale
            return np.concatenate([cell_solved, atom_solved])
        return atom_solved

    def dot_vector(self, v: np.ndarray) -> np.ndarray:
        """
        Evaluates matrix-vector product: P_total * v across coupled cell and atomic DOFs.
        """
        if self.P_sparse is None:
            raise RuntimeError("Preconditioner matrix is not assembled.")

        cell_part, atom_part = self._split_cell_and_atoms(v)
        atom_dotted = self._dot_atoms_only(atom_part)

        if cell_part is not None:
            c_scale = max(self.mu_cell or 10.0, 1.0)
            cell_dotted = cell_part * c_scale
            return np.concatenate([cell_dotted, atom_dotted])
        return atom_dotted

    def inner_product(self, u: np.ndarray, v: np.ndarray) -> float:
        """
        Evaluates the metric inner product: <u, v>_P = u^T * P_total * v.
        """
        pu = self.dot_vector(u)
        return float(np.sum(pu * v))


__all__ = [
    "ExpPrecon",
    "compute_mic_displacement_matrix",
    "estimate_nearest_neighbor_distance",
]
