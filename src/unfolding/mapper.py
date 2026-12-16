"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.unfolding.mapper
Author: CANVAS Core Development Team

Theoretical Foundations & Defect-Tolerant Topology:
===================================================
1. Generalized Allen-Ebbs-Boykin (AEB) Virtual-Lattice Formalism:
   Adheres to the commensurate reciprocal point algebra of P. B. Allen et al.
   (PRB 87, 085322, 2013) while generalizing the real-space translation group to
   non-stoichiometric defective supercells containing vacancies, interstitials,
   and local atomic relaxations:
       A_SC = M @ a_PC,    N_cells = |det(M)|.

2. Commensurate Reciprocal Manifold {G}:
   Discrete wavevectors G in the Primitive Brillouin Zone (PBZ) satisfying
   exp(i * 2*pi * G . T_SC) = 1, folding primitive wavevectors q_PC into the
   Supercell Brillouin Zone (SBZ):
       q_PC = K_SC @ M^{-T} + G.

3. Defect-Aware Virtual Crystal Site Registration (Vacancies & Interstitials):
   An ideal, unperturbed supercell contains exactly N_ideal = N_cells * N_prim
   crystallographic lattice sites located at:
       r_{l, kappa}^{ideal} = R_l + tau_{kappa},   l in [0, N_cells-1], kappa in [0, N_prim-1].
   - Substitutional / Relaxed Host Sites:
     Matched to the unique actual supercell atom i within radial tolerance defect_tol
     (default ~ 0.75 A), establishing ideal_site_map[l, kappa] = i.
   - Vacancy Sites (N_sc < N_ideal):
     If no physical supercell atom resides within defect_tol of r_{l, kappa}^{ideal},
     the site is registered as a Ghost / Vacancy site: ideal_site_map[l, kappa] = -1.
     During Bloch projection, ghost sites contribute strictly zero displacement amplitude.
   - Interstitial Sites (N_sc > N_ideal):
     Physical atoms in the supercell not assigned to any ideal host lattice site are
     classified into interstitial_indices. Each has a separate localized auxiliary
     orbit, with uniform weight over the reciprocal cosets.
"""

from __future__ import annotations

from typing import List, Optional, Tuple
from itertools import product
from scipy.optimize import linear_sum_assignment
import numpy as np

from canvas.core.structure import Structure
from canvas.phonon.force_constants import StrictForceConstants


def _minimum_images(vectors: np.ndarray, lattice: np.ndarray,
                    pbc: Tuple[bool, bool, bool]) -> Tuple[np.ndarray, np.ndarray]:
    """Cartesian minimum images and subtracted integer lattice translations.

    Componentwise fractional rounding is exact only for orthogonal cells.
    For skew cells, bound a complete image search using inverse-lattice norms.
    """
    vectors = np.asarray(vectors, dtype=float)
    periodic = np.asarray(pbc, dtype=bool)
    images = np.rint(vectors).astype(np.int64)
    images[..., ~periodic] = 0
    cartesian = (vectors - images) @ lattice
    gram = lattice @ lattice.T
    if np.allclose(gram, np.diag(np.diag(gram)), atol=1e-12, rtol=0):
        return cartesian, images
    inverse_norms = np.linalg.norm(np.linalg.inv(lattice), axis=0)
    for f, cart, image in zip(vectors.reshape(-1, 3), cartesian.reshape(-1, 3), images.reshape(-1, 3)):
        bound = np.linalg.norm(cart) * inverse_norms + 1e-10
        low = np.ceil(f - bound).astype(int)
        high = np.floor(f + bound).astype(int)
        low[~periodic] = 0
        high[~periodic] = 0
        shifts = np.asarray(list(product(*(range(low[d], high[d]+1) for d in range(3)))))
        candidates = (f - shifts) @ lattice
        best = np.argmin(np.sum(candidates**2, axis=1))
        cart[:] = candidates[best]
        image[:] = shifts[best]
    return cartesian, images


def _integer_matrix(matrix: np.ndarray) -> np.ndarray:
    raw = np.asarray(matrix, dtype=float)
    if raw.shape == (3,):
        raw = np.diag(raw)
    if raw.shape != (3, 3) or not np.all(np.isfinite(raw)):
        raise ValueError("Supercell matrix must be a finite integer 3x3 matrix")
    rounded = np.rint(raw)
    if not np.allclose(raw, rounded, atol=1e-10, rtol=0):
        raise ValueError("Supercell matrix must contain integers")
    integer_limit = float(2**63)
    if np.any(rounded < -integer_limit) or np.any(rounded >= integer_limit):
        raise ValueError("Supercell matrix entries exceed the signed int64 range")
    result = rounded.astype(np.int64)
    if abs(np.linalg.det(result)) < .5:
        raise ValueError("Singular supercell matrix")
    return result


def _quotient_points(matrix: np.ndarray) -> np.ndarray:
    """Enumerate Z^3 / row(matrix) using exact modular integer arithmetic.

    A breadth-first walk by the three lattice generators visits exactly det(M)
    cosets, without a heuristic search cube or rounding rational coordinates.
    """
    matrix = _integer_matrix(matrix)
    det = int(round(np.linalg.det(matrix)))
    order = abs(det)
    # Use the positive order before casting, avoiding negation of INT64_MIN.
    adj_float = np.rint(np.linalg.inv(matrix) * order)
    integer_limit = float(2**63)
    if (not np.all(np.isfinite(adj_float))
            or np.any(adj_float < -integer_limit)
            or np.any(adj_float >= integer_limit)):
        raise ValueError("Supercell quotient cofactors exceed the signed int64 range")
    adj = adj_float.astype(np.int64)
    generators = adj % order
    points = [(0, 0, 0)]
    seen = set(points)
    for point in points:
        for step in generators:
            nxt = tuple((np.asarray(point, dtype=np.int64) + step) % order)
            if nxt not in seen:
                seen.add(nxt)
                points.append(nxt)
    if len(points) != order:
        raise ValueError("Failed to enumerate supercell quotient")
    return np.asarray(sorted(points), dtype=float) / order


def get_commensurate_points(supercell_matrix: np.ndarray) -> np.ndarray:
    """Reciprocal cosets in PBZ fractions, satisfying G @ M.T = integer."""
    points = _quotient_points(_integer_matrix(supercell_matrix).T)
    return points - np.floor(points + .5)


class UnfoldingMapper:
    """
    Manages geometric, topological, and defect-tolerant coordinate mappings between
    reference primitive cells and arbitrary (pristine or defective) supercells.
    """

    def __init__(
        self,
        fc_data: StrictForceConstants,
        supercell_matrix: Optional[np.ndarray] = None,
        symprec: float = 1e-4,
        defect_tol: float = 0.75,
        reference_primitive: Optional[Structure] = None,
    ) -> None:
        """
        Initializes the unfolding topological mapper.

        Args:
            fc_data (StrictForceConstants): Force constants container holding primitive and supercell.
            supercell_matrix (Optional[np.ndarray]): Explicit 3x3 integer supercell expansion matrix.
            symprec (float): Symmetry tolerance for pristine coordinate matching (Angstroms).
            defect_tol (float): Maximum Cartesian relaxation radius (Angstroms) allowed when
                matching relaxed supercell atoms to ideal reference lattice sites before
                declaring a site vacant (-1) or interstitial. Defaults to 0.75 A.
            reference_primitive: Ideal host. When supplied, fc_data.primitive is
                the actual periodic motif; fc_data.supercell remains its IFC
                displacement sampling cell, not the motif being unfolded.
        """
        self.fc = fc_data
        # With an explicit host reference, fc_data remains an intact periodic
        # IFC container: its primitive is the actual defective motif, and its
        # supercell is the larger finite-displacement sampling cell.
        self.periodic_fc = reference_primitive is not None
        self.primitive: Structure = (
            Structure.coerce(reference_primitive) if self.periodic_fc else fc_data.primitive
        )
        self.supercell: Structure = fc_data.primitive if self.periodic_fc else fc_data.supercell
        self.symprec: float = float(symprec)
        self.defect_tol = float(defect_tol)
        if not np.isfinite(self.defect_tol) or self.defect_tol <= 0:
            raise ValueError("defect_tol must be positive and finite")

        self.num_prim: int = self.primitive.num_atoms
        self.num_sc: int = self.supercell.num_atoms

        # 1. Determine supercell expansion matrix M: A_SC = M @ a_PC
        if supercell_matrix is not None:
            self.supercell_matrix = _integer_matrix(supercell_matrix)
        else:
            m_float = self.supercell.lattice @ np.linalg.inv(self.primitive.lattice)
            self.supercell_matrix = _integer_matrix(np.rint(m_float))

        if not np.allclose(self.supercell_matrix @ self.primitive.lattice,
                           self.supercell.lattice, atol=self.symprec, rtol=0):
            raise ValueError("Supercell lattice must equal M @ reference primitive lattice")

        self.multiplicity: int = int(round(abs(np.linalg.det(self.supercell_matrix))))
        if self.multiplicity <= 0:
            raise ValueError("[UnfoldingMapper] Singular supercell transformation matrix!")

        self.num_ideal_sc: int = self.multiplicity * self.num_prim

        # 2. Compute commensurate points {G} in fractional coordinates of PBZ
        self.commensurate_points: np.ndarray = get_commensurate_points(self.supercell_matrix)

        # 3. Resolve primitive lattice translations inside supercell (trans_s, trans_p)
        self._set_internal_translations()

        # 4. Register virtual lattice sites, vacancies, interstitials, and permutation maps
        self.ideal_site_map: np.ndarray = np.full((self.multiplicity, self.num_prim), -1, dtype=np.int64)
        self.sc_to_prim_map: np.ndarray = np.zeros(self.num_sc, dtype=np.int64)
        self.sc_cell_idx: np.ndarray = np.zeros(self.num_sc, dtype=np.int64)
        self.vacancy_sites: List[Tuple[int, int]] = []
        self.interstitial_indices: List[int] = []
        self.is_defective: bool = False

        self._register_virtual_lattice_and_permutations()

    def _set_internal_translations(self) -> None:
        """
        Determines the N_cells primitive lattice translation vectors inside the supercell.
        - trans_s: Fractional coordinates with respect to the supercell lattice (N_cells, 3).
        - trans_p: Integer coordinates with respect to the primitive lattice (N_cells, 3).
        """
        self.trans_s = _quotient_points(self.supercell_matrix)
        self.trans_p = np.rint(self.trans_s @ self.supercell_matrix)

    def _register_virtual_lattice_and_permutations(self) -> None:
        """
        Constructs both the Virtual-Lattice site map (handling arbitrary vacancies and
        interstitials) and the translation permutation table index_map (with -1 for vacancies).
        """
        inv_m = np.linalg.inv(self.supercell_matrix)
        prim_frac_in_sc = self.primitive.frac_coords @ inv_m
        sc_frac = self.supercell.frac_coords
        sc_lat = self.supercell.lattice
        pbc = self.supercell.pbc

        if self.num_sc == 0:
            raise ValueError("Cannot unfold an empty structure")
        assigned_sc_atoms = set()
        ideal_positions = (self.trans_s[:, None, :] + prim_frac_in_sc[None, :, :]).reshape(-1, 3)
        distances, _ = _minimum_images(sc_frac[None, :, :] - ideal_positions[:, None, :], sc_lat, pbc)
        distances = np.linalg.norm(distances, axis=-1)
        # Global one-to-one matching maximizes the number of matched sites before
        # minimizing their distances. Greedy matching can invent vacancy pairs.
        unmatched_cost = max(self.num_ideal_sc, self.num_sc) + 1.0
        cost = np.full((self.num_ideal_sc, self.num_sc + self.num_ideal_sc), unmatched_cost)
        cost[:, :self.num_sc] = np.where(distances <= self.defect_tol,
                                        distances / self.defect_tol, 2 * unmatched_cost)
        rows, cols = linear_sum_assignment(cost)
        flat_sites = self.ideal_site_map.reshape(-1)
        for site, atom in zip(rows, cols):
            if atom < self.num_sc and distances[site, atom] <= self.defect_tol:
                l_idx, kappa = divmod(site, self.num_prim)
                flat_sites[site] = atom
                self.sc_to_prim_map[atom] = kappa
                self.sc_cell_idx[atom] = l_idx
                assigned_sc_atoms.add(int(atom))
        self.vacancy_sites = [tuple(site) for site in np.argwhere(self.ideal_site_map < 0)]

        # 2. Identify remaining unassigned supercell atoms as interstitials
        for sc_idx in range(self.num_sc):
            if sc_idx not in assigned_sc_atoms:
                self.interstitial_indices.append(sc_idx)
                # Map interstitial to its nearest primitive sublattice basis kappa for mass/phase reference
                pos_s = sc_frac[sc_idx]
                pos_p = pos_s @ self.supercell_matrix
                diff_p = self.primitive.frac_coords - pos_p
                vectors_p, _ = _minimum_images(diff_p, self.primitive.lattice, self.primitive.pbc)
                dists_p = np.linalg.norm(vectors_p, axis=1)
                self.sc_to_prim_map[sc_idx] = int(np.argmin(dists_p))

                # Nearest translation cell index l
                diff_t = self.trans_s - (pos_s - prim_frac_in_sc[self.sc_to_prim_map[sc_idx]])
                vectors_t, _ = _minimum_images(diff_t, sc_lat, pbc)
                dists_t = np.linalg.norm(vectors_t, axis=1)
                self.sc_cell_idx[sc_idx] = int(np.argmin(dists_t))

        self.sc_prim_map = self.sc_to_prim_map
        self.substitution_indices = []
        self.relaxed_indices = []
        self.lattice_shifts_cart = np.zeros((self.num_sc, 3))
        for l_idx, kappa in np.ndindex(self.ideal_site_map.shape):
            atom = int(self.ideal_site_map[l_idx, kappa])
            if atom < 0:
                continue
            ideal = prim_frac_in_sc[kappa] + self.trans_s[l_idx]
            # Choose the representative of the ideal site next to this actual
            # basis atom; wrapping by a supercell vector also changes its gauge.
            displacement, image = _minimum_images(sc_frac[atom] - ideal, sc_lat, pbc)
            self.lattice_shifts_cart[atom] = (self.trans_s[l_idx] + image) @ sc_lat
            if self.supercell.elements[atom] != self.primitive.elements[kappa]:
                self.substitution_indices.append(atom)
            if np.linalg.norm(displacement) > self.symprec:
                self.relaxed_indices.append(atom)
        for atom in self.interstitial_indices:
            self.lattice_shifts_cart[atom] = self.supercell.cartesian_coords[atom]

        self.is_defective = bool(self.vacancy_sites or self.interstitial_indices
                                 or self.substitution_indices or self.relaxed_indices)
        # Build translations on the ideal topology, not on distorted coordinates.
        order = self.multiplicity
        keys = np.rint(self.trans_s * order).astype(np.int64) % order
        lookup = {tuple(key): i for i, key in enumerate(keys)}
        translated_cells = np.asarray([
            [lookup[tuple((target - shift) % order)] for target in keys]
            for shift in keys], dtype=int)
        # virtual_index_map includes vacant OUTPUT sites, required by P^2=P.
        self.virtual_index_map = self.ideal_site_map[translated_cells].reshape(
            self.multiplicity, self.num_ideal_sc)
        self.index_map = np.full((self.multiplicity, self.num_sc), -1, dtype=np.int64)
        for atom in range(self.num_sc):
            if atom not in self.interstitial_indices:
                l_idx, kappa = self.sc_cell_idx[atom], self.sc_to_prim_map[atom]
                self.index_map[:, atom] = self.ideal_site_map[translated_cells[:, l_idx], kappa]
        identity = np.flatnonzero(np.max(np.abs(self.trans_s), axis=1) < 1e-12)[0]
        self.index_map[identity, self.interstitial_indices] = self.interstitial_indices

    def fold_qpoint(self, q_prim_frac: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Decomposes a primitive wavevector q_PC (fractional) into supercell wavevector
        K_SC (in SBZ) and the matching commensurate reciprocal vector G:
            q_PC = K_SC @ inv(M).T + G
        """
        q_prim_frac = np.asarray(q_prim_frac, dtype=float)
        if q_prim_frac.shape != (3,) or not np.all(np.isfinite(q_prim_frac)):
            raise ValueError("q must be a finite fractional 3-vector")
        q_sc = q_prim_frac @ self.supercell_matrix.T
        k_sc = q_sc - np.rint(q_sc)

        inv_m = np.linalg.inv(self.supercell_matrix)
        diff_pbz = q_prim_frac - (k_sc @ inv_m.T)

        delta = diff_pbz - self.commensurate_points
        errors = np.max(np.abs(delta - np.rint(delta)), axis=1)
        index = int(np.argmin(errors))
        tolerance = getattr(self, "_q_symmetry_prec", 1e-8)
        if errors[index] > tolerance:
            raise ValueError("Folded q does not match a commensurate reciprocal coset")
        return k_sc, self.commensurate_points[index]


__all__ = ["UnfoldingMapper", "get_commensurate_points"]
