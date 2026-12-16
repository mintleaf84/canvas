"""Phonon little-group representation matrices and mode characters.

This module retains the historical PhononIrrepsAnalyzer API.  It operates on
mass-weighted phonon eigenvectors in the lattice-periodic (Convention 1) gauge:

    u_{l,kappa} = e_kappa(q) / sqrt(M_kappa) * exp(i q . R_l).

Atomic positions are row fractional vectors, whereas spglib rotations act on
column fractional vectors: x' = R x + t.  The corresponding reciprocal
fractional wavevector is the row vector q' = q @ inv(R).

This module computes operation characters; it does NOT assign Mulliken labels.
In particular, a single eigenvector's expectation value is not a complete
character of a degenerate phonon multiplet.  A frequency array is required to
identify the degenerate subspace, but is absent from the original public API.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np
import spglib

from canvas.core.structure import Structure
from canvas.phonon.solver import StrictPhononSolver


def _rotation_product_table(rotations: np.ndarray) -> Optional[np.ndarray]:
    lookup = {tuple(r.ravel()): i for i, r in enumerate(rotations)}
    products = [[lookup.get(tuple((r @ s).ravel()), -1) for s in rotations]
                for r in rotations]
    indices = np.asarray(products, dtype=int)
    return None if np.any(indices < 0) else indices


def _small_representation_characters(
    rotations: np.ndarray, translations: np.ndarray, q_frac: np.ndarray,
    products: np.ndarray, operators: np.ndarray,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Enumerate the small irreps for the input Seitz representatives.

    The Bloch phase of {R|t}{S|u} relative to the chosen representative
    of RS is the multiplier of the twisted regular representation. The
    center splits that representation into isotypic blocks of size d**2.
    Each block contains d copies of an irrep of dimension d.
    """
    order = len(rotations)
    index = np.arange(order)
    shifts = (translations[:, None] + np.einsum('gij,hj->ghi', rotations, translations)
              - translations[products])
    cells = np.rint(shifts)
    if np.max(np.abs(shifts - cells)) > 1e-6:
        return None
    factors = np.exp(-2j * np.pi * (cells @ q_frac))
    for i, row in enumerate(products):
        if np.max(np.abs(operators[i] @ operators - factors[i, :, None, None]
                         * operators[row])) > 1e-6:
            return None

    regular = np.zeros((order, order, order), dtype=complex)
    regular[index[:, None], products, index[None, :]] = factors
    right_quotients = np.argsort(products, axis=0)
    blocks = [np.eye(order, dtype=complex)]
    for g in index:
        # Average L_g under conjugation by each regular operator L_a.
        conjugates = right_quotients[products[:, g], index]
        weights = factors[:, g] * factors[conjugates, index].conj()
        central = np.einsum('a,aij->ij', weights, regular[conjugates]) / order
        for hermitian in ((central + central.conj().T) / 2,
                          (central - central.conj().T) / (2j)):
            refined = []
            for basis in blocks:
                eigenvalues, vectors = np.linalg.eigh(basis.conj().T @ hermitian @ basis)
                cuts = np.flatnonzero(np.diff(eigenvalues) > 1e-7) + 1
                if cuts.size:
                    refined.extend(basis @ v for v in np.split(vectors, cuts, axis=1))
                else:
                    refined.append(basis)
            blocks = refined

    sizes = np.array([b.shape[1] for b in blocks])
    dims = np.rint(np.sqrt(sizes)).astype(int)
    if not np.array_equal(dims**2, sizes):
        return None
    chars = np.array([np.trace(b.conj().T @ regular @ b, axis1=1, axis2=2) / d
                      for b, d in zip(blocks, dims)])
    if not np.allclose(chars @ chars.conj().T / order, np.eye(len(dims)), atol=1e-7):
        return None

    # Number all small irreps by dimension and characters on lexically sorted
    # primitive rotations. The numbering is independent of mode frequencies.
    operations = sorted(index, key=lambda i: tuple(rotations[i].ravel()))
    keys = np.round(np.stack((chars[:, operations].real, chars[:, operations].imag), axis=-1), 8)
    numbering = sorted(range(len(dims)), key=lambda i: (dims[i], *keys[i].ravel()))
    return chars[numbering], dims[numbering]


class PhononIrrepsAnalyzer:
    """Compute little-group operations and phonon representation characters.

    All original constructor and public method signatures are preserved.
    ``degenerate_tol`` is retained for compatibility; it cannot be applied
    without frequencies, so characters returned here are per eigenvector.
    """

    def __init__(
        self,
        primitive: Structure,
        symprec: float = 1e-5,
    ) -> None:
        if not np.isfinite(symprec) or symprec <= 0:
            raise ValueError("symprec must be finite and positive")
        self.primitive = primitive
        self.symprec = float(symprec)
        self.lattice = np.asarray(primitive.lattice, dtype=float)
        self.b_recip = np.asarray(primitive.reciprocal_lattice, dtype=float)
        self.num_prim = int(primitive.num_atoms)
        self._frac = np.asarray(primitive.frac_coords, dtype=float)
        self._elements = list(primitive.elements)
        if self.lattice.shape != (3, 3) or self.b_recip.shape != (3, 3):
            raise ValueError("Lattice and reciprocal lattice must be 3x3")
        if self._frac.shape != (self.num_prim, 3):
            raise ValueError("Invalid fractional coordinates")
        if not np.all(np.isfinite(self.lattice)) or abs(np.linalg.det(self.lattice)) < 1e-12:
            raise ValueError("Singular or invalid primitive lattice")

        # Preserve the original atomic-number source, but fail explicitly on
        # unknown chemical symbols rather than passing malformed spglib input.
        numbers = [Structure.ELEMENT_TO_Z[el] for el in self._elements]
        dataset = spglib.get_symmetry_dataset(
            (self.lattice, self._frac, numbers), symprec=self.symprec
        )
        if dataset is None:
            raise RuntimeError("spglib could not determine crystal symmetry")
        self.rotations = np.asarray(dataset.rotations, dtype=int)
        self.translations = np.asarray(dataset.translations, dtype=float)
        if self.rotations.ndim != 3 or self.rotations.shape[1:] != (3, 3):
            raise RuntimeError("spglib returned malformed rotations")
        if self.translations.shape != (len(self.rotations), 3):
            raise RuntimeError("spglib returned malformed translations")

    @staticmethod
    def _q_vector(q_frac: np.ndarray) -> np.ndarray:
        q = np.asarray(q_frac, dtype=float)
        if q.shape != (3,) or not np.all(np.isfinite(q)):
            raise ValueError("q_frac must be a finite three-vector")
        return q

    def get_little_group_operations(
        self, q_frac: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return space-group operations whose reciprocal action fixes q modulo G.

        For row coordinates q and an integer direct rotation R, reciprocal
        fractional coordinates transform as q' = q @ inv(R), NOT q @ R.T.
        The difference q' - q must be integral for a little-group operation.
        """
        q = self._q_vector(q_frac)
        little_rotations: List[np.ndarray] = []
        little_translations: List[np.ndarray] = []
        for r, t in zip(self.rotations, self.translations):
            transformed = q @ np.linalg.inv(r.astype(float))
            residual = transformed - q
            residual -= np.rint(residual)
            if np.max(np.abs(residual)) < 1e-8:
                little_rotations.append(r)
                little_translations.append(t)
        if not little_rotations:
            raise RuntimeError("No little-group operations found (identity missing)")
        return (np.asarray(little_rotations, dtype=int),
                np.asarray(little_translations, dtype=float))

    def _atom_mapping_with_shifts(
        self, r: np.ndarray, t: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Map each basis atom and return its *integer* Bravais cell shift.

        For source kappa and mapped basis atom kappa':

            R @ tau_kappa + t = tau_kappa' + L_kappa.

        L_kappa is integral; it must not be replaced by the space-group
        fractional translation ``t`` in a Bloch phase.  Chemical species are
        checked, since geometric coincidence alone is insufficient.
        """
        r = np.asarray(r, dtype=int)
        t = np.asarray(t, dtype=float)
        if r.shape != (3, 3) or t.shape != (3,):
            raise ValueError("Rotation/translation shapes must be 3x3 and 3")
        mapping = np.full(self.num_prim, -1, dtype=int)
        shifts = np.zeros((self.num_prim, 3), dtype=int)
        used: set[int] = set()
        for i in range(self.num_prim):
            transformed = self._frac[i] @ r.T + t
            candidates = []
            for j in range(self.num_prim):
                if self._elements[j] != self._elements[i]:
                    continue
                delta = transformed - self._frac[j]
                nearest = np.rint(delta)
                # symprec is measured in Angstrom, not fractional units.
                mismatch = (delta - nearest) @ self.lattice
                if np.linalg.norm(mismatch) <= max(self.symprec * 2.0, 1e-9):
                    candidates.append((j, nearest.astype(int)))
            if len(candidates) != 1:
                raise RuntimeError(
                    f"Symmetry operation has {len(candidates)} matches for atom {i}"
                )
            j, shift = candidates[0]
            if j in used:
                raise RuntimeError(f"Symmetry mapping is not bijective (atom {j})")
            mapping[i], shifts[i] = j, shift
            used.add(j)
        if len(used) != self.num_prim:
            raise RuntimeError("Incomplete symmetry atom mapping")
        return mapping, shifts

    def _build_atom_mapping(self, r: np.ndarray, t: np.ndarray) -> np.ndarray:
        """Return a validated species-preserving permutation of basis atoms."""
        mapping, _ = self._atom_mapping_with_shifts(r, t)
        return mapping

    def compute_transformation_matrix(
        self,
        r: np.ndarray,
        t: np.ndarray,
        q_frac: np.ndarray,
    ) -> np.ndarray:
        """Represent (R|t) on mass-weighted Convention-1 phonon amplitudes.

        For source atom kappa mapped onto kappa' with integer cell shift L:

          U_{kappa',kappa}(q) = R_cart exp[-2*pi*i * q' . L],
          q' = q @ inv(R),  R_cart = A.T @ R @ inv(A.T).

        For a little-group element, q' = q + G and both momenta denote the
        same lattice-periodic Bloch gauge.  The action is unitary to numerical
        accuracy when R is a crystallographic rotation and equal-species atoms
        have identical masses.  At non-little-group operations this matrix
        instead maps the q-sector to the q'-sector.
        """
        q = self._q_vector(q_frac)
        r = np.asarray(r, dtype=int)
        t = np.asarray(t, dtype=float)
        mapping, shifts = self._atom_mapping_with_shifts(r, t)
        q_rot = q @ np.linalg.inv(r.astype(float))
        r_cart = self.lattice.T @ r @ np.linalg.inv(self.lattice.T)
        dim = 3 * self.num_prim
        result = np.zeros((dim, dim), dtype=np.complex128)
        for source, target in enumerate(mapping):
            phase = np.exp(-2j * np.pi * float(q_rot @ shifts[source]))
            result[3 * target:3 * target + 3,
                   3 * source:3 * source + 3] = phase * r_cart
        return result

    def assign_mode_characters(
        self,
        q_cart: np.ndarray,
        eigenvectors: np.ndarray,
        degenerate_tol: float = 1e-2,
    ) -> List[Dict[str, complex]]:
        """Compute <e_m|U_g|e_m> for each eigenvector and little-group operation.

        The output contract is the original list of ``{'Op_1': complex, ...}``
        dictionaries.  For an isolated nondegenerate mode the expectation is
        the mode character.  For a degenerate multiplet, individual diagonal
        expectations depend on the chosen eigenvector basis: obtain its true
        representation character by summing the expectations over all modes
        in the frequency-degenerate subspace.  Since no frequencies are passed
        to this API, ``degenerate_tol`` cannot be used to identify such groups.
        """
        if not np.isfinite(degenerate_tol) or degenerate_tol < 0:
            raise ValueError("degenerate_tol must be finite and nonnegative")
        q_cart = np.asarray(q_cart, dtype=float)
        if q_cart.shape != (3,) or not np.all(np.isfinite(q_cart)):
            raise ValueError("q_cart must be a finite three-vector")
        eig = np.asarray(eigenvectors, dtype=np.complex128)
        dim = 3 * self.num_prim
        if eig.ndim != 2 or eig.shape[0] != dim or not np.all(np.isfinite(eig)):
            raise ValueError(f"eigenvectors must have shape ({dim}, num_modes)")
        if not np.allclose(eig.conj().T @ eig, np.eye(eig.shape[1]), atol=1e-6):
            raise ValueError("Eigenvectors must be orthonormal")
        q_frac = q_cart @ np.linalg.inv(self.b_recip)
        rotations, translations = self.get_little_group_operations(q_frac)
        operators = [self.compute_transformation_matrix(r, t, q_frac)
                     for r, t in zip(rotations, translations)]
        result: List[Dict[str, complex]] = []
        for mode in range(eig.shape[1]):
            vector = eig[:, mode]
            result.append({f"Op_{index + 1}": complex(np.vdot(vector, op @ vector))
                           for index, op in enumerate(operators)})
        return result
