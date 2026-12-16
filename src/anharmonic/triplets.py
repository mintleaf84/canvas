"""CANVAS anharmonic IFC3 geometry, symmetry, and acoustic sum rules.

The compact third-order tensor is stored as

    phi[p, a, k, b, i, c] = d^3 E / (d u_(p,0),a d u_k,b d u_i,c)

with shape (n_primitive, 3, n_supercell, 3, n_supercell, 3).
Only the first atom is fixed in the home primitive cell. The other two
indices include all periodic supercell images. The scalar potential's
third derivative is symmetric under the complete S3 permutation group,
provided periodic translations are applied consistently.

IMPORTANT PHYSICAL LIMITATIONS
-----------------------------
* A finite supercell represents a periodically aliased IFC3 tensor. It cannot
  distinguish long-ranged force constants from their periodic images.
* Candidate-pair discovery uses a *configurable graph-reach heuristic*. For
  message-passing potentials it is not a proof that all nonzero IFC3 entries
  are represented. Validate force-constant convergence with supercell size
  and pair-support radius.
* The ASR residual on a compact tensor must be computed by summing over all
  supercell images of either unfixed atom. Summing the primitive first index
  alone is not a valid third acoustic sum rule. Full S3 equivalence relates
  the three physical constraints; the code enforces both explicit sums and
  S3 symmetry by alternating orthogonal projections.
* S3 completion after finite differences uses the displacement-pair schedule
  to distinguish unsampled blocks from sampled numerical zeros.
"""

from __future__ import annotations

import itertools
import sys
import warnings
from typing import List, Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree

from canvas.core.structure import Structure


class AnharmonicTripletEngine:
    """Algorithms for periodic IFC3 geometry, permutation symmetry, and ASR."""

    _PERMUTATIONS = tuple(itertools.permutations(range(3)))

    @staticmethod
    def _validate_compact_tensor(tensor: np.ndarray) -> Tuple[int, int]:
        """Verify the canonical compact IFC3 dimensions before any projection."""
        if tensor.ndim != 6 or tensor.shape[1] != 3 or tensor.shape[3] != 3 or tensor.shape[5] != 3:
            raise ValueError("IFC3 must have shape (n_prim,3,n_sc,3,n_sc,3).")
        np_, _, ns, _, ns2, _ = tensor.shape
        if ns != ns2 or np_ < 1 or ns < np_:
            raise ValueError("Inconsistent primitive/supercell IFC3 dimensions.")
        if not np.all(np.isfinite(tensor)):
            raise ValueError("IFC3 contains NaN or infinite values.")
        return int(np_), int(ns)

    @staticmethod
    def compute_supercell_inradius(supercell: Structure) -> float:
        """Return half the minimum interplanar lattice spacing (a conservative bound).

        This is NOT generally the exact Wigner-Seitz inradius of a skew cell.
        It is used only for diagnostics, never as a correctness proof for MIC.
        """
        lat = np.asarray(supercell.lattice, dtype=float)
        vol = abs(float(np.linalg.det(lat)))
        if vol <= 1e-12:
            raise ValueError("The supercell lattice is singular.")
        heights = []
        for i in range(3):
            area = np.linalg.norm(np.cross(lat[(i + 1) % 3], lat[(i + 2) % 3]))
            if area <= 1e-12:
                raise ValueError("The supercell has a degenerate lattice plane.")
            heights.append(vol / area)
        return 0.5 * float(min(heights))

    @classmethod
    def get_home_cell_sc_indices(
        cls, num_prim: int, num_sc: int,
        prim_indices: np.ndarray, r_shifts: np.ndarray,
    ) -> List[int]:
        """Locate exactly one zero-translation image per primitive basis atom."""
        idx = np.asarray(prim_indices, dtype=int)
        shifts = np.asarray(r_shifts, dtype=float)
        if idx.shape != (num_sc,) or shifts.shape != (num_sc, 3):
            raise ValueError("Invalid prim_indices or r_shifts dimensions.")
        if np.any((idx < 0) | (idx >= num_prim)):
            raise ValueError("Primitive atom indices are out of range.")
        result = []
        for p in range(num_prim):
            candidates = np.flatnonzero((idx == p) & np.all(np.abs(shifts) < 1e-4, axis=1))
            if len(candidates) != 1:
                raise RuntimeError(
                    f"Expected exactly one home-cell image of primitive atom {p}; "
                    f"found {len(candidates)}."
                )
            result.append(int(candidates[0]))
        return result

    @staticmethod
    def _mic_distances(supercell: Structure) -> np.ndarray:
        """Calculate exact MIC distances, including unreduced skew lattices."""
        from canvas.geometry.geometry.periodic_geometry import (
            minimum_image,
        )

        positions = np.asarray(supercell.cartesian_coords, dtype=float)
        periodic = np.asarray(supercell.pbc, dtype=bool)
        lattice = np.asarray(supercell.lattice, dtype=float)[periodic]
        distance = np.zeros((len(positions), len(positions)))
        for i in range(len(positions)):
            for j in range(i):
                delta = positions[i] - positions[j]
                # Only periodic lattice vectors generate equivalent images.
                # A nonperiodic box length must not join distant fragments.
                if np.any(periodic):
                    delta = minimum_image(delta, lattice)
                distance[i, j] = distance[j, i] = np.linalg.norm(delta)
        return distance

    @classmethod
    def find_interacting_pairs(
        cls, primitive: Structure, supercell: Structure,
        prim_indices: np.ndarray, r_shifts: np.ndarray, cutoff: float,
        graph_hops: int = 2,
    ) -> List[Tuple[int, int]]:
        """Discover candidate displacement pairs in a periodic supercell.

        A direct cutoff graph represents single-hop local interactions. A
        graph-distance <= ``graph_hops`` closure approximates the effective
        support of many-body/message-passing potentials. The default of two
        preserves the old shared-neighbor behavior. Increasing ``graph_hops``
        enlarges the candidate set but does not make it formally complete.

        The returned pairs specify which pairs of displaced atoms (home-cell
        reference j, supercell atom k) receive finite-difference evaluations;
        they do not impose a third-atom cutoff on the computed forces.
        """
        if not np.isfinite(cutoff) or cutoff <= 0:
            raise ValueError("cutoff must be a positive finite length.")
        if graph_hops < 1:
            raise ValueError("graph_hops must be at least one.")
        inradius = cls.compute_supercell_inradius(supercell)
        if cutoff > inradius + 1e-4:
            warnings.warn(
                "Pair cutoff exceeds half the minimum supercell plane spacing; "
                "the supercell may alias distinct periodic interactions.",
                RuntimeWarning, stacklevel=2,
            )
        n_sc = int(supercell.num_atoms)
        home = cls.get_home_cell_sc_indices(
            int(primitive.num_atoms), n_sc, prim_indices, r_shifts
        )
        distance = cls._mic_distances(supercell)
        adjacency = distance <= cutoff + 1e-5
        reachable = np.eye(n_sc, dtype=bool)
        frontier = reachable.copy()
        # Boolean-semiring graph reachability; integer matrix multiplication
        # is used explicitly to avoid relying on bool matmul conventions.
        a_int = adjacency.astype(np.int8)
        for _ in range(int(graph_hops)):
            frontier = (frontier.astype(np.int32) @ a_int.astype(np.int32)) > 0
            reachable |= frontier
        return [
            (p, k) for p, j in enumerate(home) for k in range(n_sc)
            if reachable[j, k]
        ]

    @staticmethod
    def build_translation_lookup_table(
        supercell: Structure, prim_indices: np.ndarray, r_shifts: np.ndarray,
    ) -> np.ndarray:
        """Map atomic images under each supercell Bravais translation.

        trans_map[c, t] represents the periodic image of atom t after
        subtracting the Bravais shift of atom c. The first dimension is an
        *atomic* index, but the mapping depends only on its lattice shift.

        Failures or ambiguous translations raise an error. Silent identity
        fallbacks corrupt the S3 group action and must never be used.
        """
        n = int(supercell.num_atoms)
        idx = np.asarray(prim_indices, dtype=int)
        shifts = np.asarray(r_shifts, dtype=float)
        if idx.shape != (n,) or shifts.shape != (n, 3):
            raise ValueError("Inconsistent translation mapping inputs.")
        fractional = shifts @ np.linalg.inv(np.asarray(supercell.lattice, dtype=float))
        # Search periodic translations in the infinity norm. A nonperiodic
        # fourth coordinate separates primitive sites with identical shifts.
        periodic = np.asarray(supercell.pbc, dtype=bool)

        def coordinates(values):
            reduced = values.copy()
            reduced[:, periodic] %= 1.0
            # A tiny negative input may round to exactly 1 after the modulus.
            reduced[:, periodic] %= 1.0
            return np.column_stack((reduced, idx))

        tree = cKDTree(coordinates(fractional), boxsize=np.r_[periodic, 0.0])
        unique, centers = np.unique(fractional, axis=0, return_inverse=True)
        result = np.empty((len(unique), n), dtype=np.int64)
        for c, origin in enumerate(unique):
            distances, sites = tree.query(
                coordinates(fractional - origin), k=2, p=np.inf,
                distance_upper_bound=1e-5,
            )
            invalid = ~np.isfinite(distances[:, 0]) | np.isfinite(distances[:, 1])
            if invalid.any():
                raise RuntimeError(
                    "Periodic translation mapping is not uniquely defined for "
                    f"shift {origin} and atom {np.flatnonzero(invalid)[0]}. "
                    "Check r_shifts and supercell/primitive atom mapping."
                )
            result[c] = sites[:, 0]
            if len(np.unique(result[c])) != n:
                raise RuntimeError(f"Nonbijective translation for shift {origin}.")
        return result[centers.reshape(-1)]

    @classmethod
    def symmetrize_s3_permutations(
        cls, tensor: np.ndarray, prim_indices: np.ndarray,
        ref_sc_indices: List[int], trans_map: np.ndarray,
        *, sampled_pairs: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Compute the exact six-element S3 Reynolds average for compact IFC3.

        For each (j0,k,i), let A=(j0,k,i) denote supercell atom indices.
        For each permutation p of (0,1,2):
          1. Recenter all atom positions by -R_(A[p[0]]).
          2. Read the existing tensor with A[p[0]] at the home-cell index.
          3. Permute Cartesian tensor axes back to (j,k,i).
        By default this is an orthogonal projection averaging all six
        contributions. For a partially sampled tensor, average only the
        permutations whose two displaced atoms were evaluated. A sampled
        zero participates and a triplet with no sampled permutation stays zero.
        """
        original = np.asarray(tensor, dtype=float)
        n_prim, n_sc = cls._validate_compact_tensor(original)
        idx = np.asarray(prim_indices, dtype=int)
        home = np.asarray(ref_sc_indices, dtype=int)
        tm = np.asarray(trans_map, dtype=int)
        if idx.shape != (n_sc,) or home.shape != (n_prim,) or tm.shape != (n_sc, n_sc):
            raise ValueError("S3 mapping arrays have incompatible shapes.")
        if np.any((tm < 0) | (tm >= n_sc)):
            raise ValueError("S3 translation map contains out-of-range indices.")
        if sampled_pairs is not None and sampled_pairs.shape != (n_prim, n_sc):
            raise ValueError("S3 sampled-pair mask has incompatible shape.")
        if np.any((idx < 0) | (idx >= n_prim)) or np.any(
            (home < 0) | (home >= n_sc)
        ):
            raise ValueError("S3 atom indices out of range.")
        # Vectorize one anchor plane at a time. Keep all six additions in
        # their original order, including physically sampled zero blocks.
        blocks = original.transpose(0, 2, 4, 1, 3, 5)
        out = np.zeros_like(original)
        sites = np.arange(n_sc)
        for jp, jsc in enumerate(home):
            atoms = (jsc, sites[:, None], sites[None, :])
            acc = out[jp].transpose(1, 3, 0, 2, 4)
            count = np.zeros((n_sc, n_sc), dtype=int)
            for perm in cls._PERMUTATIONS:
                a, b, c = (atoms[x] for x in perm)
                pb, kb = idx[a], tm[a, b]
                values = blocks[pb, kb, tm[a, c]]
                axes = tuple(np.argsort(perm) + 2)
                values = values.transpose(0, 1, *axes)
                if sampled_pairs is None:
                    acc += values
                    count += 1
                else:
                    used = np.asarray(sampled_pairs[pb, kb], dtype=bool)
                    np.add(acc, values, out=acc, where=used[..., None, None, None])
                    count += used
            acc /= np.maximum(count, 1)[..., None, None, None]
        return out

    @classmethod
    def compute_max_asr_drift(
        cls, ifc3: np.ndarray, prim_indices: Optional[np.ndarray] = None,
        ref_sc_indices: Optional[List[int]] = None,
        trans_map: Optional[np.ndarray] = None,
    ) -> float:
        """Measure the largest translational residual in eV/Angstrom cubed.

        With the periodic mapping, also sum the first atom over the entire
        supercell, holding a home image of the second atom fixed. Without it
        only the two explicit supercell indices can be tested.
        """
        ifc3 = np.asarray(ifc3)
        if ifc3.size == 0:
            return 0.0
        cls._validate_compact_tensor(ifc3)
        drift = max(float(abs(ifc3.sum(axis=a)).max()) for a in (2, 4))
        if all(x is not None for x in (prim_indices, ref_sc_indices, trans_map)):
            blocks = ifc3.transpose(0, 2, 4, 1, 3, 5)
            for keys in cls._first_leg_planes(prim_indices, ref_sc_indices, trans_map):
                drift = max(drift, float(abs(blocks[keys].sum(axis=0)).max()))
        return drift

    @staticmethod
    def _first_leg_planes(idx, home, translations):
        """Fix atom k0 and read (j,k0,i) after subtracting the shift of j."""
        idx = np.asarray(idx, dtype=int)
        translations = np.asarray(translations, dtype=int)
        for k in home:
            yield idx[:, None], translations[:, k, None], translations

    @classmethod
    def _asr_without_permutation(cls, tensor, idx, home, tm, support, iters, tol):
        """Project all physical lattice sums without averaging permutations."""
        blocks = tensor.transpose(0, 2, 4, 1, 3, 5).copy()

        def subtract_mean(values, mask, axis):
            if mask is None:
                values -= values.mean(axis=axis, keepdims=True)
            else:
                count = mask.sum(axis=axis, keepdims=True)
                correction = values.sum(axis=axis, keepdims=True)
                correction /= np.maximum(count, 1)[..., None, None, None]
                values -= mask[..., None, None, None] * correction

        result = blocks.transpose(0, 3, 1, 4, 2, 5)
        for _ in range(iters):
            subtract_mean(blocks, support, 1)
            subtract_mean(blocks, support, 2)
            for keys in cls._first_leg_planes(idx, home, tm):
                plane = blocks[keys]
                mask = None if support is None else support[keys]
                subtract_mean(plane, mask, 0)
                blocks[keys] = plane
            residual = cls.compute_max_asr_drift(result, idx, home, tm)
            if residual <= tol:
                break
        else:
            warnings.warn(
                f"ASR residual {residual:.3e} exceeds {tol:.3e} after {iters} sweeps.",
                RuntimeWarning, stacklevel=2,
            )
        return result

    @classmethod
    def _triplet_support(cls, primitive, supercell, prim_indices, r_shifts, cutoff):
        """An entry survives iff some periodic embedding has all edges <= cutoff."""
        from ._geometry import joint_images
        n, ns = primitive.num_atoms, supercell.num_atoms
        home = cls.get_home_cell_sc_indices(n, ns, prim_indices, r_shifts)
        distances = cls._mic_distances(supercell)
        positions = supercell.cartesian_coords
        support = np.zeros((n, ns, ns), dtype=bool)
        for j, h in enumerate(home):
            neighbors = np.flatnonzero(distances[h] <= cutoff+1e-9)
            for k in neighbors:
                for i in neighbors[neighbors <= k]:
                    if distances[k, i] <= cutoff+1e-9:
                        pairs = joint_images(positions[k]-positions[h], positions[i]-positions[h],
                                             supercell.lattice, cutoff=cutoff,
                                             pbc=supercell.pbc)
                        support[j, k, i] = support[j, i, k] = len(pairs) > 0
        return support

    @classmethod
    def _enforce_supported_asr(cls, tensor, support, supercell, idx, shifts,
                               max_iters, tol):
        """Coupled ASR/S3 projection constrained to a permutation-invariant support.

        Mean subtraction uses only allowed entries, so ASR never recreates
        interactions removed by the physical triplet diameter cutoff.
        """
        if max_iters < 1 or not np.isfinite(tol) or tol < 0:
            raise ValueError("max_iters must be >=1 and tol must be finite and >=0.")
        n, ns = cls._validate_compact_tensor(tensor)
        home = cls.get_home_cell_sc_indices(n, ns, idx, shifts)
        tm = cls.build_translation_lookup_table(supercell, idx, shifts)
        mask = support[:, None, :, None, :, None]
        t = np.array(tensor, copy=True) * mask
        for _ in range(max_iters):
            for axis in (2, 4):
                count = mask.sum(axis=axis, keepdims=True)
                correction = np.divide(t.sum(axis=axis, keepdims=True), count,
                                       out=np.zeros_like(t.sum(axis=axis, keepdims=True)), where=count > 0)
                t -= correction * mask
            t = cls.symmetrize_s3_permutations(t, idx, home, tm) * mask
            residual = cls.compute_max_asr_drift(t)
            if residual <= tol:
                break
        else:
            warnings.warn(f"Cutoff-constrained S3/ASR did not converge in {max_iters} sweeps "
                          f"(residual={residual:.3e}).", RuntimeWarning, stacklevel=2)
        return t

    @classmethod
    def enforce_third_order_asr(
        cls, ifc3: np.ndarray,
        supercell: Optional[Structure] = None,
        prim_indices: Optional[np.ndarray] = None,
        r_shifts: Optional[np.ndarray] = None,
        supercell_to_prim_map: Optional[np.ndarray] = None,
        max_iters: int = 25, tol: float = 1e-7,
    ) -> np.ndarray:
        """Alternately project onto translational ASR and S3 subspaces.

        For each fixed (j,b,k,g,a), sum_i Phi = 0, and similarly sum_k Phi=0.
        The least-squares correction for an unconstrained full index set is
        the arithmetic mean along that axis. Unlike sparse active-set
        corrections, full-axis corrections are unambiguous orthogonal
        projections; they may populate previously zero blocks. This is
        expected and should be checked with IFC3 support-convergence tests.

        If mapping arguments are omitted, only the explicitly representable
        ASR constraints and interchange of the last two atom indices are
        enforced. No unphysical sum over the primitive index is imposed.
        """
        t = np.array(ifc3, dtype=float, copy=True)
        n_prim, n_sc = cls._validate_compact_tensor(t)
        if max_iters < 1 or not np.isfinite(tol) or tol < 0:
            raise ValueError("max_iters must be >=1 and tol must be finite and >=0.")
        idx = prim_indices if prim_indices is not None else supercell_to_prim_map
        full_s3 = supercell is not None and idx is not None and r_shifts is not None
        if full_s3:
            home = cls.get_home_cell_sc_indices(n_prim, n_sc, idx, r_shifts)
            tm = cls.build_translation_lookup_table(supercell, idx, r_shifts)
        else:
            warnings.warn(
                "Incomplete periodic mapping: enforcing only k/i ASR and k<->i symmetry.",
                RuntimeWarning, stacklevel=2,
            )
        last = np.inf
        for iteration in range(1, int(max_iters) + 1):
            # Orthogonal projection onto sum_k Phi = 0.
            t -= np.mean(t, axis=2, keepdims=True)
            # Orthogonal projection onto sum_i Phi = 0.
            t -= np.mean(t, axis=4, keepdims=True)
            if full_s3:
                t = cls.symmetrize_s3_permutations(t, idx, home, tm)
            else:
                t = 0.5 * (t + t.transpose(0, 1, 4, 5, 2, 3))
            last = cls.compute_max_asr_drift(t)
            if last <= tol:
                sys.stdout.write(
                    f">>> [AnharmonicTriplets] S3/ASR converged in {iteration} "
                    f"iterations (max residual={last:.3e} eV/Angstrom^3).\n"
                )
                break
        else:
            warnings.warn(
                f"S3/ASR projection did not converge in {max_iters} iterations "
                f"(max residual={last:.3e}).",
                RuntimeWarning, stacklevel=2,
            )
        return t


__all__ = ["AnharmonicTripletEngine"]
