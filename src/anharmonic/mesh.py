"""Certified reciprocal-space orbits of ordered three-phonon processes."""

import numpy as np

from canvas.anharmonic.triplets import AnharmonicTripletEngine
from canvas.phonon.displacement_symmetry import _supercell_maps, symmetry_operations


def _cell_actions(cell, idx, shifts, n, tol, operations):
    """Index supercell maps by the corresponding primitive rotation."""
    homes = AnharmonicTripletEngine.get_home_cell_sc_indices(
        n, cell.num_atoms, idx, shifts
    )
    return {
        tuple(frac.ravel()): (perm, matrix, maps)
        for perm, matrix, frac, maps in _supercell_maps(cell, homes, tol, operations)
    }


def _harmonic_actions(fc, tol, operations):
    """Restrict the geometric group to mass- and IFC2-preserving actions."""
    cell = fc.primitive
    maps = _cell_actions(
        fc.supercell,
        fc.prim_indices,
        fc.r_lattice_shifts,
        cell.num_atoms,
        tol,
        operations,
    )
    masses = np.asarray(cell.masses)
    blocks = fc.ifc.transpose(0, 2, 1, 3)
    tolerance = 1e-10 * np.max(np.abs(blocks))
    for key, (perm, matrix, indices) in maps.items():
        if not np.array_equal(masses, masses[perm]):
            continue
        rotated = matrix.T @ blocks @ matrix
        target = blocks[perm[:, None], indices]
        if np.max(abs(rotated - target)) <= tolerance:
            yield key, (perm, matrix, indices)


def _covariant_rotations(engine):
    """Require both FC tensors and the site masses to respect the rotation.

    Use the active cubic blocks, including the numerical sparsity cutoff.
    Translations in nonsymmorphic operations are included by reanchoring
    every image on its rotated home site. No rotation is fitted to the IFCs.
    """
    fc = engine.fc2
    n = engine.num_prim
    tol = min(engine.symmetry_prec, 1e-8)
    ops = symmetry_operations(fc.primitive, tol, unique_rotations=True)
    quadratic = dict(_harmonic_actions(fc, tol, ops))
    if (
        engine.supercell_3rd is fc.supercell
        and np.array_equal(fc.prim_indices, engine.prim_idx_3rd)
        and np.array_equal(fc.r_lattice_shifts, engine.r_shifts_3rd)
    ):
        cubic = quadratic
    else:
        cubic = _cell_actions(
            engine.supercell_3rd, engine.prim_idx_3rd, engine.r_shifts_3rd, n, tol, ops
        )
    fc3 = engine.ifc3.transpose(0, 2, 4, 1, 3, 5)
    j, k, i = engine.active_j, engine.active_k_sc, engine.active_i_sc
    scale3 = np.max(np.abs(fc3), initial=0.0)
    for key in quadratic:
        if key not in cubic or key == (1, 0, 0, 0, 1, 0, 0, 0, 1):
            continue
        perm, matrix, _ = quadratic[key]
        indices = cubic[key][2]
        # For a signed Cartesian rotation each output has one source.
        signed = matrix.dtype.kind == "i"
        if signed:
            axes = np.abs(matrix).argmax(axis=0)
            sign = matrix[axes, np.arange(3)]
            factors = np.einsum("a,b,c->abc", sign, sign, sign)
            order = np.arange(27).reshape(3, 3, 3)[np.ix_(axes, axes, axes)]
        # Bound temporary tensor copies independently of the number of sites.
        for start in range(0, len(j), 4096):
            a, b, c = (x[start : start + 4096] for x in (j, k, i))
            target = fc3[perm[a], indices[a, b], indices[a, c]]
            target[np.max(abs(target), axis=(1, 2, 3)) < engine.calc_sparse_tol] = 0
            source = fc3[a, b, c]
            if signed:
                rotated = source.reshape(-1, 27)[:, order] * factors
            else:
                rotated = np.einsum(
                    "nabc,ai,bj,ck->nijk",
                    source,
                    matrix,
                    matrix,
                    matrix,
                    optimize=True,
                )
            if np.max(abs(rotated - target)) > 1e-10 * scale3:
                break
        else:
            yield np.array(key).reshape(3, 3)


def _mesh_map(rotation, addresses, mesh, shift):
    """Map a Gamma or half-shifted coset bijectively in integer arithmetic."""
    mapped = (addresses + shift) @ rotation - shift
    nearest = np.rint(mapped)
    if np.max(abs(mapped - nearest)) > 1e-8:
        return None
    targets = np.ravel_multi_index((nearest.astype(int) % mesh).T, mesh)
    if len(np.unique(targets)) != len(addresses):
        return None
    return targets


class ScatteringMesh:
    """Map q stars and the two ordered internal legs, retaining every weight."""

    def __init__(self, engine, addresses, frequencies, tetrahedra=None):
        self.num_q = engine.num_q
        self.reduce_pairs = engine.triplet_symmetry
        self.exchange = False
        identity = np.arange(len(frequencies))
        maps = [identity]
        shift = engine._mesh_shift * 0.5
        mesh = np.asarray(engine.mesh)
        if engine.qpoint_symmetry or engine.triplet_symmetry:
            # Time reversal follows from real force constants, including
            # non-centrosymmetric crystals. It survives failed spatial checks.
            rotations = [np.eye(3)]
            rotations.extend(_covariant_rotations(engine))
            valid = frequencies > engine.freq_cutoff
            for rotation in rotations:
                transform = np.linalg.inv(rotation) / mesh[:, None] * mesh
                for action in (transform, -transform):
                    primary = _mesh_map(action, addresses, mesh, shift)
                    if primary is None:
                        continue
                    if len(frequencies) != self.num_q:
                        other = _mesh_map(action, addresses, mesh, 0.0)
                        if other is None:
                            continue
                        primary = np.r_[primary, other + self.num_q]
                    if any(np.array_equal(primary, m) for m in maps):
                        continue
                    if tetrahedra is not None and not tetrahedra.preserves(action):
                        continue
                    if not np.array_equal(valid, valid[primary]):
                        continue
                    if not np.allclose(
                        frequencies[valid],
                        frequencies[primary][valid],
                        rtol=1e-10,
                        atol=1e-10,
                    ):
                        continue
                    maps.append(primary)
        self.maps = np.array(maps)
        if self.reduce_pairs:
            # Exchange does not follow from momentum conservation alone.
            # Asymmetric input tensors retain both orderings.
            blocks = engine.ifc3.transpose(0, 2, 4, 1, 3, 5)
            for plane in blocks:
                peak = np.max(abs(plane), axis=(2, 3, 4))
                active = peak >= engine.calc_sparse_tol
                if not np.array_equal(active, active.T) or not np.allclose(
                    plane,
                    plane.transpose(1, 0, 2, 4, 3),
                    atol=1e-13 * peak.max(),
                    rtol=1e-10,
                ):
                    break
            else:
                self.exchange = True
        primary = self.maps[:, : self.num_q]
        self.actions = (
            primary.argmin(axis=0)
            if engine.qpoint_symmetry
            else np.zeros(self.num_q, dtype=int)
        )
        self.sources = primary[self.actions, np.arange(self.num_q)]
        self.representatives, self.weights = np.unique(self.sources, return_counts=True)
        self.total_pairs = 0
        self.unique_pairs = 0

    def pairs(self, iq, partners):
        """Return seeds, direct and reversed counts, and ordered reconstruction.

        A map must fix the exterior q modulo a reciprocal vector. Internal
        exchange changes the sign of the Bose difference and interchanges
        the two absorption delta functions.
        """
        if self.reduce_pairs:
            little_group = self.maps[self.maps[:, iq] == iq]
            direct = little_group.min(axis=0)
        else:
            direct = self.maps[0]
        reverse = np.zeros(len(partners), dtype=bool)
        if self.exchange:
            reverse = direct[partners] < direct
            direct = np.minimum(direct, direct[partners])
        seeds, restore = np.unique(direct, return_inverse=True)
        forward = np.bincount(restore[~reverse], minlength=len(seeds))
        backward = np.bincount(restore[reverse], minlength=len(seeds))
        self.total_pairs += len(partners)
        self.unique_pairs += len(seeds)
        return seeds, forward, backward, restore, reverse
