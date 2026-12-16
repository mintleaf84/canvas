"""Bounded, species-preserving input-cell and periodic common-cell matching."""

from __future__ import annotations

from collections import Counter
from itertools import product
from numbers import Real
from functools import reduce
from math import gcd

import numpy as np
from scipy.optimize import linear_sum_assignment

from canvas.geometry.geometry.cell_geometry import CellGeometry
from canvas.geometry.geometry.lattice_reduction import reduce_cell
from canvas.geometry.structures.model import Structure


def _validated(structure):
    if not isinstance(structure, Structure):
        raise ValueError('Matching requires core Structure inputs.')
    result = CellGeometry._working_structure(structure)
    if not result.num_atoms:
        raise ValueError('Matching requires nonempty structures.')
    if any(not isinstance(symbol, str) or not symbol for symbol in result.atomic_species):
        raise ValueError('Species must be nonempty element labels.')
    return result


def _basis_candidates(first, second, tolerance, periodic=None):
    """Enumerate unimodular maps with reduced-basis coefficients in [-2, 2]."""
    if periodic is not None and not periodic.any():
        return [np.eye(3, dtype=int)]
    vectors = np.array([v for v in product(range(-2, 3), repeat=3) if any(v)])
    metric = first @ first.T
    trial = vectors @ second
    lengths = np.einsum('ij,ij->i', trial, trial)
    # Bounds induced by a relative row-vector discrepancy of tolerance.
    allowance = (2 * tolerance + tolerance ** 2) * np.sqrt(np.outer(metric.diagonal(), metric.diagonal()))
    rows = [vectors[np.abs(lengths - metric[i, i]) <= allowance[i, i]] for i in range(3)]
    if periodic is not None:
        for i in range(3):
            if periodic[i]:
                rows[i] = rows[i][np.all(rows[i][:, ~periodic] == 0, axis=1)]
            else:
                rows[i] = np.array([v for v in rows[i] if abs(v[i]) == 1 and np.count_nonzero(v) == 1],
                                   dtype=int).reshape(-1, 3)
    second_metric = second @ second.T
    candidates = []
    for a in rows[0]:
        for b in rows[1]:
            if abs(a @ second_metric @ b - metric[0, 1]) > allowance[0, 1]:
                continue
            cross = np.cross(a, b)
            for c in rows[2]:
                if abs(int(cross @ c)) != 1:
                    continue
                if (abs(a @ second_metric @ c - metric[0, 2]) <= allowance[0, 2]
                        and abs(b @ second_metric @ c - metric[1, 2]) <= allowance[1, 2]):
                    candidates.append(np.array([a, b, c]))
    # Identity first avoids arbitrary symmetry operations on identical cells.
    candidates.sort(key=lambda matrix: np.sum((matrix - np.eye(3)) ** 2))
    return candidates


def _prepare(structure):
    reduced = reduce_cell(structure, method='minkowski').lattice_vectors
    basis = np.rint(reduced @ np.linalg.inv(structure.lattice_vectors)).astype(int)
    # In a full-periodic Minkowski basis the closest image of a wrapped vector
    # is among these neighbors (the same construction as ASE general_find_mic).
    neighbors = np.array([(0, 0, 0)] + [v for v in product((-1, 0, 1), repeat=3) if any(v)])
    species = np.asarray(structure.atomic_species)
    metric = reduced @ reduced.T
    orthogonal = np.array_equal(metric, np.diag(np.diag(metric)))
    return dict(structure=structure, reduced=reduced, basis=basis,
                inverse_basis=np.rint(np.linalg.inv(basis)).astype(int),
                inverse_reduced=np.linalg.inv(reduced), images=neighbors @ reduced,
                orthogonal_diagonal=np.diag(metric) if orthogonal else None,
                positions=structure.cart_coords,
                species={symbol: np.flatnonzero(species == symbol) for symbol in sorted(set(species))})


def _minimum_image(displacements, prepared):
    if 'periodic' in prepared and not prepared['periodic'].any():
        return displacements.copy()
    vectors = displacements.reshape(-1, 3)
    result = np.empty_like(vectors)
    reduced = prepared['reduced']
    diagonal = prepared['orthogonal_diagonal']
    if diagonal is not None:
        return (vectors - np.rint((vectors @ reduced.T) / diagonal) @ reduced).reshape(displacements.shape)
    # Bound the temporary neighbor array independently of the number of sites.
    for start in range(0, len(vectors), 4096):
        chunk = vectors[start:start + 4096]
        fractions = np.floor(chunk @ prepared['inverse_reduced'])
        if 'periodic' in prepared:
            fractions[:, ~prepared['periodic']] = 0
        wrapped = chunk - fractions @ reduced
        candidates = wrapped[:, None, :] + prepared['images'][None, :, :]
        squared = np.einsum('ijk,ijk->ij', candidates, candidates)
        result[start:start + len(chunk)] = candidates[np.arange(len(chunk)), squared.argmin(axis=1)]
    return result.reshape(displacements.shape)


def _assignment(prepared, second_positions, groups, translation, tolerance):
    first = prepared['structure']
    if first.num_atoms >= 32 and 'periodic' in prepared and prepared['periodic'].sum() == 2:
        # A site without any admissible partner rules out this translation.
        # Probe across all colors before allocating the dense assignment costs.
        for left, right in groups:
            probes = left[::max(1, len(left) // 3)][:3]
            delta = _minimum_image(second_positions[right][None, :, :] + translation
                                   - prepared['positions'][probes][:, None, :], prepared)
            if np.any(np.min(np.einsum('ijk,ijk->ij', delta, delta), axis=1) > tolerance ** 2):
                return None
    mapping = np.empty(first.num_atoms, dtype=int)
    residuals = np.empty((first.num_atoms, 3))
    for left, right in groups:
        deltas = _minimum_image(
            second_positions[right][None, :, :] + translation
            - prepared['positions'][left][:, None, :], prepared,
        )
        squared = np.einsum('ijk,ijk->ij', deltas, deltas)
        # Constrain before assignment: minimum total distance alone can select
        # an out-of-tolerance edge even when an admissible bijection exists.
        costs = np.where(squared <= tolerance ** 2, squared, np.inf)
        try:
            rows, columns = linear_sum_assignment(costs)
        except ValueError:
            return None
        mapping[left[rows]] = right[columns]
        residuals[left[rows]] = deltas[rows, columns]
    return mapping, residuals


def match_structures(
    first: Structure, second: Structure, lattice_tolerance: float = 1e-5,
    site_tolerance: float = 1e-3, *, periodic='xyz', preserve_orientation=True,
    first_roles=None, second_roles=None, _common_cell_trial_limit=256,
) -> dict:
    """Match periodic crystals of equal reduced composition without strain or scaling.

    Inputs are core ``Structure`` objects. ``lattice_tolerance`` is the maximum
    relative row-vector discrepancy of ``P @ second.lattice_vectors @ rotation``
    from ``first.lattice_vectors``; ``site_tolerance`` bounds each periodic site
    displacement in angstroms. Only proper rigid Cartesian rotations are allowed.

    Explicit ``periodic`` selects lattice rows (xyz, xy, xz, yz, x, y, z, none).
    Only selected rows wrap and replicate; open vacuum lengths are ignored while
    Cartesian atomic thickness/cross-section is retained. ``preserve_orientation``
    defaults true and prevents reversal of the 2D normal, signed toward the original
    open lattice row. Paired ``first_roles``/``second_roles`` refine element labels
    with one string per original site (e.g. substrate/film), without modifying inputs.
    Partial-cell integer transforms constrain periodic rows only. Finite clusters
    still require full-rank coordinate containers. Low-dimensional search is bounded
    to 256 frames, 256 common expansion pairs, factor 8 and 4096 comparison sites;
    exhausted searches return inconclusive, not a definitive inequivalence proof.

    A successful plain-list ``mapping`` maps first index i to second index j.
    With row Cartesian coordinates, ``second.cart_coords[mapping] @ rotation +
    translation`` reconstructs first positions modulo the first lattice. The
    integer unimodular ``lattice_transform`` P acts on lattice rows only.
    ``rms_displacement`` is the RMS of those exact minimum-image displacements.
    Unmatched results contain None for mapping, RMS and all transforms.

    Both bases are Minkowski reduced without rotating positions. Integer maps
    between reduced bases are searched only in [-2, 2] per coefficient; a returned
    P in the original bases can have larger entries. Translation trials align one
    site of the rarest species, then perform up to three assignment/mean-residual
    refinements. This is a bounded search, not exhaustive equivalence detection,
    particularly near tolerance boundaries. If direct matching fails, primitive
    periods propose a common cell; ORIGINAL inputs are expanded and checked by
    the same bijective kernel. Such successes set comparison_basis='common_supercell'
    and include common_cell expansion/source/image metadata. mapping, RMS and
    lattice_transform then refer to those expanded cells, not original atom indices.
    Discovery/resource failures are marked status='inconclusive'. A bounded
    enclosing-ball refinement can recover matches missed by the mean translation.
    No subset or anonymous-species matching is performed. Inputs are never modified.
    """
    _validate_tolerances(lattice_tolerance, site_tolerance)
    first, second = _validated(first), _validated(second)
    from canvas.geometry.geometry.lowdim_structure_matching import periodic_mask, colored_structure, match_lowdim
    mask = periodic_mask(periodic)
    if not isinstance(preserve_orientation, (bool, np.bool_)):
        raise ValueError('preserve_orientation must be boolean.')
    if (first_roles is None) != (second_roles is None):
        raise ValueError('Provide roles for both structures.')
    first = colored_structure(first, first_roles)
    second = colored_structure(second, second_roles)
    if not mask.all():
        return match_lowdim(first, second, lattice_tolerance, site_tolerance, mask, preserve_orientation,
                            _common_cell_trial_limit)
    counts = [Counter(structure.atomic_species) for structure in (first, second)]
    # Compare reduced formulas, independent of the number of repeated cells.
    reduced = []
    for values in counts:
        divisor = reduce(gcd, values.values())
        reduced.append({name: count // divisor for name, count in values.items()})
    if reduced[0] != reduced[1]:
        return _unmatched()
    from canvas.geometry.geometry.periodic_structure_matching import (
        PeriodicMatchUnavailable, primitive_candidate, common_supercells,
    )
    try:
        unresolved = None
        if counts[0] == counts[1]:
            try:
                direct = _match_prepared(_prepare(first), _prepare(second), lattice_tolerance, site_tolerance)
                if direct['matched']:
                    return direct
            except PeriodicMatchUnavailable as error:
                unresolved = str(error)
        left, left_period = primitive_candidate(first, lattice_tolerance, site_tolerance)
        right, right_period = primitive_candidate(second, lattice_tolerance, site_tolerance)
        if Counter(left.atomic_species) != Counter(right.atomic_species):
            raise PeriodicMatchUnavailable('Compatible primitive periods could not be resolved within the site tolerance.')
        for candidate in _iter_matches(_prepare(left), _prepare(right), lattice_tolerance, site_tolerance):
            try:
                expanded_left, expanded_right, common = common_supercells(
                    first, second, left_period, right_period, candidate['lattice_transform'])
                verified = _match_prepared(
                    _prepare(expanded_left), _prepare(expanded_right), lattice_tolerance, site_tolerance,
                )
                if verified['matched']:
                    return dict(verified, comparison_basis='common_supercell', common_cell=common)
            except PeriodicMatchUnavailable as error:
                unresolved = str(error)
        if unresolved is not None:
            return dict(_unmatched(), status='inconclusive', reason=unresolved)
        return _unmatched()
    except PeriodicMatchUnavailable as error:
        return dict(_unmatched(), status='inconclusive', reason=str(error))


def _validate_tolerances(lattice_tolerance, site_tolerance):
    for name, value in [('lattice_tolerance', lattice_tolerance), ('site_tolerance', site_tolerance)]:
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
                or not np.isfinite(value) or value <= 0):
            raise ValueError(f'{name} must be a finite positive number.')


def _unmatched():
    return dict(matched=False, mapping=None, rms_displacement=None,
                lattice_transform=None, rotation=None, translation=None)


def _max_displacement_center(residuals, tolerance):
    """Seek a center within unit distance of every scaled fixed-image residual.

    The enclosing-ball dual gives a lower bound on the squared radius. Each
    iteration shifts weight toward the farthest point with an exact line search.
    A returned center is only a proposal for a fresh periodic assignment.
    """
    points = residuals / tolerance
    center = points[0].copy()
    lower = 0.0
    for _ in range(128):
        offsets = points - center
        distances = np.einsum('ij,ij->i', offsets, offsets)
        farthest = int(np.argmax(distances))
        upper = distances[farthest]
        if upper <= 1.0:
            return center * tolerance, False
        if lower > 1.0 + 1e-12:
            return None, False
        gap = upper - lower
        if gap <= 1e-14:
            break
        step = gap / (2 * upper)
        center += step * offsets[farthest]
        lower += step * (gap - step * upper)
    return None, True


def _match_prepared(left, right, lattice_tolerance, site_tolerance):
    return next(_iter_matches(left, right, lattice_tolerance, site_tolerance), _unmatched())


def _iter_matches(left, right, lattice_tolerance, site_tolerance):
    from canvas.geometry.geometry.periodic_structure_matching import PeriodicMatchUnavailable, require_assignment_budget

    require_assignment_budget(len(indices) for indices in left['species'].values())
    first, second = left['structure'], right['structure']
    first_reduced, second_reduced = left['reduced'], right['reduced']
    groups = [(indices, right['species'][symbol]) for symbol, indices in left['species'].items()]
    anchor_left, anchor_right = min(groups, key=lambda group: len(group[0]))
    unresolved = False
    for candidate in _basis_candidates(first_reduced, second_reduced, lattice_tolerance, left.get('periodic')):
        source = candidate @ second_reduced
        u, _, vt = np.linalg.svd(source.T @ first_reduced)
        rotation = u @ vt
        if np.linalg.det(rotation) < 0:
            continue
        if 'periodic' in left and left['periodic'].sum() == 2 and left['preserve_orientation']:
            axis = int(np.flatnonzero(~left['periodic'])[0])
            if np.dot(second.lattice_vectors[axis] @ rotation, first.lattice_vectors[axis]) <= 0:
                continue
        transform = left['inverse_basis'] @ candidate @ right['basis']
        mismatch = transform @ second.lattice_vectors @ rotation - first.lattice_vectors
        if np.any(np.linalg.norm(mismatch, axis=1)
                  > lattice_tolerance * np.linalg.norm(first.lattice_vectors, axis=1)):
            continue
        positions = right['positions'] @ rotation
        for anchor in anchor_right:
            translation = left['positions'][anchor_left[0]] - positions[anchor]
            fallback = None
            fallback_translation = translation.copy()
            for _ in range(3):
                assigned = _assignment(left, positions, groups, translation, 2 * site_tolerance)
                if assigned is None:
                    break
                if fallback is None:
                    fallback = assigned[1]
                correction = assigned[1].mean(axis=0)
                translation -= correction
                if np.linalg.norm(correction) < 1e-12:
                    break
            if assigned is not None:
                assigned = _assignment(left, positions, groups, translation, site_tolerance)
            if assigned is None and fallback is not None:
                center, exhausted = _max_displacement_center(fallback, site_tolerance)
                unresolved |= exhausted
                if center is not None:
                    translation = fallback_translation - center
                    assigned = _assignment(left, positions, groups, translation, site_tolerance)
            if assigned is not None:
                mapping, residuals = assigned
                yield dict(matched=True, mapping=mapping.tolist(),
                           rms_displacement=float(np.sqrt(np.mean(np.sum(residuals ** 2, axis=1)))),
                           lattice_transform=transform.tolist(), rotation=rotation.tolist(),
                           translation=translation.tolist())
                # The common-cell construction depends on the basis map only.
                break
    if unresolved:
        raise PeriodicMatchUnavailable('Maximum-displacement translation refinement did not converge.')


def deduplicate_structures(structures, lattice_tolerance=1e-5, site_tolerance=1e-3) -> dict:
    """Group equal-composition structures against the first matching representative.

    Return source-index ``unique_indices`` and aligned ``groups``, both in input
    order. Geometry alone within each exact composition/count bucket decides
    matches with the bounded direct-cell search and the same tolerances; periodic
    common-cell fallback is not used by this deduplication operation.
    A group's members each match its representative; tolerance-based matching
    need not be transitive. Inputs are validated and copied before comparisons.
    Unresolved comparisons raise PeriodicMatchUnavailable. Lattice
    reductions and reference geometry are prepared lazily and cached only during
    this call. Indexed metadata does not participate in equivalence.
    """
    _validate_tolerances(lattice_tolerance, site_tolerance)
    validated = [_validated(structure) for structure in structures]
    prepared, buckets, unique, groups = {}, {}, [], []

    def geometry(index):
        if index not in prepared:
            prepared[index] = _prepare(validated[index])
        return prepared[index]

    for index, structure in enumerate(validated):
        signature = tuple(sorted(Counter(structure.atomic_species).items()))
        representatives = buckets.setdefault(signature, [])
        for group_index in representatives:
            if _match_prepared(geometry(unique[group_index]), geometry(index),
                               lattice_tolerance, site_tolerance)['matched']:
                groups[group_index].append(index)
                break
        else:
            representatives.append(len(unique))
            unique.append(index)
            groups.append([index])
    return dict(unique_indices=unique, groups=groups)


class StructureMatcher:
    """Lazy operation-registry bridge for the pure matching function."""

    @staticmethod
    def match_structures(first, second, lattice_tolerance=1e-5, site_tolerance=1e-3, **options):
        return match_structures(first, second, lattice_tolerance, site_tolerance, **options)
