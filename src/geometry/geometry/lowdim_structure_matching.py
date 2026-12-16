"""Finite and partial-periodic rigid matching with explicit vacuum and side semantics.

Artificial open rows only complete a nonsingular coordinate basis. Distances wrap
periodic rows exclusively. Expanded cells replicate those rows exclusively.
"""
from collections import Counter
from itertools import product
from math import gcd
import numpy as np

from canvas.geometry.structures.model import Structure
from canvas.geometry.geometry.periodic_structure_matching import (
    PeriodicMatchUnavailable, MAX_COMMON_ATOMS, _expand_original,
)


def periodic_mask(periodic):
    """Validate lattice-axis periodicity without inferring it from cell lengths."""
    if isinstance(periodic, str):
        if periodic not in ('xyz', 'xy', 'xz', 'yz', 'x', 'y', 'z', 'none'):
            raise ValueError('periodic must be xyz, xy, xz, yz, x, y, z or none.')
        return np.array([axis in periodic for axis in 'xyz'], dtype=bool)
    values = np.asarray(periodic)
    if values.shape != (3,) or not np.all(np.isin(values, [False, True])):
        raise ValueError('periodic must contain three boolean flags.')
    return values.astype(bool)


def colored_structure(structure, roles):
    """Copy role labels into disjoint chemical colors while retaining site order."""
    if roles is None:
        return structure
    if len(roles) != structure.num_atoms or any(not isinstance(role, str) for role in roles):
        raise ValueError('Roles must contain one string per site.')
    result = Structure(structure.lattice_vectors,
                       [f'{len(s)}:{s}{role}' for s, role in zip(structure.atomic_species, roles)],
                       structure.cart_coords, coords_are_cartesian=True)
    return result


def _unit(vector):
    """Normalize a direction, rejecting unresolved Cartesian frames."""
    length = np.linalg.norm(vector)
    if not np.isfinite(length) or length < 1e-12:
        raise PeriodicMatchUnavailable('A low-dimensional Cartesian frame is unresolved.')
    return vector / length


def _orthogonal(axis):
    """Choose a deterministic transverse direction independent of vacuum rows."""
    seed = np.eye(3)[np.argmin(np.abs(axis))]
    return _unit(seed - np.dot(seed, axis) * axis)


def _frame(direction, transverse=None):
    """Create a proper orthonormal Cartesian frame from one or two directions."""
    axis = _unit(direction)
    side = _orthogonal(axis) if transverse is None else _unit(transverse - np.dot(transverse, axis) * axis)
    return np.array([axis, side, np.cross(axis, side)])


def _frames(first, second, mask):
    """Yield compatible open frames, bounded to 256 site-derived proposals."""
    axes = np.flatnonzero(mask)
    opened = np.flatnonzero(~mask)
    if len(axes) == 2:
        def normal(model):
            n = _unit(np.cross(*model.lattice_vectors[axes]))
            return n if np.dot(n, model.lattice_vectors[opened[0]]) > 0 else -n
        yield np.array([normal(first)]), np.array([normal(second)])
        return
    labels = np.array(first.atomic_species)
    species = min(Counter(labels), key=lambda name: (np.count_nonzero(labels == name), name))
    anchor = int(np.flatnonzero(labels == species)[0])
    p = first.cart_coords - first.cart_coords[anchor]
    if len(axes) == 1:
        axis = _unit(first.lattice_vectors[axes[0]])
        residual = p - (p @ axis)[:, None] * axis
        partner = int(np.argmax(np.linalg.norm(residual, axis=1)))
        noncollinear = np.linalg.norm(residual[partner]) > 1e-12
        frame = _frame(axis, residual[partner] if noncollinear else None)
        count = 0
        for j, name in enumerate(second.atomic_species):
            if name != species:
                continue
            targets = [i for i, s in enumerate(second.atomic_species) if s == labels[partner]]
            for k in targets if noncollinear else [j]:
                transverse = second.cart_coords[k] - second.cart_coords[j] if noncollinear else None
                try:
                    other = _frame(second.lattice_vectors[axes[0]], transverse)
                except PeriodicMatchUnavailable:
                    continue
                count += 1
                if count > 256:
                    raise PeriodicMatchUnavailable('Transverse-frame search exceeds 256 proposals.')
                yield frame[1:], other[1:]
        return
    # Finite clusters use atom-derived proper frames. Collinear and single-site
    # inputs require fewer anchors. Every proposal still undergoes full assignment.
    partner = int(np.argmax(np.linalg.norm(p, axis=1)))
    if np.linalg.norm(p[partner]) < 1e-12:
        yield np.eye(3), np.eye(3)
        return
    axis = _unit(p[partner])
    residual = p - (p @ axis)[:, None] * axis
    third = int(np.argmax(np.linalg.norm(residual, axis=1)))
    noncollinear = np.linalg.norm(residual[third]) > 1e-12
    frame = _frame(axis, residual[third] if noncollinear else None)
    count = 0
    for j, name in enumerate(second.atomic_species):
        if name != species:
            continue
        for k, name2 in enumerate(second.atomic_species):
            if name2 != labels[partner] or k == j:
                continue
            targets = [i for i, s in enumerate(second.atomic_species) if s == labels[third]]
            for m in targets if noncollinear else [j]:
                try:
                    other = _frame(second.cart_coords[k] - second.cart_coords[j],
                                   second.cart_coords[m] - second.cart_coords[j] if noncollinear else None)
                except PeriodicMatchUnavailable:
                    continue
                count += 1
                if count > 256:
                    raise PeriodicMatchUnavailable('Finite-cluster frame search exceeds 256 proposals.')
                yield frame, other


def _complete(model, mask, open_frame, padding):
    """Replace vacuum rows, retaining Cartesian geometry up to a known origin shift."""
    cell = model.lattice_vectors.copy()
    cell[~mask] = open_frame * padding
    offset = (padding / 2 - model.cart_coords.mean(axis=0) @ open_frame.T) @ open_frame
    result = Structure(cell, model.atomic_species, model.cart_coords + offset, coords_are_cartesian=True)
    return result, offset


def _reduce_partial_basis(lattice, mask):
    """Gauss-reduce the periodic lattice rows without visiting any sites."""
    cell = lattice.copy()
    basis = np.eye(3, dtype=int)
    axes = np.flatnonzero(mask)
    if len(axes) == 2:
        i, j = axes
        for _ in range(128):
            if np.dot(cell[i], cell[i]) > np.dot(cell[j], cell[j]):
                cell[[i, j]] = cell[[j, i]]
                basis[[i, j]] = basis[[j, i]]
            coefficient = int(np.rint(np.dot(cell[i], cell[j]) / np.dot(cell[i], cell[i])))
            if coefficient == 0:
                break
            cell[j] -= coefficient * cell[i]
            basis[j] -= coefficient * basis[i]
            if np.max(np.abs(basis)) > 1_000_000:
                raise PeriodicMatchUnavailable('Periodic reduction exceeds its integer coefficient bound.')
        else:
            raise PeriodicMatchUnavailable('Periodic reduction did not converge.')
    return cell, basis


def prepare_partial(structure, mask, preserve_orientation):
    """Reduce periodic rows only and construct the corresponding MIC stencil."""
    cell, basis = _reduce_partial_basis(structure.lattice_vectors, mask)
    labels = np.array(structure.atomic_species)
    shifts = np.array(list(product(*[(-1, 0, 1) if flag else (0,) for flag in mask])))
    return dict(structure=structure, reduced=cell, basis=basis,
                inverse_basis=np.rint(np.linalg.inv(basis)).astype(int),
                inverse_reduced=np.linalg.inv(cell), images=shifts @ cell,
                orthogonal_diagonal=None, positions=structure.cart_coords,
                species={name: np.flatnonzero(labels == name) for name in sorted(set(labels))},
                periodic=mask, preserve_orientation=preserve_orientation)


def _expansions(multiplier, mask):
    """Enumerate bounded row-Hermite supercells in the periodic subspace only."""
    axes = np.flatnonzero(mask)
    if len(axes) == 1:
        matrix = np.eye(3, dtype=int)
        matrix[axes[0], axes[0]] = multiplier
        yield matrix
    elif len(axes) == 2:
        i, j = axes
        for a in range(1, multiplier + 1):
            if multiplier % a:
                continue
            for b in range(a):
                matrix = np.eye(3, dtype=int)
                matrix[i, i] = a
                matrix[j, i] = b
                matrix[j, j] = multiplier // a
                yield matrix


def _height_extrema(model, normal):
    """Return extrema per site color along the protected slab normal."""
    coordinates = model.cart_coords
    heights = (coordinates - coordinates[0]) @ normal
    extrema = {}
    for name, height in zip(model.atomic_species, heights):
        lo, hi = extrema.get(name, (height, height))
        extrema[name] = min(lo, height), max(hi, height)
    return extrema, np.max(np.abs(coordinates))


def match_lowdim(first, second, lattice_tolerance, site_tolerance, mask, preserve_orientation,
                 common_cell_trial_limit=256):
    """Compare low-dimensional geometry, including bounded periodic common cells."""
    from canvas.geometry.geometry.structure_matching import _basis_candidates, _match_prepared, _unmatched
    if first.num_atoms > MAX_COMMON_ATOMS or second.num_atoms > MAX_COMMON_ATOMS:
        return dict(_unmatched(), status='inconclusive', reason='Comparison exceeds 4096 sites.')
    na, nb = first.num_atoms, second.num_atoms
    counts = [Counter(s.atomic_species) for s in (first, second)]
    if any(count * nb != counts[1].get(name, 0) * na for name, count in counts[0].items()):
        return _unmatched()
    if not mask.any() and na != nb:
        return _unmatched()
    padding = 16 * max(1., np.max(np.ptp(first.cart_coords, axis=0)),
                       np.max(np.ptp(second.cart_coords, axis=0))) + 8 * site_tolerance
    unresolved = None
    trials = 0
    completed = []
    try:
        for fa, fb in _frames(first, second, mask):
            if preserve_orientation and mask.sum() == 2:
                # In-plane replication preserves these extrema. Every color
                # must admit the same normal translation within the site tolerance.
                left, scale_a = _height_extrema(first, fa[0])
                right, scale_b = _height_extrema(second, fb[0])
                shifts = [x - y for name in left for x, y in zip(left[name], right[name])]
                margin = 64 * np.finfo(float).eps * max(padding, scale_a, scale_b)
                if max(shifts) - min(shifts) > 2 * site_tolerance + margin:
                    return _unmatched()
            a, offset_a = _complete(first, mask, fa, padding)
            b, offset_b = _complete(second, mask, fb, padding)
            completed.append((a, b, offset_a, offset_b))
            if na == nb:
                try:
                    result = _match_prepared(prepare_partial(a, mask, preserve_orientation),
                                             prepare_partial(b, mask, preserve_orientation),
                                             lattice_tolerance, site_tolerance)
                    if result['matched']:
                        result['translation'] = (offset_b @ result['rotation'] + result['translation'] - offset_a).tolist()
                        return result
                except PeriodicMatchUnavailable as error:
                    unresolved = str(error)
        for a, b, offset_a, offset_b in completed:
            if not mask.any():
                continue
            for factor in range(1, 9):
                ma, mb = nb // gcd(na, nb) * factor, na // gcd(na, nb) * factor
                if max(ma * na, mb * nb) > MAX_COMMON_ATOMS:
                    unresolved = 'Periodic common-cell search reached the site limit.'
                    break
                for ea, eb in product(_expansions(ma, mask), _expansions(mb, mask)):
                    if ma == mb == 1:
                        continue
                    trials += 1
                    if trials > common_cell_trial_limit:
                        raise PeriodicMatchUnavailable(
                            f'Common-cell search exceeds {common_cell_trial_limit} expansion pairs.'
                        )
                    if common_cell_trial_limit < 256:
                        # The full matcher needs a compatible lattice basis before site assignment.
                        # Test that necessary condition before allocating the expanded structures.
                        left, _ = _reduce_partial_basis(ea @ a.lattice_vectors, mask)
                        right, _ = _reduce_partial_basis(eb @ b.lattice_vectors, mask)
                        if not _basis_candidates(left, right, lattice_tolerance, mask):
                            continue
                    x, sa, ia = _expand_original(a, ea)
                    y, sb, ib = _expand_original(b, eb)
                    try:
                        result = _match_prepared(prepare_partial(x, mask, preserve_orientation),
                                                 prepare_partial(y, mask, preserve_orientation),
                                                 lattice_tolerance, site_tolerance)
                    except PeriodicMatchUnavailable as error:
                        unresolved = str(error)
                        continue
                    if result['matched']:
                        result['translation'] = (offset_b @ result['rotation'] + result['translation'] - offset_a).tolist()
                        return dict(result, comparison_basis='common_supercell', common_cell=dict(
                            num_atoms=x.num_atoms, first_expansion=ea.tolist(), second_expansion=eb.tolist(),
                            first_source_indices=sa, second_source_indices=sb, first_images=ia, second_images=ib))
    except PeriodicMatchUnavailable as error:
        unresolved = str(error)
    if unresolved:
        return dict(_unmatched(), status='inconclusive', reason=unresolved)
    return _unmatched()
