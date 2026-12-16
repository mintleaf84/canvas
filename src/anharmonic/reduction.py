"""Select independent Cartesian IFC3 derivatives and recover force responses."""

from collections import defaultdict

import numpy as np

from canvas.phonon.displacement_symmetry import (
    _check_force_covariance,
    _supercell_maps,
    _supports_symmetry,
    symmetry_operations,
)


def _operations(primitive, supercell, homes, tolerance):
    """List the full supercell action for each displaced home atom."""
    ops = symmetry_operations(primitive, tolerance)
    for permutation, matrix, _, maps in _supercell_maps(
        supercell, homes, tolerance, ops
    ):
        for j, target in enumerate(permutation):
            yield j, int(target), maps[j], matrix


def _axis_orbits(operations, tasks, homes):
    """Use direct permutations when each axis maps to another signed axis."""
    remaining = set(tasks)
    groups = {}
    for task in tasks:
        if task not in remaining:
            continue
        remaining.remove(task)
        groups[task] = []
        j, k, b, g, diagonal = task
        for target, indices, matrix in operations[j]:
            atom = int(indices[k])
            first, second = np.abs(matrix[[b, g]]).argmax(axis=1)
            sign = matrix[b, first] * matrix[g, second]
            if k == homes[j] and first > second:
                first, second = second, first
            other = (target, atom, int(first), int(second), diagonal)
            if other in remaining:
                remaining.remove(other)
                groups[task].append((other, indices, matrix, sign))
    return groups


def _coefficients(matrix, source, targets):
    """Return the dyadic derivative coefficients, combining on-site xy and yx."""
    _, _, b, g, _ = source
    dyad = np.outer(matrix[b], matrix[g])
    if len(targets) == 6:
        dyad += np.tril(dyad, -1).T
    return np.array([dyad[u, v] for _, _, u, v, _ in targets])


def _independent_rows(blocks):
    """Greedily maximize rank per force evaluation with a conditioning guard."""
    chosen = []
    remaining = list(range(len(blocks)))
    rank = 0
    rows = np.empty((0, len(blocks)))
    while rank < len(blocks):
        best = None
        for index in remaining:
            trial = np.vstack((rows, blocks[index]))
            singular = np.linalg.svd(trial, compute_uv=False)
            size = np.count_nonzero(singular > 1e-9)
            if size <= rank:
                continue
            condition = singular[0] / singular[size - 1]
            # On-site diagonal stencils cost two calls instead of four.
            cost = 1 if len(blocks) == 6 and index in (0, 3, 5) else 2
            score = ((size - rank) / cost, -condition)
            if best is None or score > best[0]:
                best = (score, index, trial, size)
        if best is None:
            return None
        _, index, rows, rank = best
        chosen.append(index)
        remaining.remove(index)
    if np.linalg.cond(rows) > 10:
        return None
    return chosen


def _rotated_orbits(operations, tasks):
    """Recover mixed derivatives from independent, symmetry-related dyads.

    For an on-site pair the displaced indices are symmetric (six unknowns).
    An intersite pair has nine unknowns per force component. Reconstruction
    uses all stabilizer images of each chosen finite-difference response.
    """
    pairs = defaultdict(list)
    for task in tasks:
        pairs[task[:2]].append(task)
    remaining = set(pairs)
    groups = {}
    for pair, sources in pairs.items():
        if pair not in remaining:
            continue
        j, k = pair
        images = defaultdict(list)
        for target, indices, matrix in operations[j]:
            key = (target, int(indices[k]))
            if key in remaining:
                images[key].append((indices, matrix))
        stabilizer = images[pair]
        blocks = [
            np.array([_coefficients(m, source, sources) for _, m in stabilizer])
            for source in sources
        ]
        chosen = _independent_rows(blocks) if stabilizer else None
        if chosen is None:
            remaining.remove(pair)
            groups.update(dict.fromkeys(sources, ()))
            continue
        seeds = [sources[i] for i in chosen]
        for source in seeds:
            groups[source] = []
        for key in [pair, *(k for k in images if k != pair)]:
            actions = images[key]
            targets = pairs[key]
            # Each target must be independently reconstructible. Partial
            # groups from imperfect symmetry can lack some stabilizer images.
            rows = [
                (source, indices, matrix)
                for source in seeds
                for indices, matrix in actions
            ]
            design = np.array([_coefficients(m, s, targets) for s, _, m in rows])
            if len(rows) < len(targets) or np.linalg.cond(design) > 10:
                # The pair remains in the work list unless it is the seed.
                if key == pair:
                    groups.update(dict.fromkeys(sources, ()))
                    remaining.remove(pair)
                    break
                continue
            inverse = np.linalg.pinv(design, rcond=1e-10)
            for col, (source, indices, matrix) in enumerate(rows):
                for row, target in enumerate(targets):
                    weight = inverse[row, col]
                    if abs(weight) > 1e-14:
                        groups[source].append((target, indices, matrix, weight))
            remaining.remove(key)
    return groups


def _group_stencils(engine, tasks):
    """Return representatives and linear maps to the requested force blocks."""
    engine.ifc3_probes = 0
    params = getattr(engine, "params", {})
    check = params.get("symmetry_check", False)
    if not params.get("displacement_symmetry", True) or not _supports_symmetry(
        engine.potential, check
    ):
        return dict.fromkeys(tasks, ())
    operations = defaultdict(list)
    tolerance = min(params["symmetry_prec"], 1e-8)
    general = False
    for j, target, indices, matrix in _operations(
        engine.primitive, engine.supercell, engine.ref_sc_indices, tolerance
    ):
        operations[j].append((target, indices, matrix))
        general |= matrix.dtype.kind != "i"
    if check:
        actions = ((idx, m.T) for ops in operations.values() for _, idx, m in ops)
        passed, engine.ifc3_probes = _check_force_covariance(
            engine.supercell, engine.potential, actions, engine.h
        )
        if not passed:
            return dict.fromkeys(tasks, ())
    if general:
        return _rotated_orbits(operations, tasks)
    return _axis_orbits(operations, tasks, engine.ref_sc_indices)
