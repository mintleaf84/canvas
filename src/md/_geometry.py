"""Shared geometry for CANVAS MD analyses. Row-wise cell vectors; Cartesian r = fractional @ cell."""
from __future__ import annotations
import itertools
import numpy as np


def validate_trajectory(coords, cells):
    x = np.asarray(coords, dtype=float)
    h = np.asarray(cells, dtype=float)
    if x.ndim != 3 or x.shape[-1] != 3 or not len(x) or not np.all(np.isfinite(x)):
        raise ValueError('coords must be finite (frames, atoms, 3)')
    if h.shape == (3, 3):
        h = np.broadcast_to(h, (len(x), 3, 3))
    if h.shape != (len(x), 3, 3) or not np.all(np.isfinite(h)) or np.any(abs(np.linalg.det(h)) < 1e-12):
        raise ValueError('cells must be nonsingular (frames, 3, 3) or (3, 3)')
    return x, h


def selection(indices, n):
    ids = np.asarray(indices, dtype=int)
    if ids.ndim != 1 or len(ids) < 1 or np.any(ids < 0) or np.any(ids >= n) or len(np.unique(ids)) != len(ids):
        raise ValueError('Expected nonempty unique zero-based atom indices')
    return ids


def min_image(delta, cell, pbc=(True, True, True)):
    """Return exact nearest Cartesian images for arbitrary valid cells."""
    from canvas.core.geometry import minimum_image

    return minimum_image(delta, cell, pbc)


def pair_distances(positions, cell, ids_a, ids_b, pbc=(True, True, True)):
    ia = selection(ids_a, len(positions)); ib = selection(ids_b, len(positions))
    delta = positions[ib][None, :, :] - positions[ia][:, None, :]
    delta = min_image(delta, cell, pbc)
    r = np.linalg.norm(delta, axis=-1)
    r[ia[:, None] == ib[None, :]] = np.inf
    return delta, r


def neighbor_vectors(positions, cell, cutoff, pbc=(True, True, True)):
    """Build undirected neighbor graph, reusing CANVAS PrimitiveNeighborList.

    Removes periodic duplicates and self images. The fallback is exact with the
    same finite candidate neighborhood as min_image; failure must not be hidden.
    """
    if not np.isfinite(cutoff) or cutoff <= 0:
        raise ValueError('cutoff must be positive')
    from canvas.md.neighborlist import PrimitiveNeighborList
    nat = len(positions)
    nl = PrimitiveNeighborList(np.full(nat, float(cutoff) / 2), skin=0., bothways=True)
    nl.build(np.asarray(pbc, dtype=bool), np.asarray(cell, float), np.asarray(positions, float))
    adjacency = [[] for _ in range(nat)]
    counts = np.fromiter(map(len, nl.neighbors), dtype=int, count=nat)
    if not counts.sum():
        return adjacency
    xyz = np.asarray(positions)
    centers = np.repeat(np.arange(nat), counts)
    neighbors = np.concatenate(nl.neighbors)
    vectors = min_image(xyz[neighbors] - xyz[centers], cell, pbc)
    valid = (centers != neighbors) & (np.linalg.norm(vectors, axis=1) < cutoff)
    seen = [set() for _ in range(nat)]
    for i, j, v in zip(centers[valid], neighbors[valid], vectors[valid]):
        if j not in seen[i]:
            adjacency[i].append((int(j), v))
            seen[i].add(j)
    return adjacency
