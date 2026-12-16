"""Wulff polyhedra from symmetry-related reciprocal plane normals."""

from itertools import product
from math import gcd

import numpy as np
from scipy.spatial import ConvexHull, HalfspaceIntersection
import spglib


def families(host, limit):
    """Enumerate primitive reciprocal indices modulo bulk point symmetry."""
    cell = (host.lattice, host.frac_coords, host.atomic_numbers)
    rotations = spglib.get_symmetry(cell)["rotations"]
    pending = {h for h in product(range(-limit, limit + 1), repeat=3) if gcd(*h) == 1}
    while pending:
        h = max(pending)
        orbit = {tuple(map(int, r.T @ h)) for r in rotations}
        pending -= orbit
        yield h, sorted(orbit)


def morphology(lattice, rows):
    """Intersect n.x <= gamma and assign polygon areas to input families."""
    normals = []
    offsets = []
    labels = []
    for i, row in enumerate(rows):
        gamma = row["gamma_j_m2"]
        if not gamma > 0:
            raise ValueError("Wulff construction requires positive face energies")
        for h in row["orbit"]:
            n = np.linalg.solve(lattice, h)
            normals.append(n / np.linalg.norm(n))
            offsets.append(gamma)
            labels.append(i)
    normals = np.array(normals)
    halfspaces = np.column_stack([normals, -np.array(offsets)])
    vertices = HalfspaceIntersection(halfspaces, np.zeros(3)).intersections
    hull = ConvexHull(vertices)
    faces = []
    fractions = np.zeros(len(rows))
    for i, n in enumerate(normals):
        ids = np.flatnonzero(abs(vertices @ n - offsets[i]) < 1e-8 * max(offsets))
        if len(ids) < 3:
            continue
        u = np.cross(n, np.eye(3)[np.argmin(abs(n))])
        u /= np.linalg.norm(u)
        polygon = ConvexHull(vertices[ids] @ np.array([u, np.cross(n, u)]).T)
        fraction = polygon.volume / hull.area
        fractions[labels[i]] += fraction
        faces.append(dict(family=labels[i], indices=ids[polygon.vertices].tolist()))
    if not np.isclose(fractions.sum(), 1, atol=1e-7, rtol=0):
        raise ValueError("Unresolved facets. Check energy scale and plane normals")
    for row, fraction in zip(rows, fractions):
        row["area_fraction"] = float(fraction)
    return dict(vertices=(vertices / hull.volume ** (1 / 3)).tolist(), faces=faces)
