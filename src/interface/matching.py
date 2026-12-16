"""Smallest-area commensurate search at a prescribed in-plane rotation."""

from itertools import product

import numpy as np


def rotation(degrees):
    """Counterclockwise active rotation of Cartesian row vectors."""
    angle = np.deg2rad(degrees)
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, s], [-s, c]])


def reduce_rows(matrix, lattice):
    """Gauss-reduce a positive planar integer basis by unimodular operations."""
    u, v = matrix.copy()
    while True:
        x, y = np.array([u, v]) @ lattice
        if y @ y < x @ x - 1e-12:
            u, v = v, -u
        elif abs(x @ y) <= 0.5 * (x @ x) + 1e-12:
            return np.array([u, v])
        else:
            v -= int(np.rint(x @ y / (x @ x))) * u


def integer_rows(vector, top, inverse, tolerance):
    """Bound possible integer rows using the minimum singular value of F."""
    # If u F = v, then ||u-v|| <= ||v|| epsilon / (1-epsilon).
    radius = np.linalg.norm(vector) * tolerance / (1 - tolerance) + 1e-9
    center = vector @ inverse
    margins = radius * np.linalg.norm(inverse, axis=0)
    low = np.ceil(center - margins).astype(int)
    high = np.floor(center + margins).astype(int)
    for row in product(*(range(i, j + 1) for i, j in zip(low, high))):
        if np.linalg.norm(row @ top - vector) <= radius:
            yield row


def match_lattices(lower, upper, angle, limit, tolerance):
    """Search row Hermite forms and bounded integer upper correspondences.

    Minimize lower area first, then maximum absolute principal engineering
    strain. Reject a residual rigid rotation to preserve the requested twist.
    """
    top = upper @ rotation(angle)
    if min(np.linalg.det(lower), np.linalg.det(top)) <= 0:
        raise ValueError("Both in-plane lattices must be right-handed")
    inverse = np.linalg.inv(top)
    for area in range(1, limit + 1):
        best = None
        for a in range(1, area + 1):
            if area % a:
                continue
            d = area // a
            for b in range(d):
                m = reduce_rows(np.array([[a, b], [0, d]]), lower)
                common = m @ lower
                choices = [integer_rows(v, top, inverse, tolerance) for v in common]
                for rows in product(*choices):
                    n = np.asarray(rows)
                    if not 1 <= round(np.linalg.det(n)) <= limit:
                        continue
                    f = np.linalg.solve(n @ top, common)
                    if not np.allclose(f, f.T, atol=1e-9, rtol=0):
                        continue
                    strains = np.linalg.eigvalsh(f) - 1
                    error = float(abs(strains).max())
                    if error > tolerance + 1e-10:
                        continue
                    if best is None or error < best[0]:
                        best = (error, m, n, f, strains)
        if best is not None:
            return best[1:]
    raise ValueError(
        "No coherent match found. Check twist_angle, max_area_multiple and max_strain."
    )
