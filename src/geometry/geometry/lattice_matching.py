"""Bounded NumPy Zur--McGill surface matching in Cartesian three-space.

Algorithm: Zur and McGill, J. Appl. Phys. 55, 378 (1984),
https://doi.org/10.1063/1.333084. HNF enumeration and vector reduction follow
pymatgen.analysis.interfaces.zsl (MIT), with integer reduction operations tracked.
Unlike upstream's strict area cutoff, our maximum area is inclusive on both sides.
Winding is preserved; no Cartesian xy projection or reflection is used.
"""
from __future__ import annotations

import numpy as np

MAX_AREA_MULTIPLE = 128
MAX_HNF_PAIRS = 2_000_000


def _positive_int(value, name, maximum):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or not 0 < value <= maximum:
        raise ValueError(f'{name} must be a positive integer no greater than {maximum}.')
    return int(value)


def _vectors(value):
    v = np.asarray(value, dtype=float)
    if v.shape != (2, 3) or not np.isfinite(v).all():
        raise ValueError('Surface vectors must be a finite (2, 3) array.')
    area = float(np.linalg.norm(np.cross(*v)))
    scale = np.linalg.norm(v[0]) * np.linalg.norm(v[1])
    if not np.isfinite(area) or area <= 1e-10 * max(scale, 1e-10):
        raise ValueError('Surface vectors must be independent and well conditioned.')
    return v, area


def _reduce(vectors, matrix):
    """Gauss reduction with an exact, positive-determinant integer row map."""
    m = matrix.copy()
    v = m @ vectors
    for _ in range(256):
        lengths = np.linalg.norm(v, axis=1)
        tied_obtuse = (abs(lengths[0] - lengths[1]) <= 1e-13 * max(lengths)
                       and np.dot(v[0], v[1]) < -1e-13 * lengths[0] * lengths[1])
        # Equal-length rhombi admit supplementary reduced angles. Choose the
        # acute representative using only the Gram matrix, preserving winding.
        if lengths[0] > lengths[1] * (1 + 1e-13) or tied_obtuse:
            m = np.array([m[1], -m[0]])
            v = m @ vectors
        multiple = int(np.rint(np.dot(v[0], v[1]) / np.dot(v[0], v[0])))
        if multiple == 0:
            # At a half-cell tie choose the acute representative without a reflection.
            ratio = np.dot(v[0], v[1]) / np.dot(v[0], v[0])
            if abs(ratio + .5) < 1e-12:
                m[1] += m[0]
                v = m @ vectors
            return v, m
        if abs(multiple) > 1_000_000:
            raise ValueError('Surface reduction exceeds the integer coefficient cap.')
        m[1] -= multiple * m[0]
        if np.max(np.abs(m)) > 1_000_000:
            raise ValueError('Surface reduction exceeds the integer coefficient cap.')
        v = m @ vectors
    raise ValueError('Surface reduction did not converge within 256 steps.')


def _hnf(n):
    return [np.array([[i, j], [0, n // i]], dtype=np.int64)
            for i in range(1, n + 1) if n % i == 0 for j in range(n // i)]


def _angle(v):
    return float(np.arctan2(np.linalg.norm(np.cross(*v)), np.dot(*v)))


def match_surface_lattices(film_vectors, substrate_vectors, max_area=100.0,
                          length_tolerance=0.03, angle_tolerance=0.01,
                          max_matches=20):
    """Return finite HNF/Gauss matches, with integer matrices and real row maps.

    Length mismatch is |substrate_length/film_length - 1| for each vector.
    Angle mismatch is |substrate_angle/film_angle - 1| (the upstream normalized
    angle convention, dimensionless, not degrees). Positive-winding Gauss bases
    can have obtuse angles; equal-length and half-cell ties choose acute angles. The full
    row transform maps film rows onto substrate rows and unit normal onto unit
    normal without normal strain. Search is ordered by determinant product then
    determinants/HNFs. max_matches limits returned records, explicitly reported;
    resource limits reject the request before HNF allocation, never truncate it.
    """
    film, fa = _vectors(film_vectors)
    substrate, sa = _vectors(substrate_vectors)
    max_matches = _positive_int(max_matches, 'max_matches', 1000)
    for name, val, positive in [('max_area', max_area, True),
                                ('length_tolerance', length_tolerance, False),
                                ('angle_tolerance', angle_tolerance, False)]:
        if isinstance(val, (bool, np.bool_)) or not np.isscalar(val) or not np.isfinite(val) or val < 0 or (positive and val == 0):
            raise ValueError(f'{name} must be finite and {"positive" if positive else "nonnegative"}.')
    if length_tolerance >= 1 or angle_tolerance >= 1:
        raise ValueError('Length and angle tolerances must be less than one.')
    ratios = [max_area / fa, max_area / sa]
    if not np.isfinite(ratios).all() or max(ratios) >= MAX_AREA_MULTIPLE + 1:
        raise ValueError(f'Search exceeds {MAX_AREA_MULTIPLE} area multiples per surface.')
    nf, ns = [int(np.floor(x + 1e-10)) for x in ratios]
    counts = lambda n: [sum(n0 // i for i in range(1, n0 + 1) if n0 % i == 0) for n0 in range(1, n + 1)]
    cf, cs = counts(nf), counts(ns)
    pair_count = sum(cf) * sum(cs)
    if pair_count > MAX_HNF_PAIRS:
        raise ValueError(f'Search exceeds {MAX_HNF_PAIRS} HNF pairs; lower max_area.')
    films = {n: [_reduce(film, h) for h in _hnf(n)] for n in range(1, nf + 1)}
    substrates = {n: [_reduce(substrate, h) for h in _hnf(n)] for n in range(1, ns + 1)}
    indices = sorted(((i, j) for i in films for j in substrates), key=lambda ij: (ij[0] * ij[1], *ij))
    matches, checked = [], 0
    for i, j in indices:
        for fv, fm in films[i]:
            for sv, sm in substrates[j]:
                checked += 1
                lengths = np.linalg.norm(sv, axis=1) / np.linalg.norm(fv, axis=1) - 1
                angle = _angle(sv) / _angle(fv) - 1
                if np.max(abs(lengths)) > length_tolerance + 1e-12 or abs(angle) > angle_tolerance + 1e-12:
                    continue
                fn = np.cross(*fv); fn /= np.linalg.norm(fn)
                sn = np.cross(*sv); sn /= np.linalg.norm(sn)
                transform = np.linalg.solve(np.vstack([fv, fn]), np.vstack([sv, sn]))
                matches.append(dict(film_matrix=fm.tolist(), substrate_matrix=sm.tolist(),
                    film_vectors=fv.tolist(), substrate_vectors=sv.tolist(),
                    film_area=float(i * fa), substrate_area=float(j * sa),
                    area=float(j * sa), length_mismatch=lengths.tolist(), angle_mismatch=float(angle),
                    row_transform=transform.tolist()))
                if len(matches) == max_matches:
                    break
            if len(matches) == max_matches:
                break
        if len(matches) == max_matches:
            break
    search = dict(algorithm='Zur-McGill HNF with tracked positive-winding Gauss reduction',
                  max_area=float(max_area), max_area_multiple=MAX_AREA_MULTIPLE,
                  hnf_pair_cap=MAX_HNF_PAIRS, possible_hnf_pairs=pair_count,
                  checked_hnf_pairs=checked, max_matches=max_matches,
                  match_limit_reached=len(matches) == max_matches,
                  exhaustive=checked == pair_count)
    for match in matches:
        match['search'] = search.copy()
    return matches
