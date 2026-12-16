"""Density-normalized free energy grids and connectivity of sampled bins."""

import heapq

import numpy as np
from scipy.special import logsumexp

from canvas.free_energy.engine import _array, _mbar
from canvas.md.collective import displacement


def axes_for(edges, periodic):
    """Return increasing edges with one full period on each torsion axis."""
    axes = [_array(x) for x in (edges if len(periodic) > 1 else [edges])]
    if len(axes) != len(periodic):
        raise ValueError("Supply one edge array per CV.")
    for x, wrapped in zip(axes, periodic):
        if len(x) < 2 or np.any(np.diff(x) <= 0):
            raise ValueError("Bin edges must increase strictly.")
        if wrapped and not np.isclose(x[-1] - x[0], 2 * np.pi, rtol=0, atol=1e-9):
            raise ValueError("Dihedral edges must span exactly 2 pi radians.")
    return axes


def landscape(free, periodic):
    """Flood face-connected bins, treating holes as inaccessible."""

    def neighbors(site):
        for axis, extent in enumerate(free.shape):
            for sign in (-1, 1):
                pos = list(site)
                pos[axis] += sign
                if periodic[axis]:
                    pos[axis] %= extent
                if 0 <= pos[axis] < extent and np.isfinite(free[tuple(pos)]):
                    yield tuple(pos)

    visited = set()
    minima = []
    for site in np.ndindex(free.shape):
        if site in visited or not np.isfinite(free[site]):
            continue
        queue = [site]
        visited.add(site)
        lower = False
        while queue:
            for nxt in neighbors(queue.pop()):
                lower |= free[nxt] < free[site]
                if nxt not in visited and free[nxt] == free[site]:
                    queue.append(nxt)
                    visited.add(nxt)
        if not lower:
            minima.append(site)
    minima.sort(key=lambda i: free[i])
    start = minima[0]
    costs = np.full_like(free, np.inf, dtype=float)
    costs[start] = free[start]
    heap = [(costs[start], start)]
    while heap:
        level, site = heapq.heappop(heap)
        if level > costs[site]:
            continue
        for other in neighbors(site):
            trial = max(level, free[other])
            if trial < costs[other]:
                costs[other] = trial
                heapq.heappush(heap, (trial, other))
    return [
        dict(
            index=list(i),
            free_energy_ev=float(free[i]),
            barrier_from_global_ev=float(costs[i] - free[start])
            if np.isfinite(costs[i])
            else None,
        )
        for i in minima
    ]


def grid_result(free, axes, periodic):
    """Shift the sampled minimum to zero, preserving empty bins as null."""
    if not np.any(np.isfinite(free)):
        raise ValueError("No supported bins in this sampling grid.")
    free = free - np.min(free[np.isfinite(free)])
    edges = [x.tolist() for x in axes]
    return dict(
        bin_edges=edges[0] if len(axes) == 1 else edges,
        pmf_ev=np.where(np.isfinite(free), free, None).tolist(),
        minima=landscape(free, periodic),
    )


def histogram(samples, axes, periodic, kt, logw=None):
    """Accumulate log probabilities before dividing by actual bin volumes."""
    points = _array(samples, 2)
    if points.shape[1] != len(axes):
        raise ValueError("Sample dimension does not match the CV grid.")
    indices = []
    volume = 1.0
    for i, (axis, wrapped) in enumerate(zip(axes, periodic)):
        x = points[:, i]
        if wrapped:
            x = axis[0] + (x - axis[0]) % (2 * np.pi)
        if x.min() < axis[0] or x.max() > axis[-1]:
            raise ValueError("Extend bin_edges to include all observed samples.")
        indices.append(
            np.minimum(np.searchsorted(axis, x, side="right") - 1, len(axis) - 2)
        )
        volume = np.multiply.outer(volume, np.diff(axis))
    weights = np.zeros(len(points)) if logw is None else _array(logw)
    if len(weights) != len(points):
        raise ValueError("Provide one log weight per observation.")
    weights -= logsumexp(weights)
    mass = np.full(volume.shape, -np.inf)
    np.logaddexp.at(mass, tuple(indices), weights)
    out = grid_result(-kt * (mass - np.log(volume)), axes, periodic)
    out.update(
        probability=np.exp(mass).tolist(),
        unbiased_effective_samples=float(np.exp(-logsumexp(2 * weights))),
    )
    return out


def umbrella_grid(rows, samples, axes, periodic, kt):
    """Use all harmonic cross-energies, restoring MBAR's column offsets."""
    points = np.concatenate(samples)
    springs = np.asarray(rows)
    delta = displacement(points, springs[:, None, ::2], periodic)
    bias = 0.5 * np.sum(springs[:, None, 1::2] * delta**2, axis=2)
    out, denom = _mbar(bias, list(map(len, samples)), kt)
    out.update(histogram(points, axes, periodic, kt, bias.min(axis=0) / kt - denom))
    return out


def tabulated_surface(p, kt):
    """Analyze an unbiased or log-weighted two-coordinate sample table."""
    flags = p["periodic_axes"] or [False, False]
    if len(flags) != 2 or any(type(x) is not bool for x in flags):
        raise ValueError("periodic_axes must be two booleans.")
    axes = axes_for(p["bin_edges"], flags)
    return histogram(p["cv_samples"], axes, flags, kt, p["log_weights"] or None)
