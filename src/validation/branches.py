"""Connect mass-weighted eigenspaces and match incomplete frequency data."""

import numpy as np
from scipy.optimize import linear_sum_assignment

from canvas.phonon.mode_analysis import _groups, _overlaps


def connect(solver, cart, breaks):
    """Reset labels at path breaks and report subspace overlap per step."""
    frequencies, overlaps = [], []
    for i, q in enumerate(cart):
        values, vectors = solver.solve_eigenvalues(q)
        if i == 0 or i in breaks:
            score = np.ones(len(values))
        else:
            order, score = _overlaps(
                previous, vectors, _groups(frequencies[-1], 1e-5), _groups(values, 1e-5)
            )
            values, vectors = values[order], vectors[:, order]
        previous = vectors
        frequencies.append(values)
        overlaps.append(score.tolist())
    return np.asarray(frequencies), overlaps


def match(groups, modes, tolerance):
    """Use a one-to-one assignment and detect nearly equal alternatives."""
    rows = []
    for position, (observations, values) in enumerate(zip(groups, modes)):
        cost = np.full((len(observations), len(values)), np.inf)
        for i, obs in enumerate(observations):
            label = obs["branch"]
            if label.isdecimal():
                index = int(label) - 1
                if not 0 <= index < len(values):
                    raise ValueError("Branch index must be in 1..3N")
                cost[i, index] = abs(values[index] - obs["value"])
            else:
                cost[i] = abs(values - obs["value"])
        assigned, indices = linear_sum_assignment(cost)
        if len(indices) != len(observations):
            raise ValueError("More reference peaks than modes at one q")
        best = cost[assigned, indices].sum()
        for i, j in zip(assigned, indices):
            obs = observations[i]
            other = cost.copy()
            other[i, j] = np.inf
            try:
                a, b = linear_sum_assignment(other)
                ambiguous = other[a, b].sum() - best <= max(tolerance, obs["sigma"])
            except ValueError:
                ambiguous = False
            rows.append(
                dict(
                    obs,
                    point=position,
                    mode=int(j + 1),
                    predicted=float(values[j]),
                    ambiguous=bool(ambiguous),
                )
            )
    return rows
