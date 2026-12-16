"""Mode connection in a common reciprocal gauge."""

import numpy as np
from scipy.optimize import linear_sum_assignment


def _groups(frequencies, tolerance):
    """Group sorted frequencies whose full span is at most tolerance (THz)."""
    order = np.argsort(frequencies, kind="stable")
    values = np.asarray(frequencies)[order]
    groups = np.empty(len(values), dtype=int)
    start = 0
    label = 0
    for end, value in enumerate(values):
        if value - values[start] > tolerance:
            start = end
            label += 1
        groups[order[end]] = label
    return groups


def _connect(previous, current, prior_groups, current_groups):
    """Assign modes with unitary-invariant scores across degenerate groups."""
    overlap = np.abs(previous.conj().T @ current) ** 2
    score = overlap.copy()
    for labels, axis in ((prior_groups, 0), (current_groups, 1)):
        for label in np.unique(labels):
            indices = np.flatnonzero(labels == label)
            if len(indices) > 1:
                if axis == 0:
                    score[indices, :] = score[indices, :].mean(axis=0)
                else:
                    score[:, indices] = score[:, indices].mean(axis=1)[:, None]
    # Within tied group assignments prefer the incoming polarization. Returned
    # columns stay actual eigenvectors, even for near-degenerate eigenvalues.
    return linear_sum_assignment(-(score + 1e-10 * overlap))[1]
