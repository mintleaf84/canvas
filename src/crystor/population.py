"""Quenched population moves interleaved with independent AIRSS trials."""

import numpy as np
from scipy.optimize import linear_sum_assignment

from canvas.core.geometry import minimum_image
from canvas.crystor.basin import BasinHopper


def _offset(parent, target):
    """Match identical species in the parent's metric and remove translation."""
    elements = np.asarray(parent.elements)
    delta = np.zeros((parent.num_atoms, 3))
    for symbol in sorted(set(elements)):
        a = np.flatnonzero(elements == symbol)
        b = np.flatnonzero(np.asarray(target.elements) == symbol)
        diff = target.frac_coords[None, b, :] - parent.frac_coords[a, None, :]
        vectors = minimum_image(diff @ parent.lattice, parent.lattice, parent.pbc)
        i, j = linear_sum_assignment(np.linalg.norm(vectors, axis=-1))
        delta[a[i]] = vectors[i, j]
    return delta - delta.mean(axis=0)


class Population(BasinHopper):
    """Retain up to eight particles per Z with personal enthalpy minima."""

    def __init__(self, params, distance_checker, rng):
        super().__init__(params, distance_checker, rng)
        self.origin = params["search_strategy"].split("_")[-1]
        self.pending = None

    def propose(self):
        """Crossover matched sites or update a Cartesian PSO velocity."""
        self.pending = None
        choices = [z for z, pool in self.states.items() if len(pool) >= 2]
        if not choices or self.rng.random() >= self.fraction:
            return None
        z = int(self.rng.choice(sorted(choices)))
        pool = self.states[z]
        index = int(self.rng.integers(len(pool)))
        group, parent, best, velocity = pool[index]
        leader = min(pool, key=_score)[2]
        rng = self.rng
        if self.origin == "genetic":
            mate = min((row for i, row in enumerate(pool) if i != index), key=_score)[2]
            self.partner = mate.info["trial_id"]
            mask = rng.permutation(parent.num_atoms) < parent.num_atoms // 2
            drift = _offset(parent, mate) * mask[:, None]
            drift += rng.normal(scale=self.step / 3, size=velocity.shape)
        else:
            drift = 0.7 * velocity
            for target in (best, leader):
                drift += 1.4 * rng.random(velocity.shape) * _offset(parent, target)
            if not drift.any():
                drift = rng.normal(scale=self.step / 3, size=velocity.shape)
        drift -= drift.mean(axis=0)
        if parent.selective_mask is not None:
            drift = np.where(parent.selective_mask, drift, 0.0)
        drift /= max(1.0, np.linalg.norm(drift, axis=1).max() / self.step)
        proposal = parent.copy()
        proposal.cartesian_coords = parent.cartesian_coords + drift
        proposal.wrap_positions()
        trial = parent.info["trial_id"]
        candidate = self._checked(proposal, group, z, trial)
        if candidate:
            self.pending = (index, drift)
        return candidate

    def observe(self, result, group, z, parent_trial):
        """Only converged trials enter this method through the search engine."""
        if result.num_atoms < 2:
            return
        pool = self.states.setdefault(z, [])
        if parent_trial is not None and self.origin == "pso":
            index, velocity = self.pending
            best = min(
                (pool[index][2], result), key=lambda s: s.info["enthalpy_per_atom"]
            )
            pool[index] = (group, result, best, velocity)
        else:
            pool.append((group, result, result, np.zeros((result.num_atoms, 3))))
            pool.sort(key=_score)
            del pool[8:]


def _score(row):
    return row[2].info["enthalpy_per_atom"]
