"""Local basin hopping within the Crystor trial and geometry budgets."""

from collections import Counter

import numpy as np

from canvas.constants import BOLTZMANN_CONSTANT_EV_K


class BasinHopper:
    """Keep one quenched Metropolis state per sampled formula multiplicity."""

    def __init__(self, params, distance_checker, rng):
        self.fraction = params["basin_hopping_fraction"]
        self.step = params["basin_hopping_step"]
        self.thermal_energy = BOLTZMANN_CONSTANT_EV_K * params["basin_hopping_temperature"]
        self.bounds = (
            params.get("cluster_radius"), params.get("wire_radius"),
            params.get("layer_thickness"),
        )
        self.distance_checker = distance_checker
        self.rng = rng
        self.states = {}

    def _confined(self, struct):
        mask = np.asarray(struct.pbc, dtype=bool)
        dim = int(mask.sum())
        if dim == 3 or self.bounds[dim] is None:
            return True
        points = struct.cartesian_coords
        centered = points - points.mean(axis=0)
        bound = self.bounds[dim]
        if dim == 0:
            return bool(np.max(np.linalg.norm(centered, axis=1)) <= bound)
        axes, _ = np.linalg.qr(struct.lattice[mask].T, mode="reduced")
        open_coords = centered - (centered @ axes) @ axes.T
        if dim == 1:
            return bool(np.max(np.linalg.norm(open_coords, axis=1)) <= bound)
        normal = np.cross(axes[:, 0], axes[:, 1])
        return bool(np.ptp(open_coords @ normal) <= bound)

    def propose(self):
        """Return a valid perturbed seed and its parent's trial and group."""
        if not self.states or self.rng.random() >= self.fraction:
            return None
        z = int(self.rng.choice(sorted(self.states)))
        group, parent = self.states[z]
        proposal = parent.copy()
        drift = self.rng.normal(size=(parent.num_atoms, 3))
        drift -= drift.mean(axis=0)
        drift = np.where(proposal.selective_mask, drift, 0.0)
        largest = np.max(np.linalg.norm(drift, axis=1))
        if largest <= 1e-12:
            return None
        proposal.cartesian_coords = parent.cartesian_coords + drift * self.step / largest
        proposal.wrap_positions()
        return self._checked(proposal, group, z, parent.info["trial_id"])

    def _checked(self, proposal, group, z, trial_id):
        """Apply the same physical constraints to all parent-based moves."""
        if not self._confined(proposal):
            return None
        elements = np.asarray(proposal.elements)
        coords = proposal.frac_coords
        for element in Counter(proposal.elements):
            mask = elements == element
            if self.distance_checker.check_intra_site_clash(
                coords[mask], element, proposal.lattice, proposal.pbc
            ) or self.distance_checker.check_inter_site_clash(
                coords[mask], element, coords[~mask], elements[~mask].tolist(),
                proposal.lattice, proposal.pbc,
            ):
                return None
        proposal.info = {
            "space_group": "Perturbed",
            "formula_units": z,
        }
        return proposal, group, z, trial_id

    def observe(self, result, group, z, parent_trial):
        """Update a chain using total enthalpy differences at fixed composition."""
        if result.num_atoms < 2:
            return
        entry = self.states.get(z)
        if entry is None:
            self.states[z] = (group, result)
            return
        previous = entry[1]
        delta = result.num_atoms * (
            result.info["enthalpy_per_atom"] - previous.info["enthalpy_per_atom"]
        )
        accept = delta <= 0.0
        if not accept and parent_trial is not None and self.thermal_energy > 0:
            accept = self.rng.random() < np.exp(-delta / self.thermal_energy)
        if accept:
            self.states[z] = (group, result)
