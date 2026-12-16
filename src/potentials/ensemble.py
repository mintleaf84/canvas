"""Evaluate independent models sharing energy zeros and force conventions."""

import numpy as np

from canvas.potentials.base import BasePotential


class EnsemblePotential(BasePotential):
    """Use committee means for dynamics and expose population disagreement."""

    def __init__(self, members):
        super().__init__()
        from canvas.io.checkpoint import calculation_identity

        self.members = tuple(members)
        self.member_identities = [
            calculation_identity([], m, {}, "ensemble_member") for m in self.members
        ]
        if len(set(map(id, self.members))) < 2 or len(
            set(map(id, self.members))
        ) != len(self.members):
            raise ValueError("Supply at least two distinct committee members")

    def predict(self, struct, compute_forces=True, compute_stress=True):
        """Return means, energy spread and vector disagreement per atom."""
        from canvas.active_learning.engine import force_disagreement

        values = [
            m.compute(
                struct.copy(),
                compute_forces=compute_forces,
                compute_stress=compute_stress,
            )
            for m in self.members
        ]
        energy, forces, stress = zip(*values)
        if not np.isfinite(energy).all():
            raise ValueError("Invalid committee energies")
        spread = {"energy_std_eV_atom": float(np.std(energy) / len(struct))}
        force = None
        if compute_forces:
            spread["force_std_eV_A"] = force_disagreement(np.stack(forces)).tolist()
            force = np.mean(forces, axis=0)
        sigma = None
        if compute_stress and not all(s is None for s in stress):
            if any(s is None for s in stress) or not np.isfinite(stress).all():
                raise ValueError("Inconsistent committee stress support")
            sigma = np.mean(stress, axis=0)
            spread["stress_std_eV_A3"] = np.std(stress, axis=0).tolist()
        return (float(np.mean(energy)), force, sigma), spread

    def compute(self, struct, compute_forces=True, compute_stress=True):
        """Return committee means in native CANVAS units."""
        return self.predict(struct, compute_forces, compute_stress)[0]
