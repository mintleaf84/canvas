"""Sample equilibrium integrands and umbrella coordinates with BAOAB."""

import numpy as np

from canvas.constants import BOLTZMANN_CONSTANT_EV_K
from canvas.free_energy.engine import estimate
from canvas.md.bias import harmonic_bias
from canvas.md.nvt import LangevinNVT


class _Window:
    """Fixed-cell force adapter. No pressure observable is defined here."""

    def __init__(self, potential, p, state, sites):
        self.potential = potential
        self.p = p
        self.state = state
        self.sites = sites

    def compute(self, structure):
        energy, forces, _ = self.potential.compute(structure, compute_stress=False)
        if self.p["method"] == "umbrella":
            self.observable, bias, extra = harmonic_bias(
                structure, self.p["cv_atoms"], *self.state
            )
            return energy + bias, forces + extra, None
        k = self.p["spring_ev_a2"]
        displacement = structure.cartesian_coords - self.sites
        reference = 0.5 * k * np.sum(displacement**2)
        self.observable = float(energy - reference)
        mixed = self.state * forces - (1 - self.state) * k * displacement
        mixed[0] = 0
        return reference + self.state * self.observable, mixed, None


def sample_windows(structure, potential, p):
    """Sample independent fixed-cell states without mutating the caller's input."""
    pinned = p["method"] == "ti"
    n = structure.num_atoms
    if pinned and (
        not all(structure.pbc) or n < 2 or len(set(structure.elements)) != 1
    ):
        raise ValueError("Pinned TI requires a periodic monatomic solid with N >= 2.")
    states = p["lambda_grid"] if pinned else p["windows"]
    seeds = np.random.SeedSequence(p["sampling_seed"]).spawn(len(states))
    kt = BOLTZMANN_CONSTANT_EV_K * p["temperature_k"]
    series = []
    for state, seed in zip(states, seeds):
        adapter = _Window(potential, p, state, structure.cartesian_coords.copy())
        md = LangevinNVT(
            structure.copy(),
            adapter,
            p["timestep_fs"],
            p["temperature_k"],
            p["friction_per_fs"],
            fix_com=False,
            seed=seed,
        )
        md.velocities = md.rng.normal(size=md.positions.shape) * np.sqrt(kt / md.masses)
        if pinned:
            md.velocities[0] = 0
            md.noise_sigma[0] = 0
        md.run(p["equilibration_steps"])
        series.append([adapter.observable for _ in md.irun(p["sampling_steps"])])
    if pinned:
        freq = 1e3 * np.sqrt(p["spring_ev_a2"] / md.masses[0, 0]) / (2 * np.pi)
        result = estimate(
            dict(
                p,
                estimator="frenkel_ladd",
                derivatives_ev=series,
                reference_thz=[float(freq)] * (3 * (n - 1)),
                site_count=n,
                anchor_mass_amu=float(md.masses_amu[0]),
                volume_a3=structure.volume,
            )
        )
        result.update(derivatives_ev=series, reference_frequency_thz=freq)
    else:
        windows = [
            dict(center=c, stiffness=k, samples=x) for (c, k), x in zip(states, series)
        ]
        result = estimate(dict(p, estimator="umbrella", windows=windows))
        result.update(windows=windows, cv_atoms=p["cv_atoms"])
    for key in (
        "sampling_seed",
        "equilibration_steps",
        "sampling_steps",
        "timestep_fs",
        "friction_per_fs",
    ):
        result[key] = p[key]
    return result
