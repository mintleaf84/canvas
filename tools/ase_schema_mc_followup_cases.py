"""Check reduced Monte Carlo workflows against explicit statistical weights."""

from contextlib import redirect_stdout
from io import StringIO

import numpy as np


def state(provider, species):
    from ase_physics_cases import _structure

    cell = 8. * np.eye(3)
    coordinates = np.array([[.1, .12, .13], [.3, .12, .13]])
    structure = _structure(provider, cell, coordinates)
    structure.elements = species
    return structure


class SiteEnergy:
    """Exact diagonal occupation energy on a two-site lattice."""

    config = {"site_offset": .2}

    def compute(self, structure):
        return .2 * (structure.elements[0] == "Ne"), None, None


def replica_exchange(provider, directory):
    """Check the target Boltzmann ratio and scheduled equal-energy swaps."""
    from scipy.constants import Boltzmann, elementary_charge

    cold, hot = 300., 900.
    seed = 2
    if provider == "ase":
        uniform = np.random.default_rng(seed).random()
        log_ratio = (.0 - .2) * (1 / cold - 1 / hot) * elementary_charge / Boltzmann
        return {
            "uphill_accepted": np.log(uniform) < log_ratio,
            "reverse_accepted": True, "specified": [cold, 500., hot],
            "automatic": [cold, np.sqrt(cold * hot), hot],
            "proposed": [1, 1], "accepted": [1, 1], "logged": [2, 4, 5],
        }

    from canvas.mc.engine import run_mc_workflow
    from canvas.mc.tempering import ParallelTempering

    structure = state(provider, ["Ar", "Ne"])
    settings = {"mc_mode": "pt", "random_seed": seed, "temperature_k": cold,
                "initial_temperature_k": hot, "tempering_replicas": 3,
                "tempering_swap_interval": 2, "print_interval": 2,
                "total_steps": 5, "output_prefix": str(directory / "replicas")}
    engine = ParallelTempering(structure, SiteEnergy(), settings)
    # Exercise the actual exchange decision against evaluated states.
    engine.structures[-1] = state(provider, ["Ne", "Ar"])
    engine.energies[-1] = engine.potential.compute(engine.structures[-1])[0]
    pair = ParallelTempering(structure, SiteEnergy(), {
        **settings, "tempering_temperatures": [cold, hot],
    })
    pair.structures[1] = engine.structures[-1]
    pair.energies[1] = engine.energies[-1]
    uphill = pair._attempt_replica_swap(0, 1)
    pair.energies[:] = [.2, 0.]
    pair.structures[:] = [state(provider, ["Ne", "Ar"]), structure.copy()]
    reverse = pair._attempt_replica_swap(0, 1)

    equal = state(provider, ["Ar", "Ar"])
    output = StringIO()
    with redirect_stdout(output):
        result = run_mc_workflow(equal, SiteEnergy(), {
            **settings, "tempering_temperatures": [hot, cold, 500.],
        })
    rows = [line.split("|") for line in output.getvalue().splitlines()
            if "|" in line and line.split("|")[0].strip().isdigit()]
    # Alternating odd/even exchange sweeps leave one proposal per interface.
    assert (directory / "replicas_pt_lowest.vasp").stat().st_size > 0
    return {"uphill_accepted": uphill, "reverse_accepted": reverse,
            "specified": result.pt_temperature_ladder, "automatic": engine.temperatures,
            "proposed": [int(rows[0][2]), int(rows[1][2]) - int(rows[0][2])],
            "accepted": result.pt_exchange_matrix,
            "logged": [int(row[0]) for row in rows]}


def wang_landau(provider, directory):
    """Replay a two-bin flat-histogram walk with known energies."""
    seed = 13
    bounds = [-.125, .5]
    bins = 10
    edges = np.linspace(*bounds, bins + 1)
    occupied_bins = np.searchsorted(edges, [0., .2], side="right") - 1
    flatness, threshold = .75, .3
    if provider == "ase":
        rng = np.random.default_rng(seed)
        histogram = np.zeros(2)
        density = np.zeros(2)
        changes = [1.]
        occupied = 0
        for step in range(1, 101):
            rng.integers(2)
            candidate = 1 - occupied
            # The proposed partner is unique. Its choice consumes no draw.
            if np.log(rng.random()) < density[occupied] - density[candidate]:
                occupied = candidate
            density[occupied] += changes[-1]
            histogram[occupied] += 1
            if step % 20 == 0 and histogram.min() >= flatness * histogram.mean():
                changes.append(changes[-1] / 2)
                histogram.fill(0.)
                if changes[-1] < threshold:
                    break
        full_density, full_histogram = np.zeros(bins), np.zeros(bins)
        full_density[occupied_bins] = density
        full_histogram[occupied_bins] = histogram
        return {"centers": (edges[:-1] + edges[1:]) / 2,
                "log_dos": full_density, "histogram": full_histogram,
                "ln_f": changes, "converged": changes[-1] < threshold,
                "steps": step, "energy": .2 * occupied}

    from canvas.mc.engine import run_mc_workflow

    result = run_mc_workflow(state(provider, ["Ar", "Ne"]), SiteEnergy(), {
        "output_prefix": str(directory / "wl"), "mc_mode": "wang_landau",
        "random_seed": seed, "total_steps": 100, "wl_bins": bins,
        "wl_energy_bounds": bounds, "wl_flatness": flatness, "wl_f_final": threshold,
    })
    return {"centers": result.energy_bins, "log_dos": result.log_dos,
            "histogram": result.histogram, "ln_f": result.f_history,
            "converged": result.converged, "steps": result.total_steps,
            "energy": result.final_energy}


def semi_grand(provider, directory):
    """Check chemical-potential direction and a periodic single vacancy move."""
    if provider == "ase":
        from ase import Atoms

        atom_pair = Atoms("Ar2", positions=[[.8, 0., 0.], [6.4, 0., 0.]],
                          cell=8. * np.eye(3), pbc=True)
        assert atom_pair.get_distance(0, 1, mic=True) < 2.8
        return {"chemical": ["Ne", "Ne"], "best": ["Ne", "Ne"], "energy": .2,
                "vacancy_on": ["Vac", "Ar"], "vacancy_off": ["Ar", "Vac"]}

    from canvas.mc.engine import run_mc_workflow

    chemical = run_mc_workflow(state(provider, ["Ar", "Ne"]), SiteEnergy(), {
        "mc_mode": "sgcmc", "random_seed": 4, "total_steps": 8, "print_interval": 2,
        "output_prefix": str(directory / "chemical"),
        "chemical_potentials": {"Ar": 0., "Ne": 4.},
    })
    vacancy = state(provider, ["Ar", "Vac"])
    coordinates = vacancy.cart_coords.copy()
    coordinates[1, 0] = 6.4
    vacancy.cart_coords = coordinates
    hops = {}
    for enabled in (True, False):
        result = run_mc_workflow(vacancy, SiteEnergy(), {
            "mc_mode": "sgcmc", "random_seed": 4, "total_steps": 1,
            "output_prefix": str(directory / f"vacancy-{enabled}"),
            "enable_vacancy_hopping": enabled, "neighbor_cutoff": 2.8,
        })
        hops[enabled] = result.final_structure.elements
    return {"chemical": chemical.final_structure.elements,
            "best": chemical.lowest_structure.elements, "energy": chemical.final_energy,
            "vacancy_on": hops[True], "vacancy_off": hops[False]}


CASES = [
    ("schema_mc_replica_exchange", "canvas.mc.tempering.ParallelTempering",
     "canonical Boltzmann weight ratio and alternating neighbor exchanges", "analytic",
     "replica exchange decisions, ladder and output cadence", "K; count",
     1e-10, 1e-12, replica_exchange),
    ("schema_mc_wang_landau", "canvas.mc.wang_landau.WangLandauEngine",
     "two-bin discrete flat histogram oracle", "analytic",
     "bin centers, density of states, flatness and convergence", "eV; count",
     1e-10, 1e-12, wang_landau),
    ("schema_mc_semi_grand", "canvas.mc.sgcmc.SGCMCEngine",
     "semi-grand potential and ASE minimum-image vacancy pair", "ASE+analytic",
     "favored occupancy, energy and optional vacancy hop", "eV; species",
     1e-10, 1e-12, semi_grand),
]

CASE_OPTIONS = {
    "schema_mc_replica_exchange": (("mc", "mc_mode", "pt"),) + tuple(
        ("mc", field, "parameter") for field in (
            "tempering_replicas", "tempering_swap_interval",
            "tempering_temperatures", "print_interval",
        )
    ),
    "schema_mc_wang_landau": (("mc", "mc_mode", "wang_landau"),) + tuple(
        ("mc", field, "parameter") for field in (
            "wl_energy_bounds", "wl_bins", "wl_flatness", "wl_f_final",
        )
    ),
    "schema_mc_semi_grand": (
        ("mc", "mc_mode", "sgcmc"),
        ("mc", "chemical_potentials", "parameter"),
        ("mc", "enable_vacancy_hopping", "parameter"),
    ),
}


def kinetic_time_cap(provider, directory):
    """An unexecuted exponential event cannot change the capped final state."""
    from scipy.constants import Boltzmann, elementary_charge

    seed = 7
    attempt, barrier, temperature = 1e12, .06, 300.
    rate = attempt * np.exp(-barrier * elementary_charge / (Boltzmann * temperature))
    waits = -np.log(np.random.default_rng(seed).random(4)[::2]) / rate
    stops = [.5 * waits[0], waits[0] + .5 * waits[1]]
    counts = [0, 1]
    if provider == "ase":
        return {"terminal_time_ps": [time * 1e12 for time in stops],
                "steps": [[0], [0, 1]], "motion": [0., 2.56],
                "species": [["Ar", "Vac"], ["Vac", "Ar"]]}

    from canvas.mc.engine import run_mc_workflow

    data = {"terminal_time_ps": [], "steps": [], "motion": [], "species": []}
    for count, time in zip(counts, stops):
        result = run_mc_workflow(state(provider, ["Ar", "Vac"]), SiteEnergy(), {
            "output_prefix": str(directory / f"capped-{count}"), "mc_mode": "kmc",
            "kmc_mode": "vacancy", "random_seed": seed, "total_steps": 4,
            "max_time_s": time, "attempt_frequency": attempt, "base_barrier": barrier,
            "temperature_k": temperature, "sample_interval": 3,
            "trajectory_interval": 3, "neighbor_cutoff": 2.,
        })
        data["terminal_time_ps"].append(result.extra_metadata["physical_time_s"] * 1e12)
        data["steps"].append(result.steps)
        data["motion"].append(result.extra_metadata["final_msd_ang2"])
        data["species"].append(result.final_structure.elements)
    return data


CASES.append(
    ("schema_mc_kmc_time_cap", "canvas.mc.kmc.KMCEngine",
     "single-channel exponential waiting time and deterministic periodic hop",
     "analytic", "finite horizon, completed transitions and terminal occupancy",
     "ps; Å²", 1e-10, 1e-10, kinetic_time_cap)
)
CASE_OPTIONS["schema_mc_kmc_time_cap"] = (("mc", "max_time_s", "parameter"),)
