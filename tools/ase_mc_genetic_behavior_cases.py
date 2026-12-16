"""Exercise lattice genetic search against exact small occupation landscapes."""

from functools import partial

import numpy as np


def _structure(species):
    from canvas.core.structure import Structure

    sites = [[i / 7., .2 + (i % 2) * .1, .3] for i in range(len(species))]
    return Structure(np.diag([12., 9., 8.]), species, sites)


class Landscape:
    """Record scalar occupation energies without invoking a force model."""

    def __init__(self, constant=False):
        self.values = []
        self.constant = constant

    def compute(self, atoms):
        energy = 0. if self.constant else sum(
            2**i for i, symbol in enumerate(atoms.elements) if symbol == "Ne"
        )
        self.values.append(float(energy))
        return float(energy), np.zeros((atoms.num_atoms, 3)), np.zeros((3, 3))


BASE = {"mc_mode": "ga", "population_size": 7, "total_generations": 1,
        "elite_count": 3, "random_seed": 2, "crossover_rate": 1.,
        "mutation_rate": 1., "mutation_swaps": 1, "tournament_size": 2}


def final_offspring(provider, directory):
    """The last evaluated generation must contribute to the reported minimum."""
    if provider == "ase":
        # The three occupied lowest-valued sites give 1 + 2 + 4 eV.
        return {"lowest": 7., "initial": 56., "history": [11., 7.],
                "calls": 7 + (7 - 3), "steps": [0, 1],
                "species": ["Ne"] * 3 + ["Ar"] * 3}

    from canvas.mc.engine import run_mc_workflow

    calculator = Landscape()
    result = run_mc_workflow(_structure(["Ar"] * 3 + ["Ne"] * 3), calculator, {
        **BASE, "output_prefix": str(directory / "ga"),
    })
    # The fixture specifically needs to find the optimum among its offspring.
    assert min(calculator.values[:7]) == 11 and min(calculator.values[7:]) == 7
    assert (directory / "ga_ga_lowest.vasp").stat().st_size > 0
    return {"lowest": result.lowest_energy, "initial": result.initial_energy,
            "history": result.energies, "calls": len(calculator.values),
            "steps": result.steps, "species": result.lowest_structure.elements}


class LimitedShuffles:
    """Bound the baseline reproducer even if its resampling never terminates."""

    def __init__(self, rng):
        self.rng = rng
        self.shuffles = 0

    def shuffle(self, value):
        self.shuffles += 1
        if self.shuffles > 1000:
            raise RuntimeError("GA immigrant sampling exceeded 1000 shuffles")
        return self.rng.shuffle(value)

    def __getattr__(self, name):
        return getattr(self.rng, name)


def small_population(provider, directory, species):
    """A limited number of distinct occupations cannot prevent termination."""
    if provider == "ase":
        return {"completed": [0, 1], "cataclysms": 1, "energy": 0.,
                "stoichiometric": True, "population": 6}

    from canvas.mc.genetic import GeneticAlgorithm

    engine = GeneticAlgorithm(_structure(species), Landscape(constant=True), {
        **BASE, "population_size": 6, "elite_count": 2,
        "output_prefix": str(directory / "tiny"),
    })
    engine.rng = LimitedShuffles(engine.rng)
    result = engine.run()
    return {"completed": result.steps, "cataclysms": result.ga_cataclysms,
            "energy": result.lowest_energy, "population": len(engine.population),
            "stoichiometric": all(sorted(chromosome) == sorted(species)
                                  for chromosome in engine.population)}


def genetic_operators(provider, directory):
    """Audit crossover, mutation and tournament behavior on real chromosomes."""
    parent_a = ["Ne", "Ar"] * 3
    parent_b = ["Ar", "Ne"] * 3
    if provider == "ase":
        expected_mutant = parent_a.copy()
        random = np.random.default_rng(19)
        for i, j in [random.choice(6, size=2, replace=False) for _ in range(2)]:
            expected_mutant[i], expected_mutant[j] = expected_mutant[j], expected_mutant[i]
        return {"crossover_off": [parent_a, parent_b],
                "crossover_on": [parent_a[:4] + parent_b[4:],
                                 parent_b[:4] + parent_a[4:]],
                "mutant": expected_mutant,
                "mutation_events": [False, True], "tournament_size": [2]}

    from canvas.mc.genetic import GeneticAlgorithm

    class Observer(GeneticAlgorithm):
        def _tournament_selection(self, k=3):
            sizes.add(k)
            return super()._tournament_selection(k)

        def _mutate(self, chromosome, n_swaps=None):
            if n_swaps is None:
                mutations.append(True)
            return super()._mutate(chromosome, n_swaps)

    atoms = _structure(["Ar"] * 3 + ["Ne"] * 3)
    fractions = np.repeat(np.array([.05, .10, .15, .20, .90, .95])[:, None], 3, 1)
    atoms.frac_coords = fractions
    results = {}
    sizes = set()
    activity = []
    for enabled, key in ((False, "off"), (True, "on")):
        mutations = []
        engine = Observer(atoms, Landscape(), {
            **BASE, "mutation_swaps": 2, "crossover_rate": float(enabled),
            "mutation_rate": float(enabled), "output_prefix": str(directory / key),
        })
        engine.rng = np.random.default_rng(17)
        results[f"crossover_{key}"] = engine._crossover_spatial(parent_a, parent_b)
        engine.run()
        activity.append(bool(mutations))
    engine.rng = np.random.default_rng(19)
    return {**results, "mutant": engine._mutate(parent_a),
            "mutation_events": activity, "tournament_size": sorted(sizes)}


CASES = [
    ("schema_mc_ga_final_offspring", "canvas.mc.genetic.GeneticAlgorithm",
     "exact binary site-weight landscape", "analytic",
     "terminal minimum, reported initial energy, evaluation count and occupancy",
     "eV; count", 0., 0., final_offspring),
    ("schema_mc_ga_small_mixture", "canvas.mc.genetic.GeneticAlgorithm",
     "two distinct two-site occupations", "analytic",
     "bounded resampling, generation and exact composition", "count", 0., 0.,
     partial(small_population, species=["Ar", "Ne"])),
    ("schema_mc_ga_single_site", "canvas.mc.genetic.GeneticAlgorithm",
     "one fixed occupation", "analytic", "termination of single-site mutation",
     "count", 0., 0., partial(small_population, species=["Ar"])),
    ("schema_mc_ga_operators", "canvas.mc.genetic.GeneticAlgorithm",
     "known spatial split and deterministic swaps", "analytic",
     "children, mutation occurrence, pair-swap count and tournament size",
     "occupation; count", 0., 0., genetic_operators),
]
CASE_OPTIONS = {
    "schema_mc_ga_final_offspring": (
        ("mc", "mc_mode", "ga"), ("mc", "population_size", "parameter"),
        ("mc", "total_generations", "parameter"), ("mc", "elite_count", "parameter"),
    ),
    "schema_mc_ga_operators": tuple(("mc", name, "parameter") for name in (
        "crossover_rate", "mutation_rate", "mutation_swaps", "tournament_size",
    )),
}


def mc_shell_order(provider, directory):
    """Compute independent Warren–Cowley shell populations under ASE MIC."""
    from ase_physics_cases import _structure as from_fractional

    cell = np.diag([8., 9., 10.])
    coords = [[.03, .20, .10], [.87, .22, .10], [.23, .20, .10], [.30, .22, .10]]
    species = np.array(["Ar", "Ne", "Ar", "Ne"])
    cutoffs = [1.45, 3.20]
    structure = from_fractional(provider, cell, coords)
    if provider == "ase":
        structure.set_chemical_symbols(species)
        distances = structure.get_all_distances(mic=True)
        matrices = []
        for lower, upper in zip([0., cutoffs[0]], cutoffs):
            mask = (distances > lower) & (distances <= upper)
            order = np.zeros((2, 2))
            for i, center in enumerate(("Ar", "Ne")):
                count = mask[species == center].sum()
                if count:
                    for j, neighbor in enumerate(("Ar", "Ne")):
                        p = mask[np.ix_(species == center, species == neighbor)].sum() / count
                        order[i, j] = 1 - p / .5
            matrices.append(order)
        return matrices

    from canvas.mc.engine import MCEngine

    structure.elements = species.tolist()
    engine = MCEngine(structure, Landscape(), {"sro_cutoffs": cutoffs[::-1]})
    return engine.compute_sro_matrix(structure)


def mc_relaxation_controls(provider, directory):
    """Compare unrelaxed and tightly relaxed LJ energies at fixed cell and origin."""
    from ase_physics_cases import _calculator, _structure as from_fractional

    cell = np.diag([20., 20., 20.])
    coords = [[.2, .2, .2], [.41, .2, .2]]
    structure = from_fractional(provider, cell, coords)
    calculator = _calculator(provider)

    if provider == "ase":
        from ase.constraints import FixAtoms
        from ase.optimize import BFGS

        structure.calc = calculator
        structure.set_constraint(FixAtoms(indices=[0]))
        uncoupled = structure.get_potential_energy()
        initial = structure.get_positions()
        assert BFGS(structure, logfile=None).run(fmax=1e-7, steps=100)
        minimized = structure.get_potential_energy()
        return {"raw_energy": uncoupled, "loose_energy": uncoupled,
                "minimum_energy": minimized, "position": structure.get_positions(),
                "restricted_step": True, "origin": initial[0]}

    from canvas.mc.engine import MCEngine

    def evaluate(steps, tol):
        target = structure.copy()
        engine = MCEngine(target, calculator, {"relax_substeps": steps, "force_tol": tol})
        energy = engine._evaluate_energy(target)
        return energy, target.cart_coords.copy()

    raw, _ = evaluate(0, 1e-6)
    loose, _ = evaluate(70, 1.)
    first, _ = evaluate(1, 1e-6)
    minimum, positions = evaluate(70, 1e-6)
    return {"raw_energy": raw, "loose_energy": loose, "minimum_energy": minimum,
            "position": positions, "restricted_step": minimum < first <= raw,
            "origin": positions[0]}


CASES.extend([
    ("schema_mc_sro_shells", "MCEngine.compute_sro_matrix MultiShellSROAnalyzer",
     "ASE minimum image distances with explicit shell occupancies", "ASE+analytic",
     "conditional species probabilities across two shells", "dimensionless",
     1e-12, 1e-12, mc_shell_order),
    ("schema_mc_relaxation_controls", "MCEngine._evaluate_energy",
     "ASE BFGS, pinned first atom and LJ reference", "ASE",
     "effect of local relaxation and its stopping controls", "Å; eV",
     2e-6, 1e-9, mc_relaxation_controls),
])
CASE_OPTIONS["schema_mc_sro_shells"] = (("mc", "sro_cutoffs", "parameter"),)
CASE_OPTIONS["schema_mc_relaxation_controls"] = tuple(
    ("mc", field, "parameter") for field in ("force_tol", "relax_substeps")
)
