"""Real low-cost LJ references for Crystor search and cell controls."""

import json
from functools import partial

import numpy as np

from ase_geometry_cases import structure


def lj_pair(provider, epsilon=.24, sigma=1.6, cutoff=5.5):
    if provider == "ase":
        from ase.calculators.lj import LennardJones

        return LennardJones(epsilon=epsilon, sigma=sigma, rc=cutoff)
    from canvas.potentials.lennard_jones import LennardJonesPotential

    return LennardJonesPotential(epsilon=epsilon, sigma=sigma, cutoff=cutoff)


def dimer_search(provider, directory, strategy):
    from ase import Atoms
    from ase.io import read
    from ase.optimize import BFGS

    trials = 3
    tolerance = 2e-4
    first_hop = 1 if strategy == "airss_basin_hopping" else 2
    expected_origins = ["airss"] * first_hop + ["basin_hopping"] * (trials - first_hop)
    if provider == "ase":
        dimer = Atoms("Ar2", positions=[[0., 0., 0.], [2.1, 0., 0.]])
        dimer.calc = lj_pair(provider)
        assert BFGS(dimer, logfile=None).run(fmax=tolerance, steps=65)
        energy = dimer.get_potential_energy()
        return {"origins": expected_origins, "parent_order": True,
                "accepted": trials, "distances": [dimer.get_distance(0, 1)] * trials,
                "energy": [energy] * trials, "force_converged": True,
                "energy_labels_match_reader": True}

    from canvas import CrystorEngine

    out = directory / "search"
    engine = CrystorEngine({
        "target_formula": "Ar2", "formula_units": "2", "lattice_dim": "0D",
        "symmetry_groups": "1", "group_sampling": "stratified", "random_seed": 41,
        "cluster_radius": 2.3, "target_phases": 1, "max_trials": trials,
        "search_strategy": strategy, "stop_on_target_phases": False,
        "phase_deduplication": False, "relax_atoms": True, "relax_cell": False,
        "relax_steps": 90, "force_tol": tolerance, "optimizer_type": "lbfgs",
        "basin_hopping_fraction": .99999, "basin_hopping_step": .065,
        "output_directory": str(out), "output_prefix": "argon", "export_format": "extxyz",
    }, potential=lj_pair(provider))
    result = engine.run()
    records = result.statistics["all_trial_records"]
    frames = read(out / "argon_all_quenched_trials.extxyz", format="extxyz", index=":")
    energy_labels_match = True
    forces_valid = True
    physical_energies = []
    for frame in frames:
        if frame.calc is None:
            energy_labels_match = forces_valid = False
            continue
        labelled_energy = frame.get_potential_energy()
        frame.calc = lj_pair("ase")
        independent_energy = frame.get_potential_energy()
        physical_energies.append(independent_energy)
        energy_labels_match &= bool(abs(labelled_energy - independent_energy) < 1e-8)
        forces_valid &= bool(np.linalg.norm(frame.get_forces(), axis=1).max() <= tolerance * 1.001)
    return {
        "origins": [record["origin"] for record in records],
        "parent_order": all(
            record["parent_trial_id"] is None if record["origin"] == "airss"
            else 0 < record["parent_trial_id"] < record["trial_id"] for record in records
        ),
        "accepted": result.statistics["accepted"],
        "distances": [frame.get_distance(0, 1) for frame in frames],
        "energy": physical_energies, "force_converged": forces_valid,
        "energy_labels_match_reader": energy_labels_match,
    }


def parallel_review(provider, directory):
    from ase import Atoms
    from ase.io import read
    from ase.spacegroup import Spacegroup

    cutoff = 2.2
    labels = {"geometry_matches": True, "symbols": ["Ar"], "retained": 1,
              "trials": 2, "duplicates": 1, "review_count": 1, "workers": 2,
              "strict_rejected": True, "strict_steric_checks": 2}
    if provider == "ase":
        atoms = Atoms("Ar", cell=[3.4, 3.4, 3.4], pbc=True,
                      scaled_positions=[[0.5, 0.5, 0.5]], calculator=lj_pair("ase", cutoff=cutoff))
        sites, _ = Spacegroup(221).equivalent_sites(atoms.get_scaled_positions())
        return {**labels, "symmetry_verified": len(sites) == 1,
                "energy": atoms.get_potential_energy()}

    from canvas import CrystorEngine

    out = directory / "parallel"
    params = {
        "target_formula": "Ar", "formula_units": "1", "symmetry_groups": "221",
        "lattice_dim": "3D", "max_trials": 2, "target_phases": 1,
        "search_strategy": "airss", "stop_on_target_phases": False,
        "phase_deduplication": True, "quench_workers": 2, "relax_cell": False,
        "relax_atoms": True, "preserve_symmetry": True, "volume_fluctuation": 0.0,
        "review_candidates": 1, "random_seed": 23, "output_directory": str(out),
        "output_prefix": "argon", "export_format": "extxyz",
    }
    result = CrystorEngine(params, potential=lj_pair("canvas", cutoff=cutoff)).run()
    review = result.statistics["vasp_review_directory"]
    from pathlib import Path

    root = Path(review)
    manifest = json.loads((root / "manifest.json").read_text())
    candidate = result.structures[0]
    expected = read(root / manifest["candidates"][0]["directory"] / "POSCAR", format="vasp")

    strict_params = {
        **params, "quench_workers": 1, "min_distance_ratio": 6.,
        "max_attempts_per_site": 2, "max_attempts_per_structure": 1,
    }
    strict = CrystorEngine(strict_params, potential=lj_pair("canvas", cutoff=cutoff))
    from unittest.mock import patch

    with patch.object(strict.dist_checker, "check_intra_site_clash",
                      wraps=strict.dist_checker.check_intra_site_clash) as steric:
        rejected = strict._generate_single_structure(221, 1) is None
        checks = steric.call_count

    return {"geometry_matches": bool(
                np.allclose(candidate.cart_coords, expected.positions) and
                np.allclose(candidate.lattice, expected.cell.array)),
            "symbols": expected.get_chemical_symbols(), "retained": result.num_generated,
            "trials": result.statistics["raw_generated"],
            "duplicates": result.statistics["duplicates_removed"],
            "review_count": len(manifest["candidates"]),
            "workers": result.statistics["quench_workers"],
            "strict_rejected": rejected, "strict_steric_checks": checks,
            "symmetry_verified": candidate.info["symmetry_verified"],
            "energy": candidate.info["energy"]}


def axis_quench(provider, directory, axes):
    dimension = {"xyz": 3, "xy": 2, "x": 2, "y": 2, "z": 1}[axes]
    pbc = {3: (True, True, True), 2: (True, True, False), 1: (False, False, True)}[dimension]
    shape = np.array([2.1 if periodic else 12. for periodic in pbc])
    active = np.array([axis in axes for axis in "xyz"])
    frame = structure(provider, np.diag(shape), pbc, [[0., 0., 0.]], ["Ar"])
    cutoff = 2.42
    if provider == "ase":
        from ase.filters import UnitCellFilter
        from ase.optimize import BFGS

        frame.calc = lj_pair("ase", cutoff=cutoff)
        filt = UnitCellFilter(frame, mask=[*active, False, False, False])
        converged = BFGS(filt, logfile=None).run(fmax=6e-6, steps=80)
        return {"converged": bool(converged), "lengths": frame.cell.lengths(),
                "energy": frame.get_potential_energy(), "periodic": list(frame.pbc),
                "inactive_length_unchanged": np.array_equal(frame.cell.lengths()[~active], shape[~active])}

    from canvas import CrystorEngine

    out = directory / "variable-cell"
    parameters = {
        "target_formula": "Ar", "lattice_dim": f"{dimension}D", "relax_axes": axes,
        "relax_atoms": True, "relax_cell": True, "force_tol": 1e-5,
        "relax_steps": 100, "optimizer_type": "lbfgs", "stress_tol": 2e-4,
        "output_directory": str(out),
    }
    if dimension == 1:
        parameters["axial_force_tol"] = 2e-4
    if dimension == 2:
        parameters["in_plane_stress_tol"] = 1e-4
    engine = CrystorEngine(parameters, potential=lj_pair("canvas", cutoff=cutoff))
    final = engine._quench_structure(frame)
    lengths = np.linalg.norm(final.lattice, axis=1)
    return {"converged": final.info["converged"], "lengths": lengths, "energy": final.info["energy"],
            "periodic": list(final.pbc), "inactive_length_unchanged": np.array_equal(lengths[~active], shape[~active])}


CASES = [
    (f"crystor-behavior.{strategy}", "CrystorEngine.run, BasinHopper.propose/observe",
     "ase.calculators.lj.LennardJones, ase.optimize.BFGS and ASE ExtXYZ readback",
     "independent physical endpoints plus deterministic search policy",
     "real basin search origin/pedigree and independent LJ energy, bond and force validation",
     "Å, eV", 8e-5, 1e-8, partial(dimer_search, strategy=strategy))
    for strategy in ("airss_basin_hopping", "airss_staged_basin_hopping")
]
CASES.append(
    ("crystor-behavior.parallel-review", "CrystorEngine.run/_generate_single_structure",
     "ase.calculators.lj.LennardJones, ase.Spacegroup and ase.io.read (vasp)",
     "ASE suboperations and real orchestration",
     "two worker processes, deduplication, shortlist geometry and steric reject limits",
     "eV, geometry and counts", 1e-8, 1e-9, parallel_review)
)
CASES.extend(
    (f"crystor-behavior.relax-axis-{axes}", "CrystorEngine._quench_structure",
     "ase.filters.UnitCellFilter, ase.optimize.BFGS and ase.calculators.lj.LennardJones",
     "independent optimization endpoint",
     "variable-cell equilibrium and fixed-axis preservation with periodic self-image LJ",
     "Å, eV, boolean PBC", 8e-5, 1e-8, partial(axis_quench, axes=axes))
    for axes in ("xyz", "xy", "z", "x", "y")
)

CASE_OPTIONS = {
    **{f"crystor-behavior.{strategy}": (("crystor", "search_strategy", strategy),)
       for strategy in ("airss_basin_hopping", "airss_staged_basin_hopping")},
    "crystor-behavior.parallel-review": tuple(
        ("crystor", key, "parameter") for key in
        ("quench_workers", "review_candidates", "preserve_symmetry", "min_distance_ratio",
         "max_attempts_per_site", "max_attempts_per_structure")
    ),
    **{
        f"crystor-behavior.relax-axis-{axes}": (
            ("crystor", "relax_axes", axes),
            *(
                (("crystor", "axial_force_tol", "parameter"),) if axes == "z"
                else (("crystor", "in_plane_stress_tol", "parameter"),) if axes != "xyz"
                else ()
            ),
        )
        for axes in ("xyz", "xy", "z", "x", "y")
    },
}
