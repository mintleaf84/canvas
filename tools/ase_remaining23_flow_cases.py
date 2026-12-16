"""Independent CPU checks for unfolding execution, geometry, paths and pre-relaxation."""

from functools import partial
import json

import numpy as np

from ase_physics_cases import _structure
from ase_schema_lattice_cases import THZ


EPSILON, SIGMA, CUTOFF = 0.12, 1.0, 1.50
BOND_EQ = 2 ** (1 / 6) * SIGMA
BOND_START = 1.30
DELTA = 1e-5
Q_QUARTERS = [("GAMMA", [0., 0., 0.], "X", [.5, 0., 0.], 3)]


def _potential(provider):
    if provider == "ase":
        from ase.calculators.lj import LennardJones

        return LennardJones(epsilon=EPSILON, sigma=SIGMA, rc=CUTOFF)

    from canvas.potentials.lennard_jones import LennardJonesPotential

    class ObservedLJ(LennardJonesPotential):
        calls = 0

        def compute(self, *args, **kwargs):
            self.calls += 1
            return super().compute(*args, **kwargs)

    return ObservedLJ(epsilon=EPSILON, sigma=SIGMA, cutoff=CUTOFF)


def _run(directory, structure, potential, **overrides):
    from canvas.controller import CalculateController

    params = {
        "ifc_supercell": [1, 1, 1], "auto_relax": False,
        "auto_kpath": False, "qpath_segments": Q_QUARTERS,
        "output_prefix": "flow", "displacement_symmetry": False,
        "finite_disp": DELTA, "omega_points": 40,
        "asr_type": "simple", "calculate_dos": False, "verify": False,
        **overrides,
    }
    (directory / "input.json").write_text(json.dumps(params, indent=2) + "\n")
    return CalculateController(structure, potential, params).run("unfolding")


def unfold_switch(provider, directory):
    if provider == "ase":
        return {"disabled_result_is_none": True, "force_calls": 0, "output_files": 0}

    atoms = _structure(provider, np.diag([6., 6., 6.]), [[.2, .3, .4]])
    potential = _potential(provider)
    result = _run(directory, atoms, potential, unfold_band=False)
    return {
        "disabled_result_is_none": result is None,
        "force_calls": potential.calls,
        "output_files": len(list(directory.glob("flow*"))),
    }


def separate_supercells(provider, directory):
    """Compare lattice and spectra for independently sized periodic chain cells."""
    pbc = (True, False, False)
    atoms = _structure(provider, np.diag([BOND_EQ, 10., 11.]), [[0., .5, .5]], pbc)
    map_size, sample_size = 2, 3
    if provider == "ase":
        from ase.build import make_supercell

        motif = make_supercell(atoms, np.diag([map_size, 1, 1]))
        sample = make_supercell(motif, np.diag([sample_size, 1, 1]))
        reference = make_supercell(atoms, np.diag([5, 1, 1]))
        reference.calc = _potential(provider)
        forces = []
        for step in (-DELTA, DELTA):
            reference.positions[0, 0] = step
            forces.append(reference.get_forces()[1, 0])
        spring = (forces[1] - forces[0]) / (2 * DELTA)
        q_x = np.array([0., .25, .5])
        longitudinal = THZ * np.sqrt(4 * spring / atoms.get_masses()[0]) * np.sin(np.pi * q_x)
        return {
            "dimensions": [len(atoms), len(motif), len(sample), 3 * len(motif)],
            "lattice": np.array([atoms.cell, motif.cell, sample.cell]),
            "q_x": q_x, "longitudinal_thz": longitudinal,
            "workflow_atom_ids_unique": True,
        }

    from canvas.workflow.artifacts import encode

    atoms.add_site_property("workflow_atom_id", ["original_host_site"])
    result = _run(directory, atoms, _potential(provider),
                  unfold_supercell=[map_size, 1, 1], ifc_supercell=[sample_size, 1, 1])
    host, motif, sample = result.reference_primitive, result.unfolding_supercell, result.fc_data.supercell
    try:
        encode(result.fc_data)
    except ValueError as exc:
        if "Structure atom IDs must be unique" not in str(exc):
            raise
        unique_ids = False
    else:
        unique_ids = all("original_host_site" in cell.site_properties["workflow_atom_id"]
                         for cell in (host, motif, sample))
    # At a folded degeneracy the eigenvectors can share the same projected branch.
    np.savez(directory / "spectrum.npz", freqs=result.freqs, weights=result.weights)
    longitudinal = np.max(np.where(result.weights > .01, result.freqs, -np.inf), axis=1)
    return {
        "dimensions": [host.num_atoms, motif.num_atoms, sample.num_atoms, result.freqs.shape[1]],
        "lattice": np.array([host.lattice, motif.lattice, sample.lattice]),
        "q_x": result.q_coords_frac[:, 0],
        "longitudinal_thz": longitudinal,
        "workflow_atom_ids_unique": unique_ids,
    }


def auto_kpath(provider, directory):
    """Use cubic symmetry-plane coordinates from ASE CUB and a manual override."""
    atoms = _structure(provider, BOND_EQ * np.eye(3), [[0., 0., 0.]])
    manual_q = np.array([[0., 0., 0.], [.25, 0., 0.], [.5, 0., 0.]])
    if provider == "ase":
        from ase.lattice import CUB

        boundaries = CUB(BOND_EQ).get_special_points()
        return {
            "auto_boundaries": [sorted(boundaries[point]) for point in ("X", "M", "R")],
            "disjoint_end_start": [sorted(boundaries[point]) for point in ("X", "R")],
            "disjoint_distance": 0.,
            "manual_q": manual_q,
            "fallback_q": [.5, 0., .5],
        }

    def run(prefix, automatic, path):
        return _run(directory, atoms, _potential(provider), output_prefix=prefix,
                    auto_kpath=automatic, qpath_segments=path, qpath_spacing=10.)

    automatic = run("automatic", True, None)
    manual = run("manual", True, Q_QUARTERS)
    fallback = run("fallback", False, None)
    indices = np.searchsorted(automatic.q_path_dist, automatic.q_ticks)
    endpoints = {
        label.split("|")[0]: sorted(automatic.q_coords_frac[i])
        for label, i in zip(automatic.q_labels, indices)
    }
    jump_index = next((i for label, i in zip(automatic.q_labels, indices) if label == "X|R"), None)
    pair = distance = None
    if jump_index is not None:
        pair = [sorted(q) for q in automatic.q_coords_frac[jump_index:jump_index + 2]]
        distance = automatic.q_path_dist[jump_index + 1] - automatic.q_path_dist[jump_index]
    return {
        "auto_boundaries": [endpoints.get(point) for point in ("X", "M", "R")],
        "disjoint_end_start": pair,
        "disjoint_distance": distance,
        "manual_q": manual.q_coords_frac,
        "fallback_q": fallback.q_coords_frac[1],
    }


def _relax_dimer(provider, directory, mode, **overrides):
    if mode == "positions":
        lattice = np.diag([6., 6., 6.])
        pbc = (True, True, True)
    else:
        lattice = np.diag([10., 11., 12.])
        pbc = (False, False, False)
    start = [[.3, .4, .5], [.3 + BOND_START / lattice[0, 0], .4, .5]]
    atoms = _structure(provider, lattice, start, pbc)
    potential = _potential(provider)
    if provider == "ase":
        from ase.optimize import BFGS

        atoms.calc = potential
        if mode != "clamped":
            assert BFGS(atoms, logfile=None).run(fmax=1e-7, steps=100)
        return {"cell": atoms.cell.array, "bond": atoms.get_distance(0, 1)}

    result = _run(directory, atoms, potential, auto_relax=True, force_tol=1e-7,
                  relax_mode=mode, **overrides)
    primitive = result.fc_data.primitive
    return {"cell": primitive.lattice, "bond": np.linalg.norm(np.diff(primitive.cartesian_coords, axis=0))}


def full_relax(provider, directory):
    """Low-dimensional LJ chain has zero axial stress at the pair minimum."""
    atoms = _structure(provider, np.diag([1.20, 10., 11.]), [[0., .5, .5]], (True, False, False))
    potential = _potential(provider)
    if provider == "ase":
        from scipy.optimize import brentq

        atoms.calc = potential

        def axial_stress(length):
            atoms.set_cell(np.diag([length, 10., 11.]), scale_atoms=True)
            return atoms.get_stress()[0]

        root = brentq(axial_stress, 1.05, 1.25, xtol=1e-12)
        return {"cell": np.diag([root, 10., 11.]), "zero_force": True}

    result = _run(directory, atoms, potential, auto_relax=True, force_tol=1e-7,
                  relax_mode="full", max_iters=100)
    primitive = result.fc_data.primitive
    force = potential.compute(primitive)[1]
    return {"cell": primitive.lattice, "zero_force": np.max(np.abs(force)) < 1e-7}


def relax_budget(provider, directory):
    if provider == "ase":
        return {"accepted_one": True, "improved": True, "needs_more": True,
                "endpoint": _relax_dimer(provider, directory, "positions")["bond"]}

    bonds, steps = [], []
    for budget in (1, 80):
        prefix = f"budget{budget}"
        bonds.append(_relax_dimer(provider, directory, "positions", max_iters=budget,
                                 output_prefix=prefix)["bond"])
        convergence = np.loadtxt(directory / f"{prefix}_prerelax_relax_convergence.dat", ndmin=2)
        steps.append(int(convergence[:, 0].max()))
    (directory / "budget-measurements.json").write_text(json.dumps({"steps": steps, "bonds": bonds}) + "\n")
    distance_to_equilibrium = abs(bonds[0] - BOND_EQ)
    return {"accepted_one": steps[0] == 1,
            "improved": distance_to_equilibrium < abs(BOND_START - BOND_EQ),
            "needs_more": steps[1] > 1 and abs(bonds[0] - bonds[1]) > 1e-3, "endpoint": bonds[1]}


CASES = [
    ("remaining23_unfold_switch", "CalculateController.run", "disabled execution invariant", "analytic",
     "Disabled result, force evaluations, generated files", "count", 0., 0., unfold_switch),
    ("remaining23_unfold_supercells", "CalculateController.run", "ASE supercell and LJ finite differences", "ASE + analytic",
     "Independent chain motif and IFC cells, weighted longitudinal dispersion", "angstrom; THz", 1e-4, 0., separate_supercells),
    ("remaining23_unfold_auto_path", "CalculateController.run", "ASE cubic Brillouin zone", "ASE + analytic",
     "Cubic reciprocal endpoints, manual precedence, fallback", "reciprocal fractions", 1e-12, 0., auto_kpath),
    ("remaining23_unfold_relax_positions", "CalculateController.run", "ASE LJ BFGS at fixed cell", "ASE",
     "Relaxed dimer bond and original lattice", "angstrom", 2e-5, 0., partial(_relax_dimer, mode="positions")),
    ("remaining23_unfold_relax_full", "CalculateController.run", "ASE LJ axial stress root", "ASE",
     "Relaxed chain lattice under zero axial stress", "angstrom", 2e-4, 0., full_relax),
    ("remaining23_unfold_relax_clamped", "CalculateController.run", "frozen ASE dimer", "ASE",
     "Original cell and bond under clamped relaxation mode", "angstrom", 1e-12, 0., partial(_relax_dimer, mode="clamped")),
    ("remaining23_unfold_relax_budget", "CalculateController.run", "ASE LJ BFGS and iteration cap", "ASE + analytic",
     "Accepted iterations and final relaxed dimer bond", "count; angstrom", 2e-5, 0., relax_budget),
]

CASE_OPTIONS = {
    name: (("unfolding", parameter, option),)
    for name, parameter, option in (
        ("remaining23_unfold_switch", "unfold_band", "parameter"),
        ("remaining23_unfold_supercells", "unfold_supercell", "parameter"),
        ("remaining23_unfold_auto_path", "auto_kpath", "parameter"),
        ("remaining23_unfold_relax_positions", "relax_mode", "positions"),
        ("remaining23_unfold_relax_full", "relax_mode", "full"),
        ("remaining23_unfold_relax_clamped", "relax_mode", "clamped"),
        ("remaining23_unfold_relax_budget", "max_iters", "parameter"),
    )
}
CASE_PHASES = {name: "force" for name in CASE_OPTIONS}
