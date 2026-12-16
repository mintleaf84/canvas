"""Independent checks of the internal unfolding workflow and mode helpers."""

import json
from types import SimpleNamespace

import numpy as np

from ase_physics_cases import _structure
from ase_remaining23_flow_cases import (
    BOND_EQ,
    DELTA,
    EPSILON,
    Q_QUARTERS,
    _potential,
)
from ase_schema_lattice_cases import THZ


def disabled_switch(provider, directory):
    """Check task and option aliases, defaults, and unrelated task dispatch."""
    scenarios = {
        "default": ("unfolding", {}, False),
        "enabled": ("unfolding", {"unfold_band": True}, False),
        "disabled": ("unfolding", {"unfold_band": False}, True),
        "unfold_alias": ("unfold", {"unfold": False}, True),
        "phonon_unfold_alias": ("phonon_unfold", {"unfolding": False}, True),
        "phonon_unfolding_alias": (
            "phonon_unfolding", {"enable_unfolding": False}, True
        ),
        "ebs_alias": ("ebs", {"unfold_band": False}, True),
        "ignored_by_other_task": ("phonon", {"unfold_band": "invalid"}, False),
    }
    inputs = {key: (task, params) for key, (task, params, _) in scenarios.items()}
    (directory / "input.json").write_text(json.dumps(inputs, indent=2) + "\n")
    if provider == "ase":
        return {key: expected for key, (_, _, expected) in scenarios.items()}

    from canvas.unfolding.workflow import unfolding_disabled

    return {
        key: unfolding_disabled(task, params)
        for key, (task, params, _) in scenarios.items()
    }


def workflow_helper(provider, directory):
    """Compare direct execution with the analytic nearest-neighbor LJ chain."""
    lattice = np.diag([BOND_EQ, 10., 11.])
    fractional = [[0., .5, .5]]
    atoms = _structure(provider, lattice, fractional, (True, False, False))
    params = {
        "unfold_supercell": [2, 1, 1], "ifc_supercell": [3, 1, 1],
        "qpath_segments": Q_QUARTERS, "auto_kpath": False, "auto_relax": False,
        "displacement_symmetry": False, "finite_disp": DELTA, "asr_type": "simple",
        "calculate_dos": False, "verify": False, "output_prefix": "direct",
    }
    (directory / "input.json").write_text(json.dumps({
        "lattice": lattice.tolist(), "fractional": fractional,
        "species": ["Ar"], "pbc": [True, False, False], "params": params,
    }, indent=2) + "\n")
    if provider == "ase":
        spring = 72 * EPSILON / BOND_EQ**2
        q_x = np.array([0., .25, .5])
        return {
            "skip_without_potential": True, "skip_output_count": 0,
            "atom_counts": [1, 2, 6], "host_unchanged": True,
            "q_x": q_x,
            "longitudinal": 2 * THZ * np.sqrt(spring / atoms.get_masses()[0])
            * np.sin(np.pi * q_x),
        }

    from canvas.unfolding.workflow import run_unfolding

    skipped = run_unfolding(atoms, None, {**params, "unfold_band": False})
    skip_count = len(list(directory.glob("direct*")))
    potential = _potential(provider)
    result = run_unfolding(atoms, potential, params)
    (directory / "metrics.json").write_text(json.dumps({
        "force_evaluations": potential.calls,
    }) + "\n")
    np.savez(directory / "mode_spectrum.npz", freqs=result.freqs, weights=result.weights)
    # Select the longitudinal branch by its frequency and unfolding weight.
    longitudinal = np.max(np.where(result.weights > .01, result.freqs, -np.inf), axis=1)
    return {
        "skip_without_potential": skipped is None,
        "skip_output_count": skip_count,
        "atom_counts": [
            result.reference_primitive.num_atoms,
            result.unfolding_supercell.num_atoms,
            result.fc_data.supercell.num_atoms,
        ],
        "host_unchanged": (
            atoms.num_atoms == 1
            and np.array_equal(atoms.lattice, lattice)
            and np.array_equal(atoms.frac_coords, fractional)
        ),
        "q_x": result.q_coords_frac[:, 0], "longitudinal": longitudinal,
    }


def optional_mode_helper(provider, directory):
    """Check path expansion, mode order and velocity output against diagonal IFCs."""
    k_points = np.array([[.1, 0., 0.], [.2, 0., 0.]])
    inverse = np.array([1, 0, 1])
    mode_indices = np.array([[2, 0, 1], [1, 2, 0], [0, 1, 2]])
    q_dist = np.array([0., .1, .2])
    q_path = k_points[inverse]
    intercepts = np.array([1., 4., 9.])
    slopes = np.array([[1., 2., 3.], [-.5, .2, 1.], [.5, -.3, -.1]])

    def spectrum(q_cart):
        return THZ * np.sqrt(intercepts + q_cart @ slopes)

    if provider == "ase":
        # Independently differentiate each sorted analytic mode at each path point.
        delta = 1e-5 * np.eye(3)
        velocity = np.array([
            ((spectrum(point + delta) - spectrum(point - delta)).T / 2e-5)[order]
            * (.1 * 2 * np.pi)
            for point, order in zip(q_path, mode_indices)
        ])
        return {
            "inactive_result_unchanged": True, "inactive_files": [],
            "files": ["modes_phonon_unfolded_velocity.dat"],
            "velocity": velocity, "unique": np.ones((3, 3), dtype=bool),
            "table": np.column_stack((q_dist, q_path, velocity.reshape(3, 9),
                                      np.ones((3, 3)))),
        }

    from canvas.unfolding.modal import save_optional_modes

    disabled = {
        "calculate_velocity": False, "calculate_adp": False, "animate_band": None,
    }
    engine = SimpleNamespace(params=disabled, output_prefix="modes")
    untouched = SimpleNamespace()
    frequencies = spectrum(k_points)
    vectors = np.tile(np.eye(3, dtype=complex), (2, 1, 1))
    save_optional_modes(
        engine, untouched, k_points, frequencies, vectors, inverse, mode_indices,
    )
    inactive_files = sorted(path.name for path in directory.glob("modes*"))
    engine.params = {**disabled, "calculate_velocity": True, "degen_tol": 1e-6}
    engine.solver = SimpleNamespace(
        gamma_only=False,
        periodic_solver=SimpleNamespace(
            d_dynamical_matrix_dq=lambda _: np.array([np.diag(row) for row in slopes]),
        ),
        mapper=SimpleNamespace(lattice_shifts_cart=np.zeros((1, 3))),
    )
    result = SimpleNamespace(
        dynamic_supercell=SimpleNamespace(reciprocal_lattice=np.eye(3)),
        q_path_dist=q_dist, q_coords_frac=q_path,
    )
    save_optional_modes(
        engine, result, k_points, frequencies, vectors, inverse, mode_indices,
    )
    return {
        "inactive_result_unchanged": not vars(untouched),
        "inactive_files": inactive_files,
        "files": sorted(path.name for path in directory.glob("modes*")),
        "velocity": result.velocities, "unique": result.velocity_unique,
        "table": np.loadtxt(directory / "modes_phonon_unfolded_velocity.dat"),
    }


CASES = (
    ("unfold-helper-disabled", "canvas.unfolding.workflow.unfolding_disabled",
     "Explicit task and option truth table", "independent reference",
     "Dispatch booleans for defaults, switches and aliases", "bool",
     0., 0., disabled_switch),
    ("unfold-helper-run", "canvas.unfolding.workflow.run_unfolding",
     "ASE Atoms and analytic nearest-neighbor LJ chain", "independent reference",
     "Skip, supercell sizes, input geometry and projected longitudinal band",
     "THz",
     3e-6, 1e-7, workflow_helper),
    ("unfold-helper-optional-modes", "canvas.unfolding.modal.save_optional_modes",
     "Centered differences of known diagonal eigenvalues", "independent reference",
     "Mode permutation, folded q reuse, exported velocities and inactive products",
     "km/s", 3e-6, 1e-7, optional_mode_helper),
)
CASE_PHASES = {"unfold-helper-run": "force"}
CASE_ROWS = {
    case_id: [(entry, "module-level API candidate", entry.rsplit(".", 1)[0])]
    for case_id, entry, *_ in CASES
}
