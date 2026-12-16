"""Small independent references for GSFE, workflow, and occupancy behaviors."""

from functools import partial
from types import SimpleNamespace

import numpy as np


CASES = []
CASE_OPTIONS = {}


def register(name, entries, reference, observation, function, *, unit="mixed",
             atol=1e-10, options=()):
    CASES.append((name, entries, reference, "analytic", observation, unit,
                  atol, 1e-9, function))
    CASE_OPTIONS[name] = options


def periodic_surface(provider, directory):
    """Compare a sheared Cartesian gradient, its discrete stencil and resampling."""
    lattice = np.array([[3., .6], [.2, 4.]])
    n, m = 7, 9

    def angles(nx, ny):
        return np.meshgrid(2*np.pi*np.arange(nx)/nx, 2*np.pi*np.arange(ny)/ny,
                           indexing="ij")

    x, y = angles(n, m)
    gamma = 1.5 * np.cos(x) + 2.1 * np.sin(2*y)
    xd, yd = angles(15, 19)
    if provider == "ase":
        outputs = {}
        for method, dx, dy in (
            ("fft_gradient", -3*np.pi*np.sin(x), 8.4*np.pi*np.cos(2*y)),
            ("finite_diff", -1.5*n*np.sin(2*np.pi/n)*np.sin(x),
             2.1*m*np.sin(4*np.pi/m)*np.cos(2*y)),
        ):
            stress = np.linalg.solve(lattice, -0.01*np.array([dx.ravel(), dy.ravel()]))
            stress = stress.reshape(2, n, m)
            magnitude = np.hypot(*stress)
            outputs[method] = [*stress, magnitude, magnitude.max()]
        return {"stress": outputs, "shape": [7, 9],
                "fine": 1.5*np.cos(xd) + 2.1*np.sin(2*yd)}
    from canvas.gsfe.stress import (
        compute_shear_stress_field, fft_interpolate_2d, spacing_to_grid_size,
    )

    return {"stress": {name: compute_shear_stress_field(gamma, lattice, name)
                       for name in ("fft_gradient", "finite_diff")},
            "shape": spacing_to_grid_size(lattice, .47),
            "fine": fft_interpolate_2d(gamma, 15, 19)}


def slip_string(provider, directory):
    """A separable periodic surface has a straight minimum-energy path."""
    u, v = np.meshgrid(np.arange(11)/11, np.arange(9)/9, indexing="ij")
    grid = 1-np.cos(2*np.pi*u) + 5*(1-np.cos(2*np.pi*v))
    basis = np.diag([2., 3.])
    if provider == "ase":
        x = np.linspace(0, 1, 21)
        uv = np.column_stack([x, np.zeros_like(x)])
        return {"u": uv, "cartesian": uv @ basis,
                "energy": 1-np.cos(2*np.pi*x)}
    from canvas.gsfe.mep import GSFEMEPSolver

    solver = GSFEMEPSolver(grid, basis)
    uv, cartesian, energy = solver.find_mep_string((0., 0.), (1., 0.), 21)
    assert solver.converged
    return {"u": uv, "cartesian": cartesian, "energy": energy}


def layer_selectors(provider, directory):
    """Recover the same mobile atoms with indices, species, and Cartesian ranges."""
    from ase_geometry_cases import structure

    cell = np.diag([8., 8., 20.])
    xyz = np.array([[1., 1., 3.], [2., 2., 3.2], [5., 1., 7.], [6., 2., 7.2]])
    atoms = structure(provider, cell, (True, True, False), xyz @ np.linalg.inv(cell),
                      ["Ar", "Ar", "Ne", "Ne"])
    if provider == "ase":
        xyz = atoms.get_positions()
        masks = {
            "automatic": xyz[:, 2] > 5.,
            "select_atoms": np.arange(len(atoms)) >= 2,
            "select_species": np.asarray(atoms.get_chemical_symbols()) == "Ne",
            "select_x_range": xyz[:, 0] >= 5.,
            "select_z_range": xyz[:, 2] >= 7.,
        }
        return {"partitions": {name: [np.flatnonzero(mask), np.flatnonzero(~mask)]
                               for name, mask in masks.items()},
                "wrapped_mean": .98}
    from canvas.gsfe.layers import LayerAnalyzer, circular_mean_fractional
    from canvas.gsfe.schema import resolve_gsfe_params

    analyzer = LayerAnalyzer(atoms, z_gap_threshold=2.)
    tests = {"select_atoms": "3-4", "select_species": "Ne",
             "select_x_range": "4.5, 7.", "select_z_range": "6.5, 8."}
    result = {"automatic": analyzer.resolve_slide_mask()}
    for name, value in tests.items():
        params = resolve_gsfe_params({"layer_mode": "manual", name: value})
        result[name] = analyzer.resolve_slide_mask(layer_mode="manual", params=params)
    return {"partitions": result, "wrapped_mean": circular_mean_fractional([.95, .01])}


def occupancy_rows(provider, directory):
    """Deleting a vacancy retains order, coordinates, masks and per-site arrays."""
    from ase import Atoms
    from ase.constraints import FixCartesian

    xyz = np.array([[1., 2., 3.], [2., 2., 2.], [3., 2., 1.]])
    cell = np.diag([6., 7., 8.])
    free = np.array([[False, True, False], [True, True, True], [True, False, True]])
    identifiers = np.array([13, 2, 41])
    velocity = xyz * .2
    pbc = (True, False, True)
    if provider == "ase":
        atoms = Atoms("ArXNe", positions=xyz, cell=cell, pbc=pbc)
        atoms.set_array("ids", identifiers)
        atoms.set_velocities(velocity)
        atoms.set_constraint([FixCartesian(0, mask=~free[0]),
                              FixCartesian(2, mask=~free[2])])
        rows = atoms[[0, 2]]
        masks = np.ones((2, 3), dtype=bool)
        for fixed in rows.constraints:
            masks[fixed.index] = ~fixed.mask
        return {"symbols": rows.get_chemical_symbols(), "pbc": rows.pbc,
                "xyz": rows.positions, "free": masks, "ids": rows.arrays["ids"],
                "velocity": rows.get_velocities()}
    from canvas.core.structure import Structure
    from canvas.mc.occupancy import physical_atoms

    atoms = Structure(cell, xyz, ["Ar", "Vac", "Ne"], selective_mask=free,
                      pbc=pbc, coords_are_cartesian=True, backend="native")
    atoms.add_site_property("ids", identifiers)
    atoms.velocities = velocity
    rows = physical_atoms(atoms)
    return {"symbols": rows.elements, "pbc": rows.pbc,
            "xyz": rows.cartesian_coords, "free": rows.selective_mask,
            "ids": rows.site_properties["ids"], "velocity": rows.velocities}


def committee_statistics(provider, directory):
    """Check vector variance, species-separated nearest distances and upper means."""
    data = np.array([[[2., -1., 0.], [1., 1., 1.]],
                     [[0., 1., 0.], [1., 1., 1.]],
                     [[1., 0., 3.], [1., 1., 1.]]])
    pool = [("Si", {"a": 1.}), ("Si", {"a": 1., "b": 0.}),
            ("Si", {"b": 4.}), ("O", {"a": .5})]
    query = [("Si", {"a": 1.2, "b": .1}), ("C", {"a": .2}), ("O", {"a": .5})]
    if provider == "ase":
        return {"uncertainty": np.sqrt([10/3, 0.]),
                "coverage": [np.sqrt(.05/1.05), 1., 0.],
                "unique": 3, "upper_mean": 4.5}
    from canvas.active_learning.engine import force_disagreement
    from canvas.active_learning.local_coverage import EnvironmentBank, top_k_mean

    bank = EnvironmentBank(pool)
    return {"uncertainty": force_disagreement(data), "coverage": bank.nearest(query),
            "unique": len(list(bank.environments)),
            "upper_mean": top_k_mean(np.array([-1., 4., 2., 5.]), 2)}


register("closure.gsfe-spectral-stress",
         "canvas.gsfe.stress.spacing_to_grid_size/fft_interpolate_2d/compute_shear_stress_field",
         "closed-form Fourier and centered-stencil derivatives",
         "interpolation and negative Cartesian gradient in a nonorthogonal basis",
         periodic_surface)
register("closure.gsfe-string", "canvas.gsfe.mep.GSFEMEPSolver",
         "separable periodic sinusoidal surface", "fixed endpoints and barrier",
         slip_string, atol=2e-7)
register("closure.gsfe-selectors", "canvas.gsfe.layers.LayerAnalyzer/circular_mean_fractional",
         "ASE Cartesian and species masks; sine/cos midpoint",
         "exact atom groups and a periodic mean across the unit-cell boundary",
         layer_selectors, options=tuple(("gsfe", name, "parameter") for name in
             ("select_atoms", "select_species", "select_x_range", "select_z_range")))
register("closure.mc-occupancy", "canvas.mc.occupancy.physical_atoms",
         "ase.Atoms slicing with ase.constraints.FixCartesian",
         "vacancy deletion preserves physical site identities and state", occupancy_rows)
register("closure.committee-statistics",
         "canvas.active_learning.engine.force_disagreement, "
         "canvas.active_learning.local_coverage.top_k_mean/EnvironmentBank",
         "closed-form variance and species-filtered Euclidean distances",
         "committee disagreement, duplicate environments and top-k statistic",
         committee_statistics)


def workflow_edits(provider, directory):
    """Exercise species, atom identity, constraint, and affine geometry editing."""
    from ase_geometry_cases import structure

    lattice = np.array([[5., 0., 0.], [.4, 6., 0.], [0., 0., 7.]])
    scaled = np.array([[.1, .2, .3], [.2, .3, .4], [.4, .5, .6]])
    atoms = structure(provider, lattice, (True, True, False), scaled,
                      ["Ar", "Ne", "Ar"])
    strain = np.array([[.1, .03, 0.], [.03, -.05, 0.], [0., 0., .04]])
    translation = [.25, -.3, .1]
    if provider == "ase":
        displaced = atoms.copy()
        displaced.set_cell(lattice @ (np.eye(3) + strain), scale_atoms=True)
        displaced.translate(translation)
        keep = [0, 2]
        deleted = atoms[keep]
        modified = atoms.copy()
        modified.symbols[1] = "He"
        free = np.ones((3, 3), dtype=bool)
        free[1, [0, 2]] = False
        return {"cell": displaced.cell.array, "translated": displaced.positions,
                "kept": keep, "deleted": deleted.positions, "free": free,
                "species": modified.get_chemical_symbols(), "rejected": [True]*3}
    from canvas.workflow.transforms import transform, validate_transform

    def edit(operation, source, **params):
        return transform(operation, {"structure": source}, params)

    deformed = edit("apply_strain", atoms, strain_tensor=strain)["structure"]
    displaced = edit("translate", deformed, translation=translation)["structure"]
    deleted = edit("remove_atoms", atoms, select_species="Ne")
    modified = edit("replace_species", atoms, select_atoms="2", element="He")
    locked = edit("set_constraints", atoms, select_atoms="2", free_axes="y")
    rejected = []
    for operation, params in (
        ("remove_atoms", {}),
        ("make_supercell", {"supercell_matrix": [2, 0, 1]}),
        ("translate", {"translation": [1, 0]}),
    ):
        try:
            validate_transform(operation, params)
        except ValueError:
            rejected.append(True)
        else:
            rejected.append(False)
    assert np.allclose(atoms.frac_coords, scaled)
    return {"cell": displaced.lattice, "translated": displaced.cartesian_coords,
            "kept": deleted["atom_mapping"]["parent_indices"],
            "deleted": deleted["structure"].cartesian_coords,
            "free": locked["structure"].selective_mask,
            "species": modified["structure"].elements, "rejected": rejected}


def workflow_candidates(provider, directory):
    """Compare reduced compositions and ranking of versioned candidate records."""
    from ase_geometry_cases import structure

    cell = np.diag([8., 8., 8.])
    coords = np.array([[0., 0., 0.], [.28, 0., 0.], [.55, 0., 0.]])
    initial = structure(provider, cell, (False, False, False), coords, ["Ar", "Ne", "Ne"])
    if provider == "ase":
        from collections import Counter

        counts = sorted(Counter(initial.get_chemical_symbols()).items())
        # An unrelaxed result and a high-force result are explicitly excluded.
        return {"composition": counts, "selected": ["lower"], "rank": 1,
                "energy": -2., "preexisting_geometry_hashed": True,
                "modified_geometry_hash": True, "metric_replaced": True,
                "input_unchanged": True, "excluded": ["force_threshold"],
                "failure": ["execution_failed"], "invalid_limit": True}
    from canvas.workflow.candidates import (
        candidate_record, composition_key, filter_candidates, geometry_digest,
        records_envelope, relaxed_candidate, validate_filter,
    )

    initial.info["energy"] = 99.
    def candidate(name, energy, fmax):
        stage = initial.copy()
        stage.info["workflow_candidate_id"] = name
        final = SimpleNamespace(final_energy=energy, final_enthalpy=energy,
                               final_fmax=fmax, final_stress_residual=0.,
                               converged=True, termination_reason="done")
        return relaxed_candidate(final, stage, {"potential_type": "lj"})

    low = candidate("lower", -6., .02)
    high = candidate("high-force", -9., .3)
    records = records_envelope([
        candidate_record(high, index=0),
        candidate_record(low, index=1),
        candidate_record(None, index=2, status="failed", candidate_id="failed"),
    ])
    result = filter_candidates(records, {"max_force_ev_per_angstrom": .1})
    selected = result["selected_records"]["records"][0]
    by_id = {row["candidate_id"]: row for row in result["records"]["records"]}
    moved = initial.copy()
    moved.cartesian_coords += [0.1, 0., 0.]
    try:
        validate_filter({"max_candidates": 0})
    except ValueError:
        invalid_limit = True
    else:
        invalid_limit = False
    return {"composition": composition_key(initial),
            "selected": [selected["candidate_id"]],
            "rank": selected["rank"], "energy": low["metrics"]["energy_per_atom_ev"],
            "preexisting_geometry_hashed": geometry_digest(initial) == low["geometry_sha256"],
            "modified_geometry_hash": geometry_digest(moved) != low["geometry_sha256"],
            "metric_replaced": low["structure"].info["energy"] == -6.,
            "input_unchanged": initial.info["energy"] == 99.,
            "excluded": by_id["high-force"]["selection_reasons"],
            "failure": by_id["failed"]["selection_reasons"], "invalid_limit": invalid_limit}


register("closure.workflow-edits", "canvas.workflow.transforms.validate_transform/transform",
         "ase.Atoms.set_cell, translate, slicing and species writes",
         "atom order, strained geometry, constraints and parameter rejection",
         workflow_edits)
register("closure.workflow-candidates",
         "canvas.workflow.candidates.geometry_digest/composition_key/relaxed_candidate/"
         "validate_filter/candidate_record/records_envelope/filter_candidates",
         "ASE chemical symbols and explicit record acceptance rules",
         "geometry identity, acceptance policy, order and immutable input records",
         workflow_candidates)


def vacancy_events(provider, directory):
    """A declared placeholder is never evaluated as a physical LJ atom."""
    from ase_geometry_cases import structure

    cell = np.diag([15., 16., 17.])
    positions = np.array([[0., 0., 0.], [1.1, 0., 0.], [2.4, 0., 0.]])
    epsilon, sigma, cutoff = .1, 1., 3.
    flags = (False, False, False)
    if provider == "ase":
        from ase.calculators.lj import LennardJones

        atoms = structure(provider, cell, flags, positions[[0, 2]] @ np.linalg.inv(cell),
                          ["Ar", "Ar"])
        def energy(indices):
            atoms.set_positions(positions[indices])
            atoms.calc = LennardJones(epsilon=epsilon, sigma=sigma, rc=cutoff)
            return atoms.get_potential_energy()

        initial = energy([0, 2])
        outputs = {}
        for token in ("Vac", "He"):
            outputs[token] = {
                "initial": initial, "indices": [[0, 1], [2, 1]],
                "occupants": ["Ar", token],
                "delta": [energy([1, 2])-initial, energy([0, 1])-initial],
                "hops": [[1.1, 0., 0.], [-1.3, 0., 0.]],
                "moved_elements": [token, "Ar", "Ar"], "msd": 1.1**2/2,
            }
        return outputs

    from canvas.mc.kmc import KMCEvent, KMCEngine
    from canvas.potentials.lennard_jones import LennardJonesPotential

    outputs = {}
    for token in ("Vac", "He"):
        atoms = structure(provider, cell, flags, positions @ np.linalg.inv(cell),
                          ["Ar", token, "Ar"])
        potential = LennardJonesPotential(epsilon=epsilon, sigma=sigma, cutoff=cutoff)
        engine = KMCEngine(atoms, potential, params={"vacancy_element": token,
                             "neighbor_cutoff": 1.5, "random_seed": 13})
        events = sorted(engine._build_event_catalog(), key=lambda event: event.site_from)
        assert len(events) == 2 and all(isinstance(event, KMCEvent) for event in events)
        engine._execute_selected_event(events[0])
        outputs[token] = {
            "initial": engine.initial_energy,
            "indices": [[event.site_from, event.site_to] for event in events],
            "occupants": [events[0].elem_from, events[0].elem_to],
            "delta": [event.delta_e for event in events],
            "hops": [event.hop_vector for event in events],
            "moved_elements": engine.current_structure.elements,
            "msd": engine._compute_current_msd(),
        }
    return outputs


def gsfe_plot_styles(provider, directory):
    """Check the actual scalar artist, occupied tile extent and contour levels."""
    from unittest.mock import patch

    import matplotlib.axes
    from ase_geometry_cases import structure

    cell = np.diag([5., 5., 15.])
    atoms = structure(provider, cell, (True, True, False),
                      [[.1, .1, .2], [.1, .1, .29]], ["Ar", "Ar"])
    settings = [("viridis", 3, True, [2, 1]), ("plasma", 4, False, [1, 2])]
    if provider == "ase":
        return [{"map": color, "contours": count if enabled else 0,
                 "extent": (cell.diagonal()[:2]*tile - .5).tolist(), "pdf": True}
                for color, count, enabled, tile in settings]
    from canvas.gsfe.engine import GSFEngine
    from canvas.potentials.lennard_jones import LennardJonesPotential

    contour = matplotlib.axes.Axes.contour
    mesh = matplotlib.axes.Axes.pcolormesh
    outputs = []
    for index, (color, count, enabled, tile) in enumerate(settings):
        seen = {"contours": 0}

        def watch_contour(axis, *args, **kwargs):
            if kwargs.get("zorder") == 2:
                seen["contours"] = len(kwargs["levels"])
            return contour(axis, *args, **kwargs)

        def watch_mesh(axis, *args, **kwargs):
            if kwargs.get("shading") == "gouraud":
                seen["map"] = kwargs["cmap"]
                seen["extent"] = [float(np.ptp(values)) for values in args[:2]]
            return mesh(axis, *args, **kwargs)

        prefix = f"style{index}"
        engine = GSFEngine(atoms, LennardJonesPotential(epsilon=.08, sigma=1.,
                           cutoff=3.), {"grid_mesh": [3, 3], "relax_mode": "rigid",
                           "calibrate_aa": False, "z_gap_threshold": .5,
                           "output_prefix": prefix, "resume_calc": False,
                           "export_ground_state": False, "color_map": color,
                           "plot_tile": tile, "show_contour": enabled,
                           "interp_spacing": .5,
                           "contour_levels": count})
        with patch.object(matplotlib.axes.Axes, "contour", watch_contour), \
                patch.object(matplotlib.axes.Axes, "pcolormesh", watch_mesh):
            engine.run()
        seen["pdf"] = engine.pdf_file.read_bytes().startswith(b"%PDF")
        outputs.append(seen)
    return outputs


def dataset_labels(provider, directory):
    """Import an external ExtXYZ label and protect immutable evaluation splits."""
    import json
    from hashlib import sha256

    def write_frame(path, distance, extra, force_key="REF_forces"):
        header = (
            'Lattice="10 0 0 0 10 0 0 0 10" pbc="T F T" '
            f'Properties=species:S:1:pos:R:3:{force_key}:R:3 {extra}'
        )
        path.write_text(f"2\n{header}\nAr 0 0 0 1 0 0\nAr {distance} 0 0 -1 0 0\n")

    selection = directory / "selection"
    selection.mkdir()
    candidates = selection / "candidates.extxyz"
    write_frame(candidates, 2.1, "candidate_id=fixture")
    digest = sha256(candidates.read_bytes()).hexdigest()
    (selection / "selection.json").write_text(json.dumps({
        "schema_version": 1, "candidates_sha256": digest,
        "selected": [{"candidate_id": "fixture"}],
    }))
    labels = directory / "labels.extxyz"
    write_frame(labels, 2.1, 'candidate_id=fixture REF_energy=-1.23 '
                'REF_stress="1 0 0 0 -2 0 0 0 3"')
    provenance = directory / "provenance.json"
    provenance.write_text(json.dumps({
        "reference_method": {"source": "explicit test force and stress"},
        "units": {"energy": "eV", "forces": "eV/Angstrom", "stress": "eV/Angstrom^3"},
        "stress_convention": "tensile_positive_cauchy",
        "calculations": {"fixture": {"electronic_converged": True, "evidence": "fixture"}},
    }))
    splits = [directory / f"{name}_original.extxyz"
              for name in ("train", "validation", "test")]
    for idx, path in enumerate(splits):
        write_frame(path, 3.0+idx, "REF_energy=0")
    if provider == "ase":
        from ase.io import read

        atoms = read(labels, format="extxyz")
        return {"xyz": atoms.positions, "pbc": atoms.pbc, "forces": atoms.arrays["REF_forces"],
                "energy": atoms.info["REF_energy"], "stress": np.diag([1., -2., 3.]),
                "frames": {"train": 2, "validation": 1, "test": 1},
                "element": "Ar", "idempotent": True, "tamper_detected": True}
    from canvas.active_learning.energy_calibration import calibration_element
    from canvas.active_learning.labeling import (
        ReferenceFrame, import_labels, read_reference, verify_dataset,
    )

    dataset = directory / "dataset"
    manifest_path = import_labels(selection, labels, provenance, *splits, dataset)
    identical = manifest_path == import_labels(selection, labels, provenance, *splits, dataset)
    data = verify_dataset(dataset)
    train = read_reference(dataset / "train.extxyz")
    validation = read_reference(dataset / "validation.extxyz")
    assert isinstance(train[-1], ReferenceFrame)
    label = train[-1]
    with (dataset / "train.extxyz").open("a") as stream:
        stream.write("\n")
    try:
        verify_dataset(dataset)
    except ValueError as error:
        tamper_detected = "checksum" in str(error)
    else:
        tamper_detected = False
    return {"xyz": label.structure.cartesian_coords, "pbc": label.structure.pbc,
            "forces": label.forces, "energy": label.energy, "stress": label.stress,
            "frames": data["frame_counts"], "element": calibration_element(train, validation),
            "idempotent": identical, "tamper_detected": tamper_detected}


register("closure.dataset-import",
         "canvas.active_learning.labeling.ReferenceFrame/structure_from_frame/"
         "verify_dataset/import_labels, canvas.active_learning.energy_calibration."
         "calibration_element",
         "ASE ExtXYZ reader plus exact label and split identities",
         "reference geometry and observables, immutable split and checksum rejection",
         dataset_labels)


def training_head(provider, directory):
    """Resolve two exported foundation heads and their independent E0 values."""
    import ast

    if provider == "ase":
        return {"foundations": {"low": {10: -.2, 18: -.3},
                                "high": {10: -.5, 18: -.7}},
                "cutoff": [3.8, 3.8], "invalid": [True, True]}
    import torch
    from canvas.train.engine import TrainEngine
    from ase_train_or_elastic_followup_cases import _fixture, _params

    source, validation = _fixture(directory)
    path = directory / "fixture-foundation.model"
    model = torch.nn.Module()
    model.atomic_numbers = torch.tensor([18, 10])
    model.heads = ["low", "high"]
    model.r_max = torch.tensor(3.8, dtype=torch.float64)
    model.atomic_energies_fn = torch.nn.Module()
    model.atomic_energies_fn.atomic_energies = torch.tensor(
        [[-.3, -.2], [-.7, -.5]], dtype=torch.float64,
    )
    torch.save(model, path)
    settings = dict(_params(directory, source), valid_file=validation,
                    potential_path=path, reference_energies="foundation")
    outputs = {}
    cutoffs = []
    for requested in model.heads:
        run = TrainEngine(dict(settings, foundation_head=requested))
        head, energies, cutoff = run._foundation_settings(["Ne", "Ar"])
        outputs[head] = ast.literal_eval(energies)
        cutoffs.append(cutoff)
    invalid = []
    for requested in (None, "unknown"):
        try:
            TrainEngine(dict(settings, foundation_head=requested))._foundation_settings(["Ar"])
        except ValueError:
            invalid.append(True)
        else:
            invalid.append(False)
    return {"foundations": outputs, "cutoff": cutoffs, "invalid": invalid}


def training_amsgrad(provider, directory):
    """Pass CANVAS launch options through MACE and exercise two optimizers."""
    gradients = [3., .01]
    lr, beta1, beta2, epsilon = .03, .8, .999, 1e-8
    if provider == "ase":
        outputs = {}
        for enable in (False, True):
            first = second = largest = 0.
            parameter = 1.
            for step, grad in enumerate(gradients, start=1):
                first = beta1*first + (1-beta1)*grad
                second = beta2*second + (1-beta2)*grad**2
                largest = max(largest, second)
                effective = largest if enable else second
                mean = first / (1-beta1**step)
                root = np.sqrt(effective / (1-beta2**step))
                parameter -= lr * mean / (root + epsilon)
            outputs[str(enable)] = {"parameter": parameter, "stored_max": enable}
        outputs["omitted"] = outputs["True"]
        return outputs

    import torch
    import sys
    from unittest.mock import patch

    from mace.tools.scripts_utils import get_optimizer
    from ase_train_or_elastic_followup_cases import LaunchCaptured, _fixture, _params

    source, validation = _fixture(directory)
    outputs = {}
    for enable in (False, True, None):
        label = str(enable) if enable is not None else "omitted"
        settings = dict(_params(directory / str(enable), source),
                        valid_file=validation, optimizer="adam")
        if enable is not None:
            settings["amsgrad"] = enable
        from canvas.train.engine import TrainEngine

        command = []
        def capture(arguments, **kwargs):
            command.extend(arguments)
            raise LaunchCaptured()

        with patch("canvas.train.engine.subprocess.Popen", side_effect=capture):
            try:
                TrainEngine(settings).run()
            except LaunchCaptured:
                pass
        with patch.object(sys, "argv", [command[0], *command[3:]]), \
                patch("mace.cli.run_train.run") as launch:
            exec(compile(command[2], "<CANVAS MACE bootstrap>", "exec"), {})
        args = launch.call_args.args[0]
        parameter = torch.nn.Parameter(torch.tensor(1., dtype=torch.float64))
        optimizer = get_optimizer(args, {
            "params": [parameter], "amsgrad": args.amsgrad,
            "lr": lr, "betas": (beta1, beta2), "eps": epsilon,
        })
        for grad in gradients:
            parameter.grad = torch.tensor(grad, dtype=torch.float64)
            optimizer.step()
        outputs[label] = {
            "parameter": parameter.item(),
            "stored_max": "max_exp_avg_sq" in optimizer.state[parameter],
        }
    return outputs


register("closure.train-head", "canvas.train.engine.TrainEngine",
         "known head- and element-indexed energies in a serialized torch module",
         "head selection, element-order mapping and invalid-name rejection",
         training_head, options=(("train", "foundation_head", "parameter"),))
register("closure.train-amsgrad", "canvas.train.engine.TrainEngine",
         "independent Adam and AMSGrad recurrence",
         "CANVAS launch and two actual MACE optimizer update steps",
         training_amsgrad, options=(("train", "amsgrad", "parameter"),))


def crystor_energy_window(provider, directory):
    """Energy window changes groups while RDF ordering preserves geometry."""
    from ase_geometry_cases import structure

    lattice = np.diag([9., 9., 9.])
    points = [[.1, .1, .1], [.24, .1, .1]]
    if provider == "ase":
        atoms = structure(provider, lattice, (False, False, False), points, ["Ar", "Ar"])
        distance = atoms.get_distance(0, 1)
        return {"distances": [distance]*3, "wide": [2], "narrow": [1, 1],
                "wide_energies": [-.2], "narrow_energies": [-.2, -.196]}
    from canvas.crystor.engine import CrystorEngine

    first = structure(provider, lattice, (False, False, False), points, ["Ar", "Ar"])
    outputs = {"distances": [np.linalg.norm(np.diff(first.cartesian_coords, axis=0))]
               * 3}
    for key, window, similarity in (("wide", .01, .99), ("narrow", .001, .01)):
        settings = {"target_formula": "Ar2", "lattice_dim": "0D", "relax_atoms": False,
                    "energy_tol": window, "similarity_tol": similarity,
                    "output_directory": str(directory / key)}
        engine = CrystorEngine(settings)
        a, b = first.copy(), first.copy()
        b.cartesian_coords = b.cartesian_coords + [.5, .1, -.3]
        a.info["energy_per_atom"] = -.2
        b.info["energy_per_atom"] = -.196
        assert engine.deduplicator.similarity_tol == similarity
        ranked = engine.deduplicator.deduplicate([b, a])
        outputs[key] = [row.info["hit_count"] for row in ranked]
        outputs[f"{key}_energies"] = [row.info["energy_per_atom"] for row in ranked]
    return outputs


def crystor_retry_budget(provider, directory):
    """An exhausted geometry comparison is queued and rerun at the budget."""
    if provider == "ase":
        return {"provisional": 2, "outcomes": ["equivalent"], "unique": 1,
                "requested_budget": [None, 4_000_000]}
    from unittest.mock import patch

    from ase_geometry_cases import structure
    from canvas.crystor.engine import CrystorEngine
    from canvas.crystor.fingerprint import MappingSearchLimitError, same_structure

    engine = CrystorEngine({"target_formula": "Ar2", "lattice_dim": "0D",
                            "relax_atoms": False, "mapping_retry_budget": 4_000_000,
                            "output_directory": str(directory)})
    first = structure(provider, np.eye(3)*9, (False, False, False),
                      [[0., 0., 0.], [.2, 0., 0.]], ["Ar", "Ar"])
    second = first.copy()
    second.cartesian_coords = second.cartesian_coords + [1., .4, -.8]
    requested = []

    def compare(a, b, **kwargs):
        requested.append(kwargs.get("max_search"))
        if not kwargs:
            raise MappingSearchLimitError("fixture: first budget exhausted")
        return same_structure(a, b, **kwargs)

    matcher = engine.deduplicator
    with patch("canvas.crystor.dedup.same_structure", side_effect=compare):
        provisional = matcher.deduplicate([first, second])
        outcomes = matcher._retry_finalists(provisional[:1],
                                            engine.params["mapping_retry_budget"])
        unique = matcher.deduplicate([first, second])
    return {"provisional": len(provisional),
            "outcomes": [row["outcome"] for row in outcomes],
            "unique": len(unique), "requested_budget": requested}


register("closure.crystor-energy-window", "canvas.crystor.engine.CrystorEngine",
         "ASE pair distance and explicit energy-window comparison",
         "known occupancy histogram and cluster membership under two tolerances",
         crystor_energy_window, options=(("crystor", "energy_tol", "parameter"),))
register("closure.crystor-retry-budget", "canvas.crystor.dedup.PolymorphDeduplicator",
         "explicit exhausted-call and exact translated-molecule fixture",
         "retry budget, provisional distinct list and verified geometrical merge",
         crystor_retry_budget, options=(("crystor", "mapping_retry_budget", "parameter"),))


def active_learning_contract(provider, directory, *, module, tests):
    """Run existing deterministic analytic integration scenarios against the wheel."""
    import importlib.util
    from pathlib import Path
    import unittest

    if provider == "ase":
        return {"contracts_satisfied": len(tests)}
    test_path = Path(__file__).resolve().parents[1] / "src" / "tests" / f"{module}.py"
    spec = importlib.util.spec_from_file_location(module, test_path)
    target = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(target)
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromNames(tests, target)
    with (directory / "integration.log").open("w") as stream:
        result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    if not result.wasSuccessful() or result.skipped:
        raise AssertionError((result.errors, result.failures, result.skipped))
    return {"contracts_satisfied": result.testsRun}


for name, entry, module, tests in (
    ("selection", "canvas.active_learning.engine.ActiveLearningEngine",
     "test_active_learning",
     ("ActiveLearningTests.test_offline_cli_selection_and_export",
      "ActiveLearningTests.test_reproducibility_and_minimum_distance_guard")),
    ("feedback", "canvas.active_learning.feedback.measure_feedback/"
     "read_feedback_anchors/refresh_feedback", "test_active_learning_feedback",
     ("FeedbackTests.test_observed_error_prioritizes_nearby_unlabeled_audit",
      "FeedbackTests.test_refresh_deduplicates_and_retires_corrected_frames")),
    ("calibration", "canvas.active_learning.calibration.calibrate_disagreement",
     "test_active_learning_feedback",
     ("FeedbackTests.test_calibration_reports_sparse_bins_and_guards_independent_labels",
      "FeedbackTests.test_threshold_suggestion_controls_cumulative_low_disagreement_risk")),
    ("campaign", "canvas.active_learning.campaign.run_campaign",
     "test_active_learning_campaign",
     ("CampaignTests.test_archive_runs_two_rounds_and_verifies_artifacts_on_resume",
      "CampaignTests.test_external_labels_wait_and_resume_same_selection")),
    ("committee", "canvas.active_learning.training.train_committee",
     "test_active_learning_round",
     ("RoundTests.test_interrupted_training_resume_accept_and_reject",
      "RoundTests.test_calibrated_training_resume_checks_both_model_files")),
    ("exploration", "canvas.active_learning.exploration.explore",
     "test_active_learning_round",
     ("RoundTests.test_online_md_stops_at_trigger_and_records_step",)),
):
    register(f"closure.active-{name}", entry, "explicit fixture outcomes",
             "orchestration contract with deterministic substitute model predictions",
             partial(active_learning_contract, module=module, tests=tests))


def energy_offset_export(provider, directory):
    """Calibrate a single-element offset and reload the changed TorchScript model."""
    from hashlib import sha256

    if provider == "ase":
        return {"offset_per_atom": .5, "original": 2., "exported": 2.5,
                "unchanged_forces": True, "hash_covers_artifact": True}
    from unittest.mock import patch
    import torch
    from canvas.active_learning.energy_calibration import calibrate_member
    from canvas.active_learning.labeling import ReferenceFrame
    from canvas.core.structure import Structure

    class AtomicOffset(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("atomic_numbers", torch.tensor([18]))
            self.atomic_energies_fn = torch.nn.Module()
            self.atomic_energies_fn.register_buffer(
                "atomic_energies", torch.tensor([[2.]], dtype=torch.float64),
            )

        def forward(self, population):
            return population * self.atomic_energies_fn.atomic_energies.sum()

    source = directory / "source.model"
    torch.jit.save(torch.jit.script(AtomicOffset()), str(source))
    model_sha = sha256(source.read_bytes()).hexdigest()
    atoms = Structure(np.eye(3)*9., ["Ar", "Ar"], [[0., 0., 0.], [.2, 0., 0.]])
    training = [ReferenceFrame(atoms, 5., np.zeros((2, 3)))]
    validation = [ReferenceFrame(atoms, -12., np.ones((2, 3)))]

    class FixtureModel:
        def __init__(self, path):
            self.model = torch.jit.load(str(path))

        def compute(self, frame):
            energy = self.model(torch.tensor(frame.num_atoms)).item()
            return energy, np.zeros((frame.num_atoms, 3)), np.zeros((3, 3))

    with patch("canvas.active_learning.energy_calibration._load_model",
               side_effect=lambda path, **opts: FixtureModel(path)):
        output = calibrate_member(
            {"model_path": str(source), "sha256": model_sha},
            training, validation, "Ar", {"dtype": "float64"},
        )
    from pathlib import Path

    target = Path(output["model_path"])
    predict = lambda path: FixtureModel(path).compute(atoms)[0]/2.
    calibration = output["energy_calibration"]
    return {"offset_per_atom": calibration["shift_ev_per_atom"],
            "original": predict(source), "exported": predict(target),
            "unchanged_forces": calibration["max_force_delta_ev_per_angstrom"] == 0.,
            "hash_covers_artifact": output["sha256"] == sha256(target.read_bytes()).hexdigest()}


register("closure.energy-offset-export",
         "canvas.active_learning.energy_calibration.calibrate_member",
         "known per-atom shift; verification using actual TorchScript reload",
         "offset determined by training only and exported with unchanged derivatives",
         energy_offset_export)


def crystor_similarity_order(provider, directory):
    """Check that the RDF threshold prioritizes comparisons without vetoing geometry."""
    if provider == "ase":
        return {"visits": [[1, 2], [2]], "matches": [[1, 2], [1, 2]]}
    from unittest.mock import patch

    from ase_geometry_cases import structure
    from canvas.crystor.dedup import PolymorphCluster
    from canvas.crystor.engine import CrystorEngine

    fingerprints = ([.6, .8], [.9, np.sqrt(.19)], [1., 0.])
    crystal = [structure(provider, np.eye(3)*8, (False, False, False),
                         [[.1, .2, .3], [.1+length/8., .2, .3]], ["Ar", "Ar"])
               for length in (1.2, 2.0, 2.0)]
    outputs = {"visits": [], "matches": []}
    for threshold in (.5, .8):
        trials = [row.copy() for row in crystal]
        for index, item in enumerate(trials):
            item.info.update(trial_id=index+1, energy_per_atom=index*.001)
        search = CrystorEngine({"target_formula": "Ar2", "lattice_dim": "0D",
                                "relax_atoms": False, "similarity_tol": threshold,
                                "output_directory": str(directory)})
        visited = []

        matches = PolymorphCluster.matches

        def trace(cluster, candidate, *args, **kwargs):
            if candidate.info["trial_id"] == 3:
                visited.append(cluster.exemplar.info["trial_id"])
            return matches(cluster, candidate, *args, **kwargs)

        def fingerprint(atoms):
            return np.asarray(fingerprints[atoms.info["trial_id"]-1])

        with patch.object(PolymorphCluster, "matches", trace), \
                patch("canvas.crystor.dedup.compute_rdf_fingerprint", side_effect=fingerprint):
            ranked = search.deduplicator.deduplicate(trials)
        outputs["visits"].append(visited)
        outputs["matches"].append([row.info["hit_count"] for row in ranked])
    return outputs


register("closure.crystor-similarity-order", "canvas.crystor.engine.CrystorEngine",
         "closed-form RDF cosine ranking; real pair geometry for final decisions",
         "comparison order changes without altering the two accepted basins",
         crystor_similarity_order, options=(("crystor", "similarity_tol", "parameter"),))
