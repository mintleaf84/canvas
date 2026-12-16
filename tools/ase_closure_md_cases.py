"""Independent checks for outstanding MD symbols and plot settings."""

from functools import partial

import numpy as np

from ase_potential_cases import begin, metric
from ase_zero_analysis_cases import _structure_frames


def neighbor_factory(provider, directory):
    """Compare the updated factory result to ASE for pairs and image shifts."""
    from ase_md_utility_cases import FULL_CELL, POSITIONS

    flags = (True, False, True)
    if provider == "ase":
        from ase import Atoms
        from ase.neighborlist import NeighborList

        atoms = Atoms("Ar4", positions=POSITIONS, cell=FULL_CELL, pbc=flags)
        neighbors = NeighborList([1.025] * 4, skin=0., self_interaction=False, bothways=True)
        neighbors.update(atoms)
    else:
        from canvas import Structure
        from canvas.md.neighborlist import build_neighbor_list

        atoms = Structure(FULL_CELL, ["Ar"] * 4, POSITIONS, True, pbc=flags)
        neighbors = build_neighbor_list(atoms, cutoffs=2.05, skin=0.)
    return [
        sorted((int(atom), *map(int, shift)) for atom, shift in zip(*neighbors.get_neighbors(i)))
        for i in range(4)
    ]


def barostat_geometry(provider, directory):
    """Compare the affine exponential and integral at a singular strain rate."""
    from scipy.spatial.transform import Rotation

    rotation = Rotation.from_rotvec([.37, -.19, .22]).as_matrix()
    cell = np.diag([4., 5., 6.]) @ rotation
    rate = rotation.T @ np.diag([.12, -.08, 0.]) @ rotation
    dt = .31
    modes = ("isotropic", "anisotropic", "flexible")
    if provider == "ase":
        from scipy.linalg import expm
        from ase.stress import voigt_6_to_full_3x3_stress

        axes = np.eye(6)
        axes[3:] /= np.sqrt(2)
        bases = [
            np.eye(3)[None] / np.sqrt(3),
            np.einsum("aj,ak->ajk", rotation, rotation),
            [voigt_6_to_full_3x3_stress(axes[i]) for i in (0, 1, 2, 5, 4, 3)],
        ]
        # The upper-right block of this exponential is integral_0^1 exp(s*A) ds.
        block = np.zeros((6, 6))
        block[:3, :3] = rate * dt
        block[:3, 3:] = np.eye(3)
        solution = expm(block)
        affine = solution[:3, :3], solution[:3, 3:]
    else:
        from canvas.md.barostat import affine_matrices, strain_basis

        bases = [strain_basis(cell, mode) for mode in modes]
        affine = affine_matrices(rate, dt)
    return {"bases": dict(zip(modes, bases)), "propagators": affine}


def copy_structure(provider, directory):
    """Compare periodic flags, fields and independence of copied geometry."""
    xyz, cell, elements = _structure_frames()
    velocity = np.arange(12).reshape(4, 3) * .001
    flags = (True, False, True)
    if provider == "ase":
        from ase import Atoms

        source = Atoms(elements, positions=xyz[0], cell=cell, pbc=True)
        source.set_array("charge_hint", np.arange(4.))
        source.set_array("velocity_ang_fs", velocity)
        result = source.copy()
        result.pbc = flags
        read_fields = lambda atoms: (
            atoms.get_chemical_symbols(), atoms.cell.array.copy(), atoms.positions.copy(),
            atoms.pbc.copy(), atoms.arrays["charge_hint"].copy(),
            atoms.arrays["velocity_ang_fs"].copy(),
        )
        result.positions[0] += .5
        result.arrays["charge_hint"][0] = 99.
        result.arrays["velocity_ang_fs"][0] = 7.
    else:
        from canvas import Structure
        from canvas.md.base import copy_md_structure

        source = Structure(cell, elements, xyz[0], True, pbc=True)
        source.add_site_property("charge_hint", np.arange(4.))
        source.velocities = velocity.copy()
        result = copy_md_structure(source, pbc=flags)
        read_fields = lambda atoms: (
            atoms.elements, atoms.lattice.copy(), atoms.cartesian_coords.copy(),
            atoms.pbc, atoms.site_properties["charge_hint"].copy(),
            atoms.velocities.copy(),
        )
        positions = result.cartesian_coords
        positions[0] += .5
        result.cartesian_coords = positions
        result.site_properties["charge_hint"][0] = 99.
        result.velocities[0] = 7.
    return {"original": read_fields(source), "copy": read_fields(result)}


def integrator_state(provider, directory):
    """Compare observer timing and full thermodynamic snapshots to ASE Verlet."""
    dt = .45
    atoms, calc = begin(provider, directory, "3d", timestep_fs=dt, observe_every=2)
    snapshots = []
    if provider == "ase":
        from ase import units
        from ase.md.verlet import VelocityVerlet

        dynamics = VelocityVerlet(atoms, dt * units.fs)

        def snapshot():
            stress = atoms.get_stress(voigt=False) / units.GPa
            pressure = -atoms.get_stress(voigt=False, include_ideal_gas=True) / units.GPa
            potential, kinetic = atoms.get_potential_energy(), atoms.get_kinetic_energy()
            snapshots.append({
                "step": dynamics.nsteps, "time_fs": dynamics.get_time() / units.fs,
                "positions": atoms.positions.copy(), "velocities": atoms.get_velocities() * units.fs,
                "forces": atoms.get_forces(), "cell": atoms.cell.array.copy(),
                "potential_energy": potential, "kinetic_energy": kinetic,
                "temperature_k": atoms.get_temperature(), "pressure_gpa": np.trace(pressure) / 3,
                "stress_gpa": stress, "conserved_energy": potential + kinetic,
                "pressure_tensor_gpa": pressure,
            })
    else:
        from canvas.md.base import BaseIntegrator, MDState
        from canvas.md.nve import VelocityVerlet

        dynamics = VelocityVerlet(atoms, calc, dt, fix_com=False)
        assert isinstance(dynamics, BaseIntegrator)

        def snapshot(integrator):
            state = integrator.get_state()
            assert isinstance(state, MDState)
            snapshots.append(dict(vars(state)))
    try:
        dynamics.attach(snapshot, interval=2)
        dynamics.run(2)
        dynamics.run(2)
        return snapshots
    finally:
        metric(directory, calc)


def periodic_cross_pair(provider, directory):
    """Compare vectors as well as distances with a noncontiguous periodic mask."""
    xyz, cell, _ = _structure_frames()
    flags = (True, False, True)
    left, right = [0, 1], [0, 2]
    a, b = xyz[0, left], xyz[1, right]
    if provider == "ase":
        from ase.geometry import find_mic

        vector, distance = find_mic((b[None] - a[:, None]).reshape(-1, 3), cell, flags)
        vector, distance = vector.reshape(2, 2, 3), distance.reshape(2, 2)
        distance[0, 0] = np.inf
    else:
        from canvas.md.dynamics import pair_distances_cross

        vector, distance = pair_distances_cross(a, b, cell, left, right, flags)
    finite = np.isfinite(distance)
    return {"vectors": vector, "valid_distances": distance[finite], "included": finite}


def extxyz_continuation(provider, directory, reordered=False):
    """Read retained continuation frames independently with ASE."""
    from ase import Atoms
    from ase.io import read, write

    xyz, cell, elements = _structure_frames()
    paths = [directory / name for name in ("start.extxyz", "continue.extxyz", "merged.extxyz")]
    for path, indices in zip(paths, ([0, 1], [1, 2, 3])):
        samples = []
        for i in indices:
            atoms = Atoms(elements, xyz[i], cell=cell, pbc=(True, False, True))
            atoms.info["Frame"] = 2 * i + 13
            atoms.set_array("id", np.arange(1, 5))
            samples.append(atoms)
        write(path, samples)
        if reordered and path == paths[1]:
            # ASE writes species first. Reorder the continuation records and let
            # its independent reader interpret the declared property layout.
            lines = path.read_text().splitlines()
            for start in range(0, len(lines), len(elements) + 2):
                lines[start + 1] = lines[start + 1].replace(
                    "Properties=species:S:1:pos:R:3:id:I:1",
                    "Properties=pos:R:3:id:I:1:species:S:1",
                )
                for j in range(start + 2, start + 2 + len(elements)):
                    symbol, *row = lines[j].split()
                    lines[j] = " ".join([*row, symbol])
            path.write_text("\n".join(lines) + "\n")

    if provider == "ase":
        retained = read(paths[0], index=":") + read(paths[1], index="1:")
    else:
        from canvas import concat_extxyz_files

        concat_extxyz_files(paths[:2], paths[2])
        retained = read(paths[2], index=":")
    return {
        "positions": [atoms.positions for atoms in retained],
        "symbols": [atoms.get_chemical_symbols() for atoms in retained],
        "cells": [atoms.cell.array for atoms in retained],
        "pbc": [atoms.pbc for atoms in retained],
        "ids": [atoms.arrays["id"] for atoms in retained],
        "frame": [atoms.info["Frame"] for atoms in retained],
    }


def trajectory_readers(provider, directory):
    """Use an ASE-generated XDATCAR and literal RDF and velocity fixtures."""
    from ase import Atoms
    from ase.io import read, write

    xyz, cell, elements = _structure_frames()
    # VASP XDATCAR requires a consistent grouped element ordering.
    xdatcar = directory / "XDATCAR"
    images = [Atoms(elements, frame, cell=cell, pbc=True) for frame in xyz]
    write(xdatcar, images, format="vasp-xdatcar")
    pcdat = directory / "PCDAT"
    pcdat.write_text("".join("header\n" for _ in range(6)) + "4 bins\n2.0 unit\n.8 increment\n"
                     + "\n" * 3 + "0\n1.2\n.4\n.7\n")
    velocities = directory / "VELOCITIES"
    velocities.write_text("1 1 .3 -.2 .6\n1 2 -.5 2.0 0.0\n2 1 .6 .1 -.4\n2 2 2.3 .8 -.9\n")
    if provider == "ase":
        selected = read(xdatcar, index=":3", format="vasp-xdatcar")
        xdat = ([atoms.positions for atoms in selected], [atoms.cell.array for atoms in selected],
                selected[0].get_chemical_symbols(), [1, 2, 3])
        rdf = {"distance_a": [0., .4, .8, 1.2], "rdf": [0., 1.2, .4, .7]}
        speed = [[[.0003, -.0002, .0006], [-.0005, .002, 0.]],
                 [[.0006, .0001, -.0004], [.0023, .0008, -.0009]]]
    else:
        from canvas import read_pcdat, read_xdatcar
        from canvas.md.trajectory import read_indexed_velocities

        xdat = read_xdatcar(xdatcar, end_frame=3)
        rdf = read_pcdat(pcdat)
        speed = read_indexed_velocities(velocities, frames=2, atoms=2)
    return {"xdatcar": xdat, "pcdat": rdf, "velocity_ang_fs": speed}


def filled_md_curves(provider, directory):
    """Inspect the saved artist and confirm the fill has the plotted vertices."""
    options = (False, True)
    if provider == "ase":
        return {
            "line": [[.3, .8, .55]] * 4,
            "fills": [0, 0, 1, 1],
            "vertices_match": [False, False, True, True],
        }

    from matplotlib.collections import PolyCollection
    from canvas.io.plot_config import load_plot_config
    from canvas.md.plotter import MDPlotter
    from canvas.md.result import MDResult
    from canvas.md.schema import resolve_md_params
    from ase_schema_plot_cases import observe_saved_figures

    times = np.arange(3.) * 10
    energy = np.array([.3, .8, .55])
    cells = np.repeat((8 * np.eye(3))[None], len(times), axis=0)
    result = MDResult("nve", times, energy, energy, 300. * np.ones(3), np.zeros(3),
                      np.full(3, 512.), energy, np.zeros((3, 1, 3)), cells, ["Ar"])
    config = load_plot_config({"figure_dpi": 55}, launch_dir=directory, home=directory)
    plotter = MDPlotter(result, config)

    def observe(figure):
        axes = figure.axes[0]
        line = axes.lines[0]
        layers = [collection for collection in axes.collections if isinstance(collection, PolyCollection)]
        vertices = layers[0].get_paths()[0].vertices if layers else np.empty((0, 2))
        plotted = np.column_stack((line.get_xdata(), line.get_ydata()))
        matches = bool(len(layers)) and all(np.any(np.isclose(vertices, point).all(axis=1)) for point in plotted)
        return line.get_ydata(), len(layers), matches

    seen = []
    for enabled in options:
        with observe_saved_figures(observe, seen):
            manifest = plotter.plot_all(
                directory / f"fill-{enabled}", resolve_md_params({"fill_areas": enabled}),
                properties=["conserved_energy"],
            )
            selected = MDPlotter(result, config.with_overrides({"fill_areas": enabled}))
            selected.plot_analysis(
                "pcdat", {"distance_a": times, "rdf": energy},
                directory / f"rdf-fill-{enabled}",
            )
        assert "conserved_energy" in manifest["saved"]
    line, fills, matches = zip(*seen)
    return {"line": line, "fills": fills, "vertices_match": matches}


CASES = [
    ("md.closure.neighbor_factory", "canvas.md.neighborlist.build_neighbor_list",
     "ase.neighborlist.NeighborList", "ASE", "factory neighbors and shifts", "indices",
     0., 0., neighbor_factory),
    ("md.closure.barostat_geometry", "canvas.md.barostat.strain_basis; affine_matrices",
     "ASE Voigt stress tensors and block-matrix exponential", "ASE+analytic",
     "all strain bases and exponential and integral with zero eigenvalue", "dimensionless",
     1e-12, 1e-11, barostat_geometry),
    ("md.closure.copy_structure", "canvas.md.base.copy_md_structure",
     "ASE Atoms.copy", "ASE", "periodic axes and independent coordinate/property/velocity copies",
     "Å; Å/fs", 1e-12, 1e-11, copy_structure),
    ("md.closure.integrator_state", "canvas.md.base.BaseIntegrator; MDState",
     "ase.md.verlet.VelocityVerlet", "ASE",
     "observer schedule and copied kinematic and stress snapshots", "Å; Å/fs; fs; eV; K; GPa",
     2e-7, 5e-7, integrator_state),
    ("md.closure.cross_pair", "canvas.md.dynamics.pair_distances_cross",
     "ase.geometry.find_mic", "ASE", "signed cross-frame vectors and self-pair exclusion", "Å",
     1e-12, 1e-11, periodic_cross_pair),
    ("md.closure.extxyz_continuation", "canvas.md.trajectory.concat_extxyz_files",
     "ASE ExtXYZ writer and frame slicing with ASE reader", "ASE",
     "continuation frames, metadata and species in standard and reordered layouts", "Å; atom IDs",
     1e-10, 1e-10, partial(extxyz_continuation, reordered=True)),
    ("md.closure.trajectory_readers", "canvas.md.trajectory.read_xdatcar; read_pcdat; read_indexed_velocities",
     "ASE VASP I/O and literal RDF and velocity records", "ASE+analytic",
     "XDATCAR Cartesian geometry and IDs, RDF conversion, velocity order and units", "Å; Å/fs",
     1e-11, 1e-11, trajectory_readers),
    ("md.closure.fill_areas", "canvas.md.plotter.MDPlotter.plot_all",
     "expected line points and under-curve polygon vertices", "analytic",
     "resolved off/on switching of saved fill artist", "artist counts and eV",
     0., 0., filled_md_curves),
]

CASE_OPTIONS = {"md.closure.fill_areas": (("md", "fill_areas", "parameter"),)}


def coordination_integral(provider, directory):
    """Use exact shell volumes for a piecewise-constant partial RDF."""
    centers = np.array([.25, .75, 1.25, 1.75])
    rdf = np.array([0., .4, .2, 1.1])
    rho = .05
    if provider == "ase":
        # The shell volume differences for edges 0, 1/2, 1, 3/2, 2
        # are 4*pi/3 times 1/8, 7/8, 19/8, 37/8.
        return 4 * np.pi / 3 * rho * np.array([0., .35, .825, 5.9125])

    from canvas import compute_coordination_number

    return compute_coordination_number(centers, rdf, rho)


def diffusion_export(provider, directory):
    """Exercise the public analyzer alias using an independent ASE MSD."""
    from ase_zero_analysis_cases import _random_walk, _transport

    if provider == "ase":
        return _transport(provider, directory, "msd")

    from canvas import DiffusionAnalyzer

    xyz, _, dt = _random_walk()
    analyzer = DiffusionAnalyzer(xyz, ["Ar"] * xyz.shape[1], 9 * np.eye(3), timestep_fs=dt)
    return analyzer.calculate_msd("Ar", return_components=True)


CASES.extend([
    ("md.closure.coordination_integral", "canvas.md.structural.compute_coordination_number",
     "analytical spherical shell integrals", "analytic", "cumulative coordination from partial RDF",
     "neighbors/atom", 1e-12, 1e-11, coordination_integral),
    ("md.closure.diffusion_export", "canvas.DiffusionAnalyzer",
     "ase.md.analysis.DiffusionCoefficient", "ASE", "public analyzer alias and Cartesian MSD",
     "ps; Å²", 1e-12, 1e-10, diffusion_export),
])


def md_rows(module, *names, public=True):
    """Generate precise inventory keys from the public aliases and definitions."""
    owner = f"canvas.md.{module}"
    return [
        row for name in names for row in (
            [(f"canvas.{name}", "public export", owner)] if public else []
        ) + [(f"{owner}.{name}", "module-level API candidate", owner)]
    ]


CASE_ROWS = {
    "md.closure.neighbor_factory": md_rows("neighborlist", "build_neighbor_list", public=False),
    "md.closure.barostat_geometry": md_rows("barostat", "strain_basis", "affine_matrices", public=False),
    "md.closure.copy_structure": md_rows("base", "copy_md_structure", public=False),
    "md.closure.integrator_state": md_rows("base", "BaseIntegrator", "MDState", public=False),
    "md.closure.cross_pair": md_rows("dynamics", "pair_distances_cross", public=False),
    "md.closure.extxyz_continuation": md_rows("trajectory", "concat_extxyz_files"),
    "md.closure.trajectory_readers": (
        md_rows("trajectory", "read_xdatcar", "read_pcdat")
        + md_rows("trajectory", "read_indexed_velocities", public=False)
    ),
    "md.closure.coordination_integral": md_rows("structural", "compute_coordination_number"),
    "md.closure.diffusion_export": [("canvas.DiffusionAnalyzer", "public export", "canvas.md.analysis")],
}

EXISTING_CASE_ROWS = {
    "schema_md_geometry_dispatch": md_rows("analysis", "evaluate_analysis", public=False),
    "md.analysis.van_hove_series": md_rows("dynamics", "compute_distinct_van_hove"),
    "md-self-isf": md_rows("dynamics", "compute_intermediate_scattering"),
    "md.analysis.collective_scattering": md_rows("dynamics", "compute_dynamic_structure_factor"),
    "md.analysis.four_point_susceptibility": md_rows("dynamics", "compute_four_point_susceptibility"),
    "md-contact-residence": md_rows("dynamics", "compute_residence_correlation"),
    "md-dynamic-coordination": md_rows("dynamics", "compute_dynamic_coordination"),
    "md.analysis.hydrogen_bond_survival": md_rows("dynamics", "compute_hydrogen_bond_dynamics"),
    "md.analysis.bond_order": md_rows("ordering", "compute_steinhardt", "compute_crystallinity"),
    "md.analysis.trajectory_quality": md_rows("profiles", "trajectory_quality"),
    "md.analysis.local_motion": md_rows("profiles", "local_fluctuations", public=False),
    "md-rdf-3d": md_rows("structural", "compute_rdf"),
    "md-bond-angle": md_rows("structural", "compute_bond_angle_distribution"),
    "md-rdf-blocks": md_rows("structural", "compute_time_resolved_rdf"),
    "md-rdf-2d": md_rows("structural", "compute_rdf_2d"),
    "md.analysis.thermo.nvt": md_rows("thermo", "compute_heat_capacity_cv"),
    "md.analysis.thermo.npt": md_rows(
        "thermo", "compute_heat_capacity_cp", "compute_isothermal_compressibility",
        "compute_thermal_expansion_coefficient",
    ),
    "schema_md_export_geometry": md_rows("trajectory", "export_trajectory", public=False),
    "md-msd": md_rows("transport", "compute_msd"),
    "md-diffusion": md_rows("transport", "fit_diffusion_coefficient"),
    "md-self-van-hove": md_rows("transport", "compute_self_van_hove"),
    "md-non-gaussian": md_rows("transport", "compute_non_gaussian_parameter"),
    "md-vdos": md_rows("transport", "compute_vacf_vdos"),
    "md-vacf": md_rows("transport", "compute_vacf", public=False),
    "md.analysis.ionic_conductivity": md_rows("transport", "compute_ionic_conductivity"),
    "md.analysis.ion_hopping": md_rows("transport", "compute_ion_hopping"),
}
