"""Independent zero-force cases for MD initialization and neighbor lists."""

from __future__ import annotations

from functools import partial

import numpy as np

POSITIONS = [[0., 0., 0.], [1.4, .2, .3], [.1, 1.6, -.4], [1.8, .7, 1.2]]
FULL_CELL = [[3.3, 0., 0.], [.5, 3.8, 0.], [.3, .2, 4.0]]


def neighbors(provider, directory, boundary):
    """Compare ordered pair and shift sets with scalar and per-site cutoff."""
    flags = {
        "3d": (True, True, True), "xz": (True, False, True),
        "slab": (True, False, True), "open": (False, False, False),
    }[boundary]
    cell = np.array(FULL_CELL)
    if boundary == "slab":
        cell[1] = 0.
    if boundary == "open":
        cell[:] = 0.
    if provider == "ase":
        from ase import Atoms
        from ase.neighborlist import neighbor_list

        structure = Atoms("Ar4", positions=POSITIONS, cell=cell, pbc=flags)
    else:
        from canvas import Structure
        from canvas.md.neighborlist import neighbor_list

        structure = Structure(cell, ["Ar"] * 4, POSITIONS, True, pbc=flags)
    result = {}
    for label, cutoff, self_interaction in (
        ("scalar", 2.05, False), ("per_atom", [.8, .9, 1.05, 1.1], True)
    ):
        i, j, d, shift = neighbor_list("ijdS", structure, cutoff, self_interaction)
        result[label] = sorted([[int(x), int(y), *map(int, s), float(value)]
                                for x, y, s, value in zip(i, j, shift, d)])
    return result


def initialize(provider, directory, mode):
    """Use the same thermal energy and random samples on both providers."""
    temperature = 350.
    seed = 819
    if provider == "ase":
        from ase import Atoms, units
        from ase.md.velocitydistribution import (
            MaxwellBoltzmannDistribution, Stationary, ZeroRotation, force_temperature,
        )
        kbt = 8.617333262e-5 * temperature
        atoms = Atoms("Ar4", positions=POSITIONS, cell=FULL_CELL, pbc=False,
                      masses=[39.95] * 4)
        MaxwellBoltzmannDistribution(
            atoms, temperature_K=kbt / units.kB, rng=np.random.default_rng(seed),
        )
        if mode in ("center", "rotation"):
            Stationary(atoms, preserve_temperature=False)
        if mode == "rotation":
            ZeroRotation(atoms, preserve_temperature=False)
        if mode == "scale":
            force_temperature(atoms, temperature=kbt, unit="eV")
        values = atoms.get_velocities() * units.fs
    else:
        from canvas import Structure
        from canvas.md.initialization import (
            scale_to_exact_temperature, thermalize_velocities,
        )

        atoms = Structure(FULL_CELL, ["Ar"] * 4, POSITIONS, True, pbc=False)
        values = thermalize_velocities(
            atoms, temperature, zero_linear_momentum=mode in ("center", "rotation"),
            zero_angular_momentum=mode == "rotation", seed=seed,
        )
        if mode == "scale":
            values = scale_to_exact_temperature(atoms, values, temperature, com_fixed=False)
    return values


CASES = [
    (f"md.neighbor_list.{boundary}",
     "canvas.md.neighborlist.neighbor_list; NeighborList; PrimitiveNeighborList",
     "ase.neighborlist.neighbor_list", "direct", "indices, shifts, distances",
     "Å", 1e-10, 1e-9, partial(neighbors, boundary=boundary))
    for boundary in ("3d", "xz", "slab", "open")
] + [
    (f"md.initialization.{mode}", f"canvas.md.initialization.{entry}",
     f"ase.md.velocitydistribution.{reference}", "direct",
     "Cartesian velocities at matched kBT; fixed RNG", "Å/fs",
     1e-11, 5e-8, partial(initialize, mode=mode))
    for mode, entry, reference in (
        ("thermal", "thermalize_velocities", "MaxwellBoltzmannDistribution"),
        ("center", "remove_center_of_mass_drift", "Stationary"),
        ("rotation", "remove_rigid_rotation", "ZeroRotation"),
        ("scale", "scale_to_exact_temperature", "force_temperature"),
    )
]


def neighbor_cache(provider, directory):
    """Compare Verlet skin reuse and adjacency under a small displacement."""
    flags = [True, False, True]
    positions = np.array(POSITIONS)
    radii = [1.10, .9, .95, 1.2]
    if provider == "ase":
        from ase import Atoms
        from ase.neighborlist import NeighborList

        structure = Atoms("Ar4", positions=positions, cell=FULL_CELL, pbc=flags)

        def set_positions(new):
            structure.positions = new
    else:
        from canvas import Structure
        from canvas.md.neighborlist import NeighborList

        structure = Structure(FULL_CELL, ["Ar"] * 4, positions, True, pbc=flags)

        def set_positions(new):
            structure.cartesian_coords = new

    nl = NeighborList(radii, skin=.20, sorted=True, self_interaction=False, bothways=True)
    outputs = []
    for delta in (0., .10, .26):
        new = positions.copy()
        new[2, 0] += delta
        set_positions(new)
        rebuilt = nl.update(structure)
        outputs.append({"rebuilt": bool(rebuilt), "adjacency": nl.get_connectivity_matrix(
            sparse=False
        )})
    return outputs


def cutoffs(provider, directory):
    """Compare table cutoffs for a representative multispecies structure."""
    elements = ["Si", "O", "H", "C"]
    if provider == "ase":
        from ase import Atoms
        from ase.neighborlist import natural_cutoffs

        structure = Atoms(elements)
    else:
        from canvas import Structure
        from canvas.md.neighborlist import natural_cutoffs

        structure = Structure(np.eye(3), elements, np.zeros((4, 3)), True, pbc=False)
    return natural_cutoffs(structure, mult=1.15)


def unwrapped_trajectory(provider, directory, periodic):
    """Generate an independent trace with simultaneous periodic and open motion."""
    cell = np.diag([4., 5., 6.]) if periodic else np.zeros((3, 3))
    pbc = [periodic, False, periodic]
    start = np.array([[3.9, -.7, 5.6], [.1, .4, .3]])
    increment = np.array([[.33, .41, .65], [-.38, -.3, -.5]])
    continuous = start + np.arange(5)[:, None, None] * increment
    if provider == "ase":
        from ase.geometry import wrap_positions

        # Verify that the reference fixture actually crosses cell boundaries.
        if periodic:
            wrapped = np.array([wrap_positions(frame, cell, pbc=pbc)
                                for frame in continuous])
            assert np.max(abs(continuous - wrapped)) > 3.9
        return continuous
    from canvas.md.trajectory import unwrap_trajectory_coordinates

    wrapped = continuous.copy()
    if periodic:
        wrapped[:, :, pbc] %= cell.diagonal()[pbc]
    return unwrap_trajectory_coordinates(
        wrapped, np.broadcast_to(cell, (len(wrapped), 3, 3)), pbc
    )


CASES += [
    ("md.neighbor_list.skin", "canvas.md.neighborlist.NeighborList",
     "ase.neighborlist.NeighborList", "direct",
     "skin rebuild decisions and adjacency", "index", 0., 0., neighbor_cache),
    ("md.neighbor_list.cutoffs", "canvas.md.neighborlist.natural_cutoffs",
     "ase.neighborlist.natural_cutoffs", "reference data",
     "radii for Si/O/H/C", "Å", 1e-12, 0., cutoffs),
    ("md.trajectory.unwrap_xz", "canvas.md.trajectory.unwrap_trajectory_coordinates",
     "ase.geometry.wrap_positions and known continuous positions", "composite",
     "trajectory with mixed periodic and open motion", "Å", 1e-12, 1e-12,
     partial(unwrapped_trajectory, periodic=True)),
    ("md.trajectory.unwrap_open", "canvas.md.trajectory.unwrap_trajectory_coordinates",
     "ASE open boundaries and known continuous positions", "composite",
     "no-cell Cartesian trajectory remains continuous", "Å", 1e-12, 1e-12,
     partial(unwrapped_trajectory, periodic=False)),
]


def eos_pressure(provider, directory, model, bp):
    """Check the analytical cold-pressure function against -dE/dV."""
    v0, e0, b0_ev, bpp = 21.3, -4.37, .68, -.012
    volumes = v0 * np.array([.84, .97, 1., 1.04, 1.15])
    gpa_per_ev_ang3 = 160.21766208
    b0 = b0_ev * gpa_per_ev_ang3
    coefficients = [-3., 5., -12., 30.]
    if provider == "canvas":
        from canvas.eos import models

        pressure = getattr(models, f"eos_{model}_pressure")
        if model == "parabolic":
            params = [b0, v0]
        elif model == "sj":
            params = coefficients
        elif model == "bm4":
            params = [b0, bp, bpp, v0]
        else:
            params = [b0, bp, v0]
        return pressure(volumes, *params)

    from ase import eos
    from ase_zero_analysis_cases import _synthetic_energy

    exact_ase = {"bm3": eos.birchmurnaghan, "vinet": eos.vinet,
                 "murnaghan": eos.murnaghan, "poirier_tarantola": eos.pouriertarantola}

    def energy(v):
        if model == "sj":
            return np.polynomial.polynomial.polyval(v ** (-1. / 3.), coefficients)
        if model in exact_ase:
            return exact_ase[model](v, e0, b0_ev, bp, v0)
        if model == "anton_schmidt" and bp == 2.:
            return e0 + .5 * b0_ev * v0 * np.log(v / v0)**2
        return _synthetic_energy(model, v)

    def derivative(h):
        return (energy(volumes - 2*h) - 8*energy(volumes - h)
                + 8*energy(volumes + h) - energy(volumes + 2*h)) / (12*h)

    coarse = -gpa_per_ev_ang3 * derivative(.003)
    fine = -gpa_per_ev_ang3 * derivative(.0015)
    np.testing.assert_allclose(fine, coarse, atol=1e-8, rtol=1e-9)
    return fine


CASES += [
    (f"eos.pressure.{model}.{bp:g}", f"canvas.eos.models.eos_{model}_pressure",
     reference, "energy derivative", "cold pressure at five volumes", "GPa",
     2e-8, 1e-9, partial(eos_pressure, model=model, bp=bp))
    for model, bp, reference in (
        ("parabolic", 4.35, "quadratic energy"),
        ("bm3", 4.35, "ase.eos.birchmurnaghan"),
        ("bm4", 4.35, "fourth-order Eulerian-strain energy"),
        ("vinet", 4.35, "ase.eos.vinet"),
        ("murnaghan", 4.35, "ase.eos.murnaghan"),
        ("poirier_tarantola", 4.35, "ase.eos.pouriertarantola"),
        ("sj", 4.35, "inverse-cube-root polynomial"),
        ("anton_schmidt", 4.35, "integrated Anton–Schmidt energy"),
        ("anton_schmidt", 2., "analytical logarithmic limit"),
    )
]
