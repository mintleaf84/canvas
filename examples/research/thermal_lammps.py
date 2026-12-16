"""Replay Al and Cu thermal elastic trajectories using LAMMPS metal units."""

import hashlib
import itertools
import json
import sys
from pathlib import Path

import lammps
import numpy as np

from canvas import EAMPotential, Structure
from canvas.soec.thermal import ThermalSOECEngine

TEMPERATURE = 300.0
KB = 8.617333262e-5
VOIGT = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))


class Recorder(ThermalSOECEngine):
    """Record the exact samples consumed by the production estimators."""

    def _samples(self, structure):
        group = []
        self.groups.append(group)
        for md in super()._samples(structure):
            group.append((md.structure.copy(), md.velocities.copy()))
            yield md


def evaluate(lib, model, frame, velocity=None, strain=None):
    """Rotate a general row lattice to restricted triclinic form and back."""
    cell = frame.lattice
    if strain is not None:
        cell = cell @ (np.eye(3) + strain)
    box = np.linalg.cholesky(cell @ cell.T)
    rotation = np.linalg.solve(cell, box)
    x, y, z = box.diagonal()
    lib.commands_string(f"""
clear
units metal
atom_style atomic
region cell prism 0 {x} 0 {y} 0 {z} {box[1, 0]} {box[2, 0]} {box[2, 1]} units box
create_box 1 cell
mass 1 {frame.masses[0]}
pair_style eam/alloy
pair_coeff * * "{model}" {frame.elements[0]}
""")
    positions = (frame.frac_coords % 1) @ box
    speed = np.zeros_like(positions) if velocity is None else velocity @ rotation * 1000
    n = len(positions)
    count = lib.create_atoms(n, None, [1] * n, positions.ravel(), speed.ravel())
    assert count == n
    lib.commands_string("thermo_style custom step pe pxx pyy pzz pyz pxz pxy\nrun 0")
    stress = np.zeros((3, 3))
    for (i, j), name in zip(VOIGT, "pxx pyy pzz pyz pxz pxy".split()):
        stress[i, j] = stress[j, i] = -lib.get_thermo(name) * 1e-4
    rotated = rotation @ stress @ rotation.T
    return lib.get_thermo("pe"), np.array([rotated[i, j] for i, j in VOIGT])


def reweight(lib, model, group, step):
    """Differentiate normalized Boltzmann averages without a covariance routine."""
    frames = [f for f, _ in group]
    energy = np.array([evaluate(lib, model, f)[0] for f in frames])
    kt = KB * TEMPERATURE

    def mean(strain):
        data = [evaluate(lib, model, f, strain=strain) for f in frames]
        trial, sigma = map(np.array, zip(*data))
        weights = np.exp((energy - trial) / kt)
        volume = frames[0].volume * np.linalg.det(np.eye(3) + strain)
        value = np.average(sigma, axis=0, weights=weights)
        value[:3] -= (frames[0].num_atoms - 1) * kt * 160.21766208 / volume
        return value

    columns = []
    for i, j in VOIGT:
        strain = np.zeros((3, 3))
        strain[i, j] += step / 2
        strain[j, i] += step / 2
        columns.append((mean(strain) - mean(-strain)) / (2 * step))
    return np.column_stack(columns)


def regression(lib, model, groups, lattice):
    """Recover actual strains from cells and regress LAMMPS total stresses."""
    strains, stresses = [], []
    for group in groups:
        gradient = np.linalg.solve(lattice, group[0][0].lattice)
        eps = gradient - np.eye(3)
        strains.append([eps[i, j] * (1 if i == j else 2) for i, j in VOIGT])
        stresses.append(
            np.mean([evaluate(lib, model, f, v)[1] for f, v in group], axis=0)
        )
    assert np.linalg.matrix_rank(strains) == 6
    return np.linalg.lstsq(strains, stresses, rcond=None)[0].T


def check(lib, root, symbol, lattice):
    """Compare both symmetrized six-by-six tensors for a 32-atom FCC cell."""
    model = (
        Path(lammps.__file__).parent
        / "share/lammps/potentials"
        / f"{symbol}_zhou.eam.alloy"
    )
    basis = np.array([[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])
    frac = np.vstack(
        [(basis + shift) / 2 for shift in itertools.product(range(2), repeat=3)]
    )
    cell = Structure(np.eye(3) * 2 * lattice, [symbol] * len(frac), frac)
    potential = EAMPotential(model)
    for method, step in (("fluctuation", 1e-5), ("stress_strain", 0.001)):
        prefix = root / f"{symbol}_{method}"
        engine = Recorder(
            cell,
            potential,
            TEMPERATURE,
            output_prefix=str(prefix),
            thermal_method=method,
            thermal_npt_steps=0,
            thermal_nvt_steps=12,
            thermal_sample_interval=2,
            thermal_seed=617,
            discard_fraction=0.3,
            timestep_fs=1.0,
            num_points=4,
            strain_range=step,
            auto_plot=False,
            directional_analysis=False,
        )
        engine.groups = []
        actual = engine.run().stiffness_matrix
        groups = engine.groups
        assert all(len(group) == 4 for group in groups)
        if method == "fluctuation":
            raw = reweight(lib, model, groups[0], step)
        else:
            raw = regression(lib, model, groups, cell.lattice)
        ref = (raw + raw.T) / 2
        delta = float(np.max(np.abs(actual - ref)))
        report = dict(
            lammps_version=lib.version(),
            model=model.name,
            sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
            temperature_k=TEMPERATURE,
            strain=step,
            groups=len(groups),
            samples=len(groups[0]),
            canvas_gpa=actual.tolist(),
            lammps_gpa=ref.tolist(),
            max_error_gpa=delta,
            passed=delta < 1e-4,
        )
        prefix.with_suffix(".json").write_text(
            json.dumps(report, indent=2, allow_nan=False)
        )
        print(symbol, method, delta, flush=True)


if __name__ == "__main__":
    output = Path(sys.argv[1]).resolve()
    output.mkdir(exist_ok=True, parents=True)
    with lammps.lammps(cmdargs=["-log", "none", "-screen", "none"]) as library:
        for element, a in [("Al", 4.0816549), ("Cu", 3.615)]:
            check(library, output, element, a)
    for material, method in itertools.product(
        ["Al", "Cu"], ["fluctuation", "stress_strain"]
    ):
        assert json.loads((output / f"{material}_{method}.json").read_text())["passed"]
