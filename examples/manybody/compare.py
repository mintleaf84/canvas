"""Compare native SW and Tersoff with LAMMPS on identical Cartesian geometries."""

import hashlib
import json
from pathlib import Path
import sys

import lammps
import numpy as np

from canvas import Structure
from canvas.potentials import get_potential

# LAMMPS metal nktv2p for configurational pressure in bar.
BAR_PER_EV_A3 = 1602176.5


def reference(lib, path, cell, coeff=None):
    """Extract Cartesian forces and the tension-positive configurational stress."""
    lattice = cell.lattice
    assert np.allclose(np.triu(lattice, 1), 0)
    species = sorted(set(cell.elements))
    types = [species.index(e) + 1 for e in cell.elements]
    if coeff is None:
        coeff = f'"{path}" {" ".join(species)}'
    boundary = " ".join("p" if flag else "f" for flag in cell.pbc)
    x, y, z = np.diag(lattice)
    lib.commands_string(f"""
clear
units metal
boundary {boundary}
atom_style atomic
box tilt large
region box prism 0 {x} 0 {y} 0 {z} {lattice[1, 0]} {lattice[2, 0]} {lattice[2, 1]} units box
create_box {len(species)} box
mass * 1.0
pair_style {path.suffix[1:]}
pair_coeff * * {coeff}
""")
    assert (
        lib.create_atoms(cell.num_atoms, None, types, cell.cartesian_coords.ravel())
        == cell.num_atoms
    )
    lib.commands_string("thermo_style custom step pe pxx pyy pzz pxy pxz pyz\nrun 0")
    assert lib.get_natoms() == cell.num_atoms
    ids = lib.numpy.extract_atom("id")[: cell.num_atoms]
    forces = lib.numpy.extract_atom("f")[: cell.num_atoms][np.argsort(ids)].copy()
    pressure = np.array(
        [lib.get_thermo("p" + ij) for ij in "xx yy zz xy xz yz".split()]
    )
    stress = -pressure[[[0, 3, 4], [3, 1, 5], [4, 5, 2]]] / BAR_PER_EV_A3
    return lib.get_thermo("pe"), forces, stress if any(cell.pbc) else None


def cases():
    """Exercise physical images, angular distortions, ordered triples and cutoffs."""
    for name, symbols, a in [
        ("Si.sw", ["Si", "Si"], 5.431),
        ("Si.tersoff", ["Si", "Si"], 5.431),
        ("SiC.tersoff", ["C", "C"], 3.567),
        ("SiC.tersoff", ["Si", "C"], 4.36),
        ("GaN.sw", ["Ga", "N"], 4.50),
        ("GaN.tersoff", ["Ga", "N"], 4.50),
        ("SiC_1990.tersoff", ["Si", "C"], 4.36),
        ("SiC_Erhart-Albe.tersoff", ["Si", "C"], 4.36),
        ("CdTe.sw", ["Cd", "Te"], 6.48),
        ("Ge.tersoff", ["Ge", "Ge"], 5.658),
    ]:
        primitive = np.linalg.cholesky(a * a * (np.eye(3) + 1) / 4)
        if name.startswith("Si."):
            yield (
                name,
                "diamond",
                Structure(primitive, symbols, [[0.1] * 3, [0.35] * 3]),
            )
        cell = primitive @ np.array(
            [[1.03, 0, 0], [0.033, 0.97, 0], [-0.021, 0.016, 1.02]]
        )
        yield (
            name,
            "strained",
            Structure(cell, symbols, [[0.1] * 3, [0.37, 0.342, 0.354]]),
        )
    mixed = np.array(
        [[5.0, 5.0, 5.0], [7.1, 5.3, 5.0], [4.0, 6.71, 5.27], [4.0, 4.0, 6.51]]
    )
    for name, species in [
        ("SiC.tersoff", ["Si", "C", "Si", "C"]),
        ("GaN.sw", ["Ga", "N", "Ga", "N"]),
        ("GaN.tersoff", ["Ga", "N", "Ga", "N"]),
        ("BNC.tersoff", ["C", "B", "N", "C"]),
    ]:
        yield name, "mixed", Structure(np.eye(3) * 12, species, mixed / 12)
    xyz = np.array(
        [[5.0, 5.0, 5.0], [7.91, 5.3, 5.0], [4.0, 7.05, 5.27], [4.0, 4.0, 7.55]]
    )
    for name in ["Si.sw", "Si.tersoff"]:
        yield (
            name,
            "cluster",
            Structure(np.eye(3) * 12, ["Si"] * 4, xyz / 12, pbc=(False,) * 3),
        )
        yield (
            name,
            "wire",
            Structure(
                np.diag([5.3, 12, 12]),
                ["Si"] * 2,
                [[0.11, 0.4, 0.5], [0.55, 0.435, 0.53]],
                pbc=(True, False, False),
            ),
        )
    yield (
        "BNC.tersoff",
        "sheet",
        Structure(
            [[2.52, 0, 0], [1.26, 2.18, 0], [0, 0, 18]],
            ["B", "N"],
            [[0.05, 0.05, 0.50], [0.39, 0.37, 0.504]],
            pbc=(True, True, False),
        ),
    )


def derivatives(potential, cell, forces, stress):
    """Check one displacement and one mixed homogeneous strain per configuration."""
    h = 1.0e-5
    vector = np.array([0.24, -0.77, 0.53])
    strain = np.array([[0.13, 0.28, -0.2], [0.28, -0.23, 0.3], [-0.2, 0.3, 0.42]])

    def energy(step, deform):
        lattice = cell.lattice.copy()
        coords = cell.frac_coords.copy()
        if deform:
            lattice = lattice @ (np.eye(3) + step * strain)
        else:
            coords[0] += step * vector @ np.linalg.inv(lattice)
        other = Structure(lattice, cell.elements, coords, pbc=cell.pbc)
        return potential.compute(other, False, False)[0]

    diff = (energy(h, False) - energy(-h, False)) / (2 * h)
    errors = dict(force=abs(diff + forces[0] @ vector))
    if stress is not None:
        diff = (energy(h, True) - energy(-h, True)) / (2 * h * cell.volume)
        errors["stress"] = abs(diff - np.sum(stress * strain))
    return errors


def main(models, output):
    rows = []
    with lammps.lammps(cmdargs=["-log", "none", "-screen", "none"]) as lib:
        for name, kind, cell in cases():
            path = models / name
            native = get_potential(path.suffix[1:], model_path=path)
            energy, force, stress = native.compute(cell)
            ref, rf, rs = reference(lib, path, cell)
            errors = [
                abs(energy - ref) / cell.num_atoms,
                np.max(abs(force - rf)),
                0.0 if rs is None else np.max(abs(stress - rs)),
            ]
            fd = derivatives(native, cell, force, stress)
            sites, virials = native.atomic_energy_virial(cell)
            np.testing.assert_allclose(sites.sum(), energy, atol=1.0e-11)
            np.testing.assert_allclose(force.sum(axis=0), 0, atol=1.0e-11)
            if stress is not None:
                np.testing.assert_allclose(
                    -virials.sum(axis=0) / cell.volume, stress, atol=1.0e-11
                )
            passed = bool(
                np.all(np.array(errors) < [1.0e-8, 1.0e-7, 1.0e-8])
                and max(fd.values()) < 1.0e-6
            )
            print(
                name, kind, cell.elements, energy, ref, errors, fd, passed, flush=True
            )
            rows.append(
                dict(
                    model=name,
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    lammps_version=lib.version(),
                    case=kind,
                    elements=list(cell.elements),
                    lattice=cell.lattice.tolist(),
                    fractional=cell.frac_coords.tolist(),
                    pbc=list(map(bool, cell.pbc)),
                    canvas=[
                        energy,
                        force.tolist(),
                        None if stress is None else stress.tolist(),
                    ],
                    lammps=[ref, rf.tolist(), None if rs is None else rs.tolist()],
                    max_errors=errors,
                    finite_difference=fd,
                    passed=passed,
                )
            )
    output.write_text(json.dumps(rows, indent=2, allow_nan=False))
    if not all(row["passed"] for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]))
