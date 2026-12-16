"""LAMMPS dimensional unit factors in Å, atomic mass units, eV and e."""

import re

import numpy as np

from .frames import Frame
from .physical import fs

# Length, mass, charge, velocity and force in the internal frame convention.
_E = 1.6021766208e-19
_U = 1.660539040e-27
_MOLAR_MASS = 1e-3 / (6.022140857e23 * _U)
UNITSETS = {
    "ASE": (1.0, 1.0, 1.0, 1.0, 1.0),
    "metal": (1.0, _MOLAR_MASS, 1.0, 0.001 / fs, 1.0),
    "real": (1.0, _MOLAR_MASS, 1.0, 1 / fs, 4184 / (6.022140857e23 * _E)),
    "si": (1e10, 1 / _U, 1 / _E, 1e-5 / fs, 1e-10 / _E),
    "cgs": (1e8, 0.001 / _U, 3.335641141567908e-10 / _E, 1e-7 / fs, 1e-15 / _E),
    "electron": (0.52917721067, _MOLAR_MASS, 1.0, 5.216453394611443, 51.42206707095894),
    "micro": (1e4, 1e-15 / _U, 1e-12 / _E, 1e-5 / fs, 1e-19 / _E),
    "nano": (10.0, 1e-21 / _U, 1.0, 1e-5 / fs, 1e-22 / _E),
}


def convert(value, quantity, source, target):
    i = ("distance", "mass", "charge", "velocity", "force").index(quantity)
    return value * (UNITSETS[source][i] / UNITSETS[target][i])


def dump_frame(block, columns, rows, units):
    """Read one restricted or general triclinic text frame."""
    from .lammps import _dump_geometry

    labels = block[4].split()[3:]
    if labels[:2] == ["abc", "origin"]:
        vectors = np.array([r.split() for r in block[5:8]], float)
        cell, origin = vectors[:, :3], vectors[:, 3]
    else:
        geometry = _dump_geometry(block)
        if geometry is None:
            raise ValueError("Invalid LAMMPS box")
        cell, origin = geometry
    flags = [s == "pp" for s in labels if len(s) == 2 and set(s) <= set("pfsm")]

    def values(names):
        return np.array([[r[columns.index(k)] for k in names] for r in rows], float)

    names = next(
        (
            [axis + suffix for axis in "xyz"]
            for suffix in ("", "s", "u", "su")
            if "x" + suffix in columns
        ),
        None,
    )
    if not names:
        raise ValueError("Missing Cartesian or scaled coordinates")
    xyz = values(names)
    if "s" in names[0]:
        xyz = xyz @ cell
    frame = Frame(
        [r[columns.index("element")] for r in rows],
        convert(xyz, "distance", units, "ASE"),
        convert(cell, "distance", units, "ASE"),
        flags or True,
    )
    frame.set_celldisp(convert(origin, "distance", units, "ASE"))
    if "q" in columns:
        frame.set_initial_charges(
            convert(values(["q"]).ravel(), "charge", units, "ASE")
        )
    if "vx" in columns:
        frame.set_velocities(
            convert(values(["vx", "vy", "vz"]), "velocity", units, "ASE")
        )
    if "fx" in columns:
        frame.set_results(
            forces=convert(values(["fx", "fy", "fz"]), "force", units, "ASE")
        )
    for name in columns:
        if name.startswith(("c_", "f_", "v_", "d_", "d2_", "i_", "i2_")):
            frame.set_array(
                name,
                values([name]).ravel().astype(int if name.startswith("i") else float),
            )
    return frame


def data_frame(text, records, mapping, style, units, unwrap):
    """Read data file cells, atom IDs and optional image offsets."""
    lengths = []
    for axis in "xyz":
        bounds = re.search(
            r"^\s*(\S+)\s+(\S+)\s+" + axis + "lo\\s+" + axis + "hi", text, re.M
        )
        if not bounds:
            break
        lengths.append(float(bounds[2]) - float(bounds[1]))
    if len(lengths) == 3:
        cell = np.diag(lengths)
        tilt = re.search(r"^\s*(\S+)\s+(\S+)\s+(\S+)\s+xy\s+xz\s+yz", text, re.M)
        if tilt:
            cell[1, 0], cell[2, 0], cell[2, 1] = map(float, tilt.groups())
    else:
        cell = np.array(
            [
                re.search(
                    r"^\s*(\S+)\s+(\S+)\s+(\S+)\s+" + a + "vec", text, re.M
                ).groups()
                for a in "abc"
            ],
            float,
        )
    start = {"atomic": 2, "charge": 3, "full": 4}[style]
    types = [int(r[2 if style == "full" else 1]) for r in records]
    xyz = np.array([r[start : start + 3] for r in records], float)
    if unwrap and len(records[0]) == start + 6:
        xyz += np.array([r[-3:] for r in records], int) @ cell
    frame = Frame(
        [mapping[t] for t in types],
        convert(xyz, "distance", units, "ASE"),
        convert(cell, "distance", units, "ASE"),
        True,
    )
    frame.set_array("id", [int(r[0]) for r in records])
    frame.set_array("type", types)
    return frame
