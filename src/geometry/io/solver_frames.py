"""Parse explicit CASTEP and FHI-aims geometry records."""

import re

import numpy as np

from .frames import FixCartesian, Frame
from .physical import cellpar_to_cell, label_to_symbol


def castep_frame(blocks):
    from .solver_readers import _length_unit

    def dimensional(rows):
        if len(rows[0]) != 1:
            return rows, 1.0
        unit = rows[0][0]
        return rows[1:], 0.01 if unit.lower() == "pm" else _length_unit(unit)

    lattice, scale = dimensional(blocks.get("latticecart") or blocks["latticeabc"])
    cell = np.asarray(lattice, float)
    if "latticeabc" in blocks:
        cell = cellpar_to_cell(cell.ravel())
    cell *= scale
    frac = "positionsfrac" in blocks
    rows, scale = dimensional(blocks.get("positionsfrac") or blocks["positionsabs"])
    xyz = np.array([r[1:4] for r in rows], float)
    labels = [r[0] for r in rows]
    frame = Frame(
        [label_to_symbol(s) for s in labels],
        xyz @ cell if frac else xyz * scale,
        cell,
        True,
    )
    if labels != frame.symbols:
        frame.set_array("castep_custom_species", labels)
    for pattern, key in [
        ("spin|magmom", "initial_magmoms"),
        ("label", "castep_labels"),
    ]:
        matches = [
            re.search(r"\b(?:" + pattern + r")\s*[=:]?\s*(\S+)", " ".join(r[4:]), re.I)
            for r in rows
        ]
        if any(matches):
            frame.set_array(
                key,
                (
                    [float(m[1]) if m else 0.0 for m in matches]
                    if key == "initial_magmoms"
                    else [m[1] if m else "" for m in matches]
                ),
            )
    return frame


def aims_frame(lines):
    lattice = np.array(
        [s.split()[1:] for s in lines if s.startswith("lattice_vector")], float
    )
    if not lattice.size:
        lattice = np.zeros((3, 3))
    symbols, positions, masks = [], [], []
    props = {}
    for line in lines:
        key, *args = line.split()
        if key in ("atom", "atom_frac"):
            xyz = np.array(args[:3], float)
            positions.append(xyz @ lattice if key == "atom_frac" else xyz)
            symbols.append(args[3])
            masks.append(np.zeros(3, bool))
        elif key == "constrain_relaxation":
            axis = args[0]
            if axis in ("x", "y", "z"):
                masks[-1]["xyz".index(axis)] = True
            else:
                masks[-1][:] = axis == ".true."
        elif key in ("initial_charge", "initial_moment", "velocity"):
            props.setdefault(key, {})[len(symbols) - 1] = np.array(args, float)
    frame = Frame(symbols, positions, lattice)
    frame.set_constraint([FixCartesian(i, m) for i, m in enumerate(masks) if m.any()])
    for key, values in props.items():
        if key == "velocity":
            from .physical import fs

            frame.set_velocities(
                np.array([values[i] for i in range(len(frame))]) / fs / 1000
            )
        else:
            frame.set_array(
                "initial_charges" if key == "initial_charge" else "initial_magmoms",
                [values[i].item() if i in values else 0.0 for i in range(len(frame))],
            )
    return frame
