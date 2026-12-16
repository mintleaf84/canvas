"""Element indices and dimensional conversions for structure interchange."""

import re

import numpy as np

from canvas.constants import PERIODIC_TABLE

atomic_numbers = {s: e.z for s, e in PERIODIC_TABLE.items()}
chemical_symbols = ["X"] * (max(atomic_numbers.values()) + 1)
atomic_masses = np.zeros(len(chemical_symbols))
radii = np.zeros_like(atomic_masses)
for symbol, element in PERIODIC_TABLE.items():
    chemical_symbols[element.z] = symbol
    atomic_masses[element.z] = element.mass
    radii[element.z] = element.covalent_radius

Bohr = 0.5291772105638411
Hartree = 27.211386024367243
fs = 0.09822694788464063


def label_to_symbol(label):
    """Resolve an element prefix, allowing numbered solver labels."""
    match = re.match("[a-zA-Z]{1,2}", label.strip())
    if match:
        for prefix in (match[0], match[0][0]):
            if prefix.capitalize() in atomic_numbers:
                return prefix.capitalize()
    raise ValueError(f"Unknown species label {label!r}")


def cellpar_to_cell(parameters):
    """Build row vectors from lengths and angles in degrees."""
    from canvas.geometry.geometry.cell_geometry import CellGeometry

    return CellGeometry._from_parameters_to_matrix(*map(float, parameters))


def space_operations(group):
    """Resolve an international number or Hermann–Mauguin symbol."""
    import spglib

    name = str(group).strip("'\"").replace(" ", "").replace("_", "").lower()
    for hall in range(1, 531):
        kind = spglib.get_spacegroup_type(hall)
        if name in (
            str(kind.number),
            kind.international_short.lower().replace("_", ""),
            kind.international_full.replace(" ", "").replace("_", "").lower(),
        ):
            ops = spglib.get_symmetry_from_database(hall)
            return list(zip(ops["rotations"], ops["translations"]))
    raise ValueError(f"Unknown space group {group!r}")
