"""ABACUS explicit STRU geometry and declared per-atom fields."""

from pathlib import Path
import re
import numpy as np
from .reliable_readers import BOHR, number

ATOMIC_VELOCITY = (
    BOHR / 0.024188843265857
)  # angstrom/fs per Hartree atomic velocity unit


def read_abacus(filename, structure_class):
    """Function: Read explicit STRU lattice and complete ordered species groups.

    Args: filename: STRU input. structure_class: Core constructor.
    Returns: Geometry, masks, magnetic moments and velocities with explicit units.
    Usage: read_abacus(path, Structure).
    """
    from periodictable import elements
    from .specialized_readers import build

    rows = [
        re.split(r"#|//", line)[0].strip()
        for line in Path(filename).read_text().splitlines()
    ]
    rows = [row for row in rows if row]
    headers = {
        "ATOMIC_SPECIES",
        "NUMERICAL_ORBITAL",
        "NUMERICAL_DESCRIPTOR",
        "ABFS_ORBITAL",
        "LATTICE_CONSTANT",
        "LATTICE_VECTORS",
        "LATTICE_PARAMETERS",
        "ATOMIC_POSITIONS",
    }
    blocks, active = {}, None
    for row in rows:
        if row in headers:
            if row in blocks:
                raise ValueError(f"Duplicate ABACUS {row} section.")
            active = row
            blocks[active] = []
        elif active:
            blocks[active].append(row.split())
        else:
            raise ValueError("ABACUS requires explicit named sections.")
    if any(
        key not in blocks
        for key in (
            "LATTICE_CONSTANT",
            "LATTICE_VECTORS",
            "ATOMIC_POSITIONS",
            "ATOMIC_SPECIES",
        )
    ):
        raise ValueError(
            "ABACUS subset requires lattice constant/vectors/species/positions."
        )
    if len(blocks["LATTICE_CONSTANT"]) != 1 or len(blocks["LATTICE_CONSTANT"][0]) != 1:
        raise ValueError("Invalid ABACUS lattice constant.")
    scale = number(blocks["LATTICE_CONSTANT"][0][0])
    if scale <= 0:
        raise ValueError("ABACUS lattice constant must be positive.")
    cell = (
        np.array([[number(v) for v in row] for row in blocks["LATTICE_VECTORS"]])
        * scale
        * BOHR
    )
    species_map = {}
    for row in blocks["ATOMIC_SPECIES"]:
        if len(row) < 2 or row[0] in species_map:
            raise ValueError("Invalid ABACUS species table.")
        elements.symbol(row[0])
        species_map[row[0]] = row
    atoms = blocks["ATOMIC_POSITIONS"]
    if not atoms or len(atoms[0]) != 1:
        raise ValueError("ABACUS atom coordinates require a coordinate mode.")
    mode = atoms[0][0].lower()
    factors = {
        "direct": 1.0,
        "cartesian": scale * BOHR,
        "cartesian_au": BOHR,
        "cartesian_angstrom": 1.0,
    }
    if mode not in factors:
        raise ValueError(
            "Unsupported ABACUS coordinate mode; centered variants require explicit expansion."
        )
    symbols, coords, fixed, moments, velocities, seen = [], [], [], [], [], set()
    i = 1
    while i < len(atoms):
        if len(atoms[i]) != 1 or atoms[i][0] not in species_map or atoms[i][0] in seen:
            raise ValueError("ABACUS atom group requires a unique declared species.")
        symbol = atoms[i][0]
        seen.add(symbol)
        i += 1
        if i + 1 >= len(atoms) or len(atoms[i]) != 1 or len(atoms[i + 1]) != 1:
            raise ValueError("Incomplete ABACUS species magnetization/count.")
        default_moment = number(atoms[i][0])
        count = int(atoms[i + 1][0])
        i += 2
        if count <= 0 or i + count > len(atoms):
            raise ValueError("Incomplete ABACUS atom group.")
        for row in atoms[i : i + count]:
            if len(row) < 3:
                raise ValueError("Incomplete ABACUS atom coordinates.")
            coords.append([number(v) * factors[mode] for v in row[:3]])
            symbols.append(symbol)
            values, j = {}, 3
            if len(row) >= 6 and all(value in ("0", "1") for value in row[3:6]):
                values["m"] = row[3:6]
                j = 6
            aliases = {"vel": "v", "velocity": "v", "magmom": "mag"}
            while j < len(row):
                key = aliases.get(row[j].lower(), row[j].lower())
                j += 1
                if key in values or key not in (
                    "m",
                    "mag",
                    "v",
                    "angle1",
                    "angle2",
                    "sc",
                    "lambda",
                ):
                    raise ValueError(f"Unsupported/duplicate ABACUS atom field: {key}.")
                start = j
                while j < len(row) and row[j].lower() not in (
                    "m",
                    "mag",
                    "magmom",
                    "v",
                    "vel",
                    "velocity",
                    "angle1",
                    "angle2",
                    "sc",
                    "lambda",
                ):
                    number(row[j])
                    j += 1
                values[key] = row[start:j]
            mask = values.get("m", ["1"] * 3)
            if len(mask) != 3 or any(value not in ("0", "1") for value in mask):
                raise ValueError("ABACUS mobility requires three 0/1 values.")
            fixed.append([value == "0" for value in mask])
            moment = [number(v) for v in values.get("mag", [str(default_moment)])]
            if len(moment) not in (1, 3):
                raise ValueError("ABACUS mag must have one or three components.")
            if any(key in values for key in ("angle1", "angle2", "sc", "lambda")):
                raise ValueError(
                    "ABACUS angular/spin-constraint fields are unsupported; provide explicit moments."
                )
            moments.append(moment)
            velocity = values.get("v")
            if velocity is not None and len(velocity) != 3:
                raise ValueError("ABACUS velocity requires three components.")
            velocities.append(
                None
                if velocity is None
                else [number(v) * ATOMIC_VELOCITY for v in velocity]
            )
        i += count
    if any(len(moment) != len(moments[0]) for moment in moments):
        raise ValueError(
            "ABACUS scalar/vector magnetizations must use a consistent basis."
        )
    props = {
        "fixed_atoms": fixed,
        "mag_moments": np.array(moments).reshape(len(moments), -1),
    }
    if props["mag_moments"].shape[1] == 1:
        props["mag_moments"] = props["mag_moments"][:, 0]
    metadata = {"constraint_basis": "cartesian", "abacus_species": species_map}
    if any(v is not None for v in velocities):
        if any(v is None for v in velocities):
            raise ValueError("ABACUS velocities must be present for every atom.")
        props["velocities"] = velocities
        metadata["velocity_unit"] = "angstrom/fs"
    return build(
        structure_class,
        cell,
        symbols,
        coords,
        cartesian=mode != "direct",
        site_properties=props,
        io_metadata=metadata,
    )
