"""Inline Cartesian molecular input subsets with explicit electronic state."""

from pathlib import Path
import re
import numpy as np
from .reliable_readers import number, length_unit


def read_orca(filename, structure_class):
    """Function: Extract one ORCA inline xyz block; never resolve implicit files.

    Args: filename: Input path. structure_class: Core constructor.
    Returns: One nonperiodic structure retaining charge and multiplicity.
    Usage: read_orca(path, Structure).
    """
    lines = Path(filename).read_text().splitlines()
    if any(re.match(r"\s*%coords\b", line, re.I) for line in lines):
        raise ValueError("ORCA %coords is outside the inline xyz subset.")
    if re.search(r"%geom\b[\s\S]*?\bconstraints\b", "\n".join(lines), re.I):
        raise ValueError(
            "ORCA geometry constraints are outside the supported input subset."
        )
    units = set(
        re.findall(
            r"\b(?:bohrs|angs)\b",
            " ".join(
                line.split("#")[0].lower()
                for line in lines
                if line.lstrip().startswith("!")
            ),
        )
    )
    if len(units) > 1:
        raise ValueError("Conflicting ORCA length unit declarations.")
    from .reliable_readers import BOHR

    factor = BOHR if "bohrs" in units else 1.0
    if any(re.match(r"\s*\*\s*xyzfile\b", line, re.I) for line in lines):
        raise ValueError(
            "ORCA external xyz reference requires an explicitly supplied member."
        )
    starts = [
        i for i, line in enumerate(lines) if re.match(r"\s*\*\s*xyz\s", line, re.I)
    ]
    if len(starts) != 1:
        raise ValueError("ORCA structure subset requires one inline xyz block.")
    start = starts[0]
    header = lines[start].replace("*", " ").split()
    charge, multiplicity = int(header[1]), int(header[2])
    if len(header) != 3 or multiplicity < 1:
        raise ValueError("Invalid ORCA charge/multiplicity header.")
    end = next(
        (i for i in range(start + 1, len(lines)) if lines[i].strip() == "*"), None
    )
    if end is None:
        raise ValueError("Unterminated ORCA xyz block.")
    rows = [
        line.split("#")[0].split()
        for line in lines[start + 1 : end]
        if line.split("#")[0].strip()
    ]
    if not rows or any(len(row) != 4 for row in rows):
        raise ValueError("ORCA xyz subset requires element and three coordinates.")
    from periodictable import elements

    for row in rows:
        elements.symbol(row[0])
    coords = [[number(v) * factor for v in row[1:]] for row in rows]
    return structure_class(
        np.zeros((3, 3)),
        [row[0] for row in rows],
        coords,
        coords_are_cartesian=True,
        pbc=False,
        io_metadata={"charge": charge, "multiplicity": multiplicity},
    )


def read_nwchem(filename, structure_class):
    """Function: Extract expanded NWChem Cartesian or explicit 3D crystal geometry.

    Args: filename: Input path. structure_class: Core constructor.
    Returns: Input geometry records, preserving units and optional charge.
    Usage: read_nwchem(path, Structure).
    """
    from canvas.geometry.io.physical import label_to_symbol

    lines = [
        line.split("#")[0].strip() for line in Path(filename).read_text().splitlines()
    ]
    frames, i = [], 0
    charge = next(
        (int(line.split()[1]) for line in lines if line.lower().startswith("charge ")),
        None,
    )
    while i < len(lines):
        if not re.match(r"^geometry\b", lines[i], re.I):
            i += 1
            continue
        header = lines[i].lower().split()
        factor = (
            length_unit(header[header.index("units") + 1]) if "units" in header else 1.0
        )
        i += 1
        cell, rows, closed = np.zeros((3, 3)), [], False
        while i < len(lines):
            tokens = lines[i].split()
            i += 1
            if not tokens:
                continue
            key = tokens[0].lower()
            if key == "end":
                closed = True
                break
            if key == "system":
                if len(tokens) < 2 or tokens[1].lower() != "crystal":
                    raise ValueError(
                        "NWChem subset requires an explicit 3D crystal system."
                    )
                unit = (
                    length_unit(tokens[tokens.index("units") + 1])
                    if "units" in tokens
                    else 1.0
                )
                if i >= len(lines) or lines[i].lower() != "lattice_vectors":
                    raise ValueError("NWChem requires explicit lattice_vectors.")
                i += 1
                cell = (
                    np.array(
                        [[number(v) for v in line.split()] for line in lines[i : i + 3]]
                    )
                    * unit
                )
                i += 3
                if cell.shape != (3, 3) or abs(np.linalg.det(cell)) < 1e-14:
                    raise ValueError("Invalid NWChem cell.")
                if i >= len(lines) or lines[i].lower() != "end":
                    raise ValueError("Unterminated NWChem system.")
                i += 1
            elif key == "symmetry":
                if tokens[1:] != ["c1"]:
                    raise ValueError(
                        "NWChem symmetry expansion is unsupported; provide expanded atoms."
                    )
            elif len(tokens) == 4:
                rows.append(
                    (label_to_symbol(tokens[0]), [number(v) for v in tokens[1:]])
                )
            else:
                raise ValueError(
                    "Unsupported NWChem geometry directive or external reference."
                )
        if not closed or not rows:
            raise ValueError("Incomplete NWChem geometry block.")
        periodic = bool(np.any(cell))
        coords = np.array([row[1] for row in rows]) * (1.0 if periodic else factor)
        frames.append(
            structure_class(
                cell,
                [row[0] for row in rows],
                coords,
                coords_are_cartesian=not periodic,
                pbc=periodic,
                io_metadata={} if charge is None else {"charge": charge},
            )
        )
    if not frames:
        raise ValueError("NWChem input contains no supported geometry block.")
    return frames
