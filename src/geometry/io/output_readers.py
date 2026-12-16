"""Bounded calculation-output adapters; output files are never synthesized."""

from pathlib import Path
import re
import xml.etree.ElementTree as ET
import numpy as np

ASE_READERS = {
    "vasp-out": "vasp-out",
    "vasp-xml": "vasp-xml",
    "qe-out": "espresso-out",
    "castep-out": "castep-castep",
    "castep-geom": "castep-geom",
    "castep-md": "castep-md",
    "orca-out": "orca-output",
    "nwchem-out": "nwchem-out",
}
READ_FORMATS = tuple(ASE_READERS) + ("cp2k-restart",)


def read(filename, format_name, structure_class, **options):
    """Function: Parse every complete geometry before selecting a calculation frame.

    Args: filename: Output path. format_name: Explicit output protocol.
        structure_class: Core constructor. **options: index, default -1, None for all.
    Returns: Final/selected structure or all structures with aligned known results.
    Usage: read(path, 'vasp-xml', Structure, index=None).
    """
    from .output_frames import read_output
    from .ase_bridge import from_ase
    from .additional_readers import select

    index = options.pop("index", -1)
    if options:
        raise ValueError(f"Unsupported {format_name} options: {sorted(options)}.")
    if format_name == "cp2k-restart":
        from .reliable_readers import read_cp2k

        return select([read_cp2k(filename, structure_class)], index)
    text = Path(filename).read_text()
    if format_name == "orca-out":
        return select(read_orca_output(text, structure_class), index)
    expected = None
    if format_name == "vasp-xml":
        root = ET.fromstring(text)
        expected = len(root.findall("calculation"))
        if expected == 0:
            raise ValueError("vasprun.xml contains no completed calculation geometry.")
    elif format_name == "vasp-out":
        expected = len(re.findall(r"^\s*POSITION\s+TOTAL-FORCE", text, re.M))
        if not expected:
            raise ValueError("OUTCAR contains no ionic position/force table.")
    elif format_name == "qe-out":
        counts = re.findall(r"number of atoms/cell\s*=\s*(\d+)", text, re.I)
        if not counts:
            raise ValueError("QE output is missing number of atoms/cell.")
        nat = int(counts[-1])
        lines = text.splitlines()
        for i, line in enumerate(lines):
            if line.strip().upper().startswith("CELL_PARAMETERS"):
                from .reliable_readers import number

                records = lines[i + 1 : i + 4]
                if len(records) != 3 or any(len(row.split()) != 3 for row in records):
                    raise ValueError("Incomplete QE cell table.")
                for row in records:
                    for value in row.split():
                        number(value)
            if line.strip().upper().startswith("ATOMIC_POSITIONS"):
                records = lines[i + 1 : i + 1 + nat]
                if len(records) != nat or any(len(row.split()) < 4 for row in records):
                    raise ValueError("Incomplete QE atom table.")
                from .reliable_readers import number

                for row in records:
                    for value in row.split()[1:4]:
                        number(value)
    elif format_name in ("castep-geom", "castep-md"):
        expected = len(re.findall(r"<--\s*E\s*$", text, re.M))
        controls = len(re.findall(r"<--\s*c\s*$", text, re.M))
        cells = len(re.findall(r"<--\s*h\s*$", text, re.M))
        if (
            not expected
            or cells != 3 * expected
            or (format_name == "castep-geom" and controls != expected)
            or (format_name == "castep-md" and controls)
        ):
            raise ValueError("Incomplete CASTEP cell/step record.")
    elif format_name == "castep-out":
        expected = len(re.findall(r"^\s*Cell Contents\s*$", text, re.M))
        if not expected:
            raise ValueError(
                "CASTEP output contains no complete supported cell/atom table."
            )
    elif format_name == "nwchem-out":

        expected = len(re.findall(r'^\s*Geometry\s+"', text, re.M))
        if not expected:
            raise ValueError("Incomplete or unsupported NWChem output geometry table.")
    images = read_output(text, format_name)
    if expected is not None and len(images) != expected:
        raise ValueError(
            "Incomplete geometry record: no partial trajectory is returned."
        )
    frames = [from_ase(image, structure_class) for image in images]
    if any(
        frame.num_atoms == 0
        or not np.isfinite(frame.cart_coords).all()
        or not np.isfinite(frame.lattice_vectors).all()
        for frame in frames
    ):
        raise ValueError("Output geometry must contain finite atom/cell records.")
    return select(frames, index)


def read_orca_output(text, structure_class):
    """Function: Extract each complete ORCA Cartesian angstrom geometry table.

    Args: text: Output text. structure_class: Core constructor.
    Returns: Ordered molecular geometries; unsupported properties remain absent.
    Usage: read_orca_output(text, Structure).
    """
    from .reliable_readers import number
    from periodictable import elements

    lines, frames = text.splitlines(), []
    atom_count = re.compile(r"Number of atoms\s+(?:\.\.\.\s*)?(\d+)\s*$", re.M)
    # ORCA can print the initial Cartesian table before the first atom count.
    first_count = atom_count.search(text)
    nat = int(first_count[1]) if first_count else None
    for i, line in enumerate(lines):
        count = atom_count.search(line)
        if count:
            nat = int(count[1])
        if line.strip() != "CARTESIAN COORDINATES (ANGSTROEM)":
            continue
        if not nat or i + 2 + nat >= len(lines):
            raise ValueError("Incomplete ORCA geometry or missing atom count.")
        rows = [row.split() for row in lines[i + 2 : i + 2 + nat]]
        if any(len(row) != 4 for row in rows) or lines[i + 2 + nat].strip():
            raise ValueError("Incomplete ORCA Cartesian table.")
        for row in rows:
            elements.symbol(row[0])
        frames.append(
            structure_class(
                np.zeros((3, 3)),
                [row[0] for row in rows],
                [[number(v) for v in row[1:]] for row in rows],
                coords_are_cartesian=True,
                pbc=False,
                io_metadata={
                    "source_format": "orca-out",
                    "extraction": "geometry-only",
                },
            )
        )
    if not frames:
        raise ValueError("ORCA output contains no supported geometry.")
    return frames
