"""Explicit additional geometry readers; native formats remain separate from databases."""

from pathlib import Path
import operator
import numpy as np

ASE_READERS = {
    "cfg": "cfg",
    "siesta-xv": "siesta-xv",
    "ase-json": "json",
    "wien2k": "struct",
    "crystal-fort34": "crystal",
    "dmol-incoor": "dmol-incoor",
}
READ_FORMATS = tuple(ASE_READERS) + (
    "abinit",
    "json",
    "atat",
    "wannier90",
    "openmx",
    "orca",
    "nwchem",
)


def select(frames, index):
    """Function: Select one or all fully parsed frames without accepting booleans.

    Args: frames: Nonempty ordered structures. index: Integer or None.
    Returns: Selected structure or ordered list.
    Usage: select(frames, -1).
    """
    if not frames:
        raise ValueError("No complete structure records were found.")
    if index is None:
        return frames
    if isinstance(index, (bool, np.bool_)):
        raise ValueError("Frame index must be an integer or None.")
    return frames[operator.index(index)]


def read(filename, format_name, structure_class, **options):
    """Function: Read an explicitly registered additional geometry format.

    Args:
        filename: Existing file path.
        format_name: Canonical additional format name.
        structure_class: Core constructor.
        **options: index=0; None returns all parsed structures.
    Returns: Core structure or ordered structures; no calculator is executed.
    Usage: read(path, 'abinit', Structure).
    """
    from .extra_frames import read_extra
    from .ase_bridge import from_ase

    index = options.pop("index", 0)
    if options:
        raise ValueError(f"Unsupported {format_name} options: {sorted(options)}.")
    if format_name in ("orca", "nwchem"):
        from .molecular_inputs import read_orca, read_nwchem

        frames = (
            [read_orca(filename, structure_class)]
            if format_name == "orca"
            else read_nwchem(filename, structure_class)
        )
        return select(frames, index)
    if format_name == "siesta-xv":
        return select([read_siesta_xv(filename, structure_class)], index)
    if format_name == "crystal-fort34":
        from .specialized_readers import read_fort34

        return select([read_fort34(Path(filename).read_text(), structure_class)], index)
    if format_name == "openmx":
        return select([read_openmx(filename, structure_class)], index)
    if format_name == "wannier90":
        return select([read_wannier90(filename, structure_class)], index)
    if format_name == "atat":
        return select([read_atat(filename, structure_class)], index)
    if format_name == "json":
        import json

        data = json.loads(Path(filename).read_text())
        if (
            not isinstance(data, dict)
            or "lattice_vectors" not in data
            or "elements" not in data
        ):
            raise ValueError(
                "Atomkit JSON requires a structure object with lattice_vectors and elements."
            )
        frame = structure_class.from_dict(data)
        if (
            not np.isfinite(frame.cart_coords).all()
            or not np.isfinite(frame.lattice_vectors).all()
        ):
            raise ValueError("Atomkit JSON geometry must be finite.")
        return select([frame], index)
    if format_name == "abinit":
        from .abinit_reader import read_abinit

        return select([read_abinit(filename, structure_class)], index)
    images = read_extra(Path(filename).read_text(), format_name)
    frames = [from_ase(atoms, structure_class) for atoms in images]
    if any(
        frame.num_atoms == 0 or not np.isfinite(frame.cart_coords).all()
        for frame in frames
    ):
        raise ValueError("Geometry must contain finite atom records.")
    return select(frames, index)


def read_siesta_xv(filename, structure_class):
    """Function: Read XV geometry and atomic/cell velocities without dropping columns.

    Args: filename: Single XV record. structure_class: Core constructor.
    Returns: Geometry in angstrom, velocities in angstrom/fs, original species IDs.
    Usage: read_siesta_xv(path, Structure).
    """
    from canvas.geometry.io.physical import chemical_symbols
    from .reliable_readers import number, BOHR

    rows = [
        line.split() for line in Path(filename).read_text().splitlines() if line.strip()
    ]
    if len(rows) < 5 or any(len(row) != 6 for row in rows[:3]):
        raise ValueError("XV requires three cell/velocity records and an atom table.")
    count = int(rows[3][0])
    if count <= 0 or len(rows) != count + 4 or any(len(row) != 8 for row in rows[4:]):
        raise ValueError("XV atom count or record width is invalid.")
    cell_records = np.array([[number(v) for v in row] for row in rows[:3]]) * BOHR
    atom_rows = rows[4:]
    species_ids = np.array([int(row[0]) for row in atom_rows])
    numbers = [int(row[1]) for row in atom_rows]
    if np.any(species_ids < 1) or any(
        z < 1 or z >= len(chemical_symbols) for z in numbers
    ):
        raise ValueError("XV requires positive species IDs and real atomic numbers.")
    data = np.array([[number(v) for v in row[2:]] for row in atom_rows]) * BOHR
    if abs(np.linalg.det(cell_records[:, :3])) < 1e-14:
        raise ValueError("XV cell must be nonsingular.")
    return structure_class(
        cell_records[:, :3],
        [chemical_symbols[z] for z in numbers],
        data[:, :3],
        coords_are_cartesian=True,
        pbc=True,
        site_properties={"species_index": species_ids, "velocities": data[:, 3:]},
        io_metadata={
            "velocity_unit": "angstrom/fs",
            "cell_velocity": cell_records[:, 3:].tolist(),
            "cell_velocity_unit": "angstrom/fs",
        },
    )


def read_atat(filename, structure_class):
    """Function: Read an ordered ATAT reference basis, cell and atom table.

    Args: filename: lat.in/str.out with ordered species. structure_class: Constructor.
    Returns: Cartesian geometry in angstrom; disordered species are rejected.
    Usage: read_atat(path, Structure).
    """
    from canvas.geometry.io.physical import cellpar_to_cell
    from periodictable import elements
    from .reliable_readers import number

    rows = [
        line.split("#")[0].split()
        for line in Path(filename).read_text().splitlines()
        if line.split("#")[0].strip()
    ]
    first = [number(v) for v in rows[0]]
    offset = 1 if len(first) == 6 else 3
    reference = (
        cellpar_to_cell(first)
        if offset == 1
        else np.array([[number(v) for v in r] for r in rows[:3]])
    )
    if reference.shape != (3, 3) or len(rows) <= offset + 3:
        raise ValueError("Incomplete ATAT reference/cell/atoms.")
    lattice = (
        np.array([[number(v) for v in r] for r in rows[offset : offset + 3]])
        @ reference
    )
    atom_rows = rows[offset + 3 :]
    if any(len(r) != 4 for r in atom_rows):
        raise ValueError("ATAT atoms require xyz and one ordered element.")
    species = [r[3] for r in atom_rows]
    if any("," in s or "=" in s for s in species):
        raise ValueError("ATAT disordered occupancy is unsupported.")
    for symbol in species:
        elements.symbol(symbol)
    if abs(np.linalg.det(lattice)) < 1e-14:
        raise ValueError("Singular ATAT cell.")
    coords = np.array([[number(v) for v in r[:3]] for r in atom_rows]) @ reference
    return structure_class(
        lattice, species, coords, coords_are_cartesian=True, pbc=True
    )


def read_wannier90(filename, structure_class):
    """Function: Read explicit Wannier90 cell/atom blocks without projections.

    Args: filename: win input path. structure_class: Core constructor.
    Returns: Ordered periodic geometry in angstrom.
    Usage: read_wannier90(path, Structure).
    """
    from .reliable_readers import number, length_unit

    blocks, active = {}, None
    for raw in Path(filename).read_text().splitlines():
        line = raw.split("#")[0].split("!")[0].strip()
        if not line:
            continue
        fields = line.split()
        if fields[0].lower() == "begin":
            if active is not None or len(fields) != 2 or fields[1].lower() in blocks:
                raise ValueError("Duplicate/nested Wannier90 block.")
            active = fields[1].lower()
            blocks[active] = []
        elif fields[0].lower() == "end":
            if active is None or len(fields) != 2 or fields[1].lower() != active:
                raise ValueError("Mismatched Wannier90 block.")
            active = None
        elif active is not None:
            blocks[active].append(fields)
    if active is not None:
        raise ValueError("Unterminated Wannier90 block.")
    if "unit_cell_cart" not in blocks:
        raise ValueError("Wannier90 requires unit_cell_cart.")
    lattice_rows = list(blocks["unit_cell_cart"])
    factor = length_unit(lattice_rows.pop(0)[0]) if len(lattice_rows[0]) == 1 else 1.0
    lattice = np.array([[number(v) for v in r] for r in lattice_rows]) * factor
    if lattice.shape != (3, 3) or abs(np.linalg.det(lattice)) < 1e-14:
        raise ValueError("Invalid Wannier90 cell.")
    names = [n for n in ("atoms_frac", "atoms_cart") if n in blocks]
    if len(names) != 1:
        raise ValueError("Wannier90 needs exactly one atom coordinate block.")
    cartesian = names[0] == "atoms_cart"
    rows = list(blocks[names[0]])
    factor = (
        length_unit(rows.pop(0)[0]) if rows and len(rows[0]) == 1 and cartesian else 1.0
    )
    if not rows or any(len(r) != 4 for r in rows):
        raise ValueError("Invalid Wannier90 atoms.")
    from periodictable import elements

    species = [r[0] for r in rows]
    for s in species:
        elements.symbol(s)
    coords = np.array([[number(v) for v in r[1:]] for r in rows]) * factor
    return structure_class(
        lattice, species, coords, coords_are_cartesian=cartesian, pbc=True
    )


def read_openmx(filename, structure_class):
    """Function: Read OpenMX explicit lattice and Cartesian/fractional atom blocks.

    Args: filename: Expanded dat file. structure_class: Core constructor.
    Returns: Geometry and explicit spin populations, with units converted.
    Usage: read_openmx(path, Structure).
    """
    from canvas.geometry.io.physical import label_to_symbol
    from .reliable_readers import number, length_unit

    blocks, values, active = {}, {}, None
    for raw in Path(filename).read_text().splitlines():
        line = raw.split("#")[0].strip()
        if not line:
            continue
        fields = line.split()
        key = fields[0].lower()
        if key.startswith("<"):
            if active is not None:
                raise ValueError("Nested OpenMX geometry block.")
            active = key[1:]
            if active in blocks:
                raise ValueError("Duplicate OpenMX block.")
            blocks[active] = []
        elif key.endswith(">"):
            if active != key[:-1]:
                raise ValueError("Mismatched OpenMX block.")
            active = None
        elif active is not None:
            blocks[active].append(fields)
        else:
            values[key] = fields[1:]
    if active is not None:
        raise ValueError("Unterminated OpenMX block.")
    cell_rows = blocks.get("atoms.unitvectors", [])
    rows = blocks.get("atoms.speciesandcoordinates", [])
    count = int(values.get("atoms.number", ["0"])[0])
    if count <= 0 or len(rows) != count or len(cell_rows) != 3:
        raise ValueError("OpenMX explicit lattice/atom counts are incomplete.")
    cell_unit = values.get("atoms.unitvectors.unit", ["au"])[0]
    factor = length_unit("bohr" if cell_unit.lower() == "au" else cell_unit)
    cell = np.array([[number(v) for v in r] for r in cell_rows]) * factor
    if cell.shape != (3, 3) or abs(np.linalg.det(cell)) < 1e-14:
        raise ValueError("Invalid OpenMX periodic cell.")
    mode = values.get("atoms.speciesandcoordinates.unit", ["ang"])[0].lower()
    cartesian = mode != "frac"
    factor = 1.0 if not cartesian else length_unit("bohr" if mode == "au" else mode)
    if any(len(r) not in (5, 7) for r in rows):
        raise ValueError("Unsupported OpenMX coordinate record fields.")
    ids = np.array([int(r[0]) for r in rows])
    if len(set(ids)) != count or np.any(ids < 1):
        raise ValueError("OpenMX atom indices must be unique positive integers.")
    coords = np.array([[number(v) for v in r[2:5]] for r in rows]) * factor
    props = {"id": ids}
    if all(len(r) == 7 for r in rows):
        populations = np.array([[number(v) for v in r[5:]] for r in rows])
        props.update(
            spin_populations=populations,
            mag_moments=populations[:, 0] - populations[:, 1],
        )
    elif any(len(r) == 7 for r in rows):
        raise ValueError("OpenMX spin populations must be present on every atom.")
    return structure_class(
        cell,
        [label_to_symbol(r[1]) for r in rows],
        coords,
        coords_are_cartesian=cartesian,
        site_properties=props,
        pbc=True,
    )
