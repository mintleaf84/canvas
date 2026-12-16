"""Molecular and paired-file exchanges with explicit identity and topology."""

from pathlib import Path
import re
import xml.etree.ElementTree as ET
import numpy as np
from .additional_readers import select
from .reliable_readers import number

READ_FORMATS = ("mol2", "xtd")


def read(filename, format_name, structure_class, **options):
    """Function: Read explicit molecular records or an XTD/ARC pair.

    Args: filename: Source path. format_name: Explicit protocol.
        structure_class: Core constructor. **options: index=0 or None for all.
    Returns: Fully parsed selected structures; missing references fail.
    Usage: read(path, 'mol2', Structure).
    """
    index = options.pop("index", 0)
    if options:
        raise ValueError(f"Unsupported {format_name} options: {sorted(options)}.")
    if format_name == "mol2":
        frames = read_mol2(Path(filename).read_text(), structure_class)
    else:
        root = ET.fromstring(Path(filename).read_text())
        companion = Path(filename).with_suffix(".arc")
        if not companion.is_file():
            raise ValueError(f"XTD requires its ARC companion: {companion.name}.")
        from .exchange import read as read_exchange

        frames = read_exchange(str(companion), "arc", structure_class, index=None)
        nodes = list(root.iter("Atom3d"))
        bonds = list(root.iter("Bond"))
        if bonds:
            if not nodes or len(nodes) != frames[0].num_atoms:
                raise ValueError("Unsupported XTD atom/topology reference mapping.")
            ids = {node.get("ID"): i for i, node in enumerate(nodes)}
            orders, topology = {
                "Single": 1,
                "Double": 2,
                "Triple": 3,
                "Aromatic": 4,
            }, []
            for node in bonds:
                ends = node.get("Connects", "").split(",")
                if (
                    len(ends) != 2
                    or any(v not in ids for v in ends)
                    or node.get("Type", "Single") not in orders
                ):
                    raise ValueError("Unsupported XTD topology reference or bond type.")
                topology.append(
                    [ids[ends[0]], ids[ends[1]], orders[node.get("Type", "Single")]]
                )
            for frame in frames:
                if frame.atomic_species != frames[0].atomic_species:
                    raise ValueError(
                        "XTD trajectory atom identity changes between frames."
                    )
                frame.io_metadata["bonds"] = topology
    return select(frames, index)


def read_mol2(text, structure_class):
    """Function: Read explicit Tripos MOL2 molecules, types, charges and bonds.

    Args: text: MOL2 contents. structure_class: Core constructor.
    Returns: Ordered nonperiodic geometries with original atom IDs and bond orders.
    Usage: read_mol2(text, Structure).
    """
    from canvas.geometry.io.physical import label_to_symbol

    frames = []
    for record in re.split(r"(?m)^@<TRIPOS>MOLECULE\s*$", text)[1:]:
        sections = re.split(r"(?m)^@<TRIPOS>(\w+)\s*$", record)
        head = sections[0].strip().splitlines()
        if len(head) < 4:
            raise ValueError("Incomplete MOL2 molecule header.")
        count, nbonds = map(int, head[1].split()[:2])
        tables = {
            sections[i]: [
                r.split()
                for r in sections[i + 1].splitlines()
                if r.strip() and not r.startswith("#")
            ]
            for i in range(1, len(sections), 2)
        }
        if set(tables) - {"ATOM", "BOND", "SUBSTRUCTURE"}:
            raise ValueError(
                "Unsupported MOL2 section; no unsupported topology is discarded."
            )
        atoms, bonds = tables.get("ATOM", []), tables.get("BOND", [])
        if (
            count <= 0
            or len(atoms) != count
            or len(bonds) != nbonds
            or any(not 6 <= len(row) <= 9 for row in atoms)
        ):
            raise ValueError(
                "Incomplete MOL2 atom/bond table or unsupported atom fields."
            )
        ids = [int(row[0]) for row in atoms]
        if len(set(ids)) != count or any(v <= 0 for v in ids):
            raise ValueError("MOL2 atom IDs must be unique positive integers.")
        id_map = {value: i for i, value in enumerate(ids)}
        topology = []
        for row in bonds:
            if (
                len(row) != 4
                or int(row[1]) not in id_map
                or int(row[2]) not in id_map
                or row[3] not in ("1", "2", "3", "ar")
            ):
                raise ValueError("Unsupported MOL2 bond type or atom reference.")
            topology.append(
                [
                    id_map[int(row[1])],
                    id_map[int(row[2])],
                    4 if row[3] == "ar" else int(row[3]),
                ]
            )
        has_charges = [len(row) == 9 for row in atoms]
        if any(has_charges) and not all(has_charges):
            raise ValueError("MOL2 charges must be specified on every atom.")
        props = {
            "id": ids,
            "names": [row[1] for row in atoms],
            "atom_types": [row[5] for row in atoms],
        }
        if all(has_charges):
            props["charges"] = [number(row[8]) for row in atoms]
        if all(len(row) >= 8 for row in atoms):
            props.update(
                residue_ids=[int(row[6]) for row in atoms],
                residue_names=[row[7] for row in atoms],
            )
        metadata = {
            "name": head[0],
            "bonds": topology,
            "mol2_molecule_type": head[2],
            "mol2_charge_type": head[3],
            "mol2_substructures": tables.get("SUBSTRUCTURE", []),
        }
        from .molecular import _topology

        _topology(metadata, count)
        frames.append(
            structure_class(
                np.zeros((3, 3)),
                [label_to_symbol(row[5].split(".")[0]) for row in atoms],
                [[number(v) for v in row[2:5]] for row in atoms],
                coords_are_cartesian=True,
                pbc=False,
                site_properties=props,
                io_metadata=metadata,
            )
        )
    if not frames:
        raise ValueError("MOL2 contains no molecule records.")
    return frames
