"""PDB listed models with explicit boundaries and aligned atom identifiers."""

from pathlib import Path
import numpy as np
from .additional_readers import select
from .reliable_readers import number


def read_pdb(filename, structure_class, vacuum=15.0, index=0):
    """Function: Parse every PDB model atom record without silently skipping damage.

    Args: filename: PDB file. structure_class: Core constructor.
        vacuum: Existing molecular box margin in angstrom. index: Frame or None.
    Returns: Listed models with full occupancies; no assembly or bond-order guessing.
    Usage: read_pdb(path, Structure, index=None).
    """
    from canvas.geometry.io.physical import cellpar_to_cell
    from periodictable import elements
    from .structure_reader import StructureReader

    cell, frames, rows, model, active, connects = None, [], [], None, False, []

    def finish():
        """Function: Construct a complete listed PDB model with aligned atom fields.

        Args: None; captures current rows/cell. Returns: One validated structure.
        Usage: finish().
        """
        if not rows:
            raise ValueError("PDB model contains no atoms.")
        ids = [row["id"] for row in rows]
        if len(set(ids)) != len(ids):
            raise ValueError("PDB model contains duplicate atom IDs.")
        coords = np.array([row["coords"] for row in rows])
        metadata = {
            "source_format": "pdb",
            "extraction": "listed-model-no-assembly",
            "pdb_model": model,
        }
        lattice = cell
        if lattice is None:
            lattice, shifted, _ = StructureReader._center_and_box_molecule(
                coords, vacuum
            )
            metadata["coordinate_translation"] = (shifted[0] - coords[0]).tolist()
            coords = shifted
        props = {
            key: [row[key] for row in rows]
            for key in (
                "id",
                "names",
                "residue_names",
                "residue_ids",
                "chain_id",
                "b_factor",
                "occupancy",
                "formal_charges",
            )
        }
        return structure_class(
            lattice,
            [row["symbol"] for row in rows],
            coords,
            coords_are_cartesian=True,
            pbc=cell is not None,
            site_properties=props,
            io_metadata=metadata,
        )

    for line in Path(filename).read_text().splitlines():
        key = line[:6].strip()
        if key == "CRYST1":
            if cell is not None or rows or frames:
                raise ValueError("PDB requires a single cell before atom models.")
            pars = [
                number(line[a:b])
                for a, b in ((6, 15), (15, 24), (24, 33), (33, 40), (40, 47), (47, 54))
            ]
            cell = cellpar_to_cell(pars)
            if (
                min(pars[:3]) <= 0
                or not np.isfinite(cell).all()
                or abs(np.linalg.det(cell)) < 1e-14
            ):
                raise ValueError("Invalid PDB CRYST1 cell.")
        elif key == "MODEL":
            if active or rows:
                raise ValueError(
                    "PDB models must be explicitly closed before another model."
                )
            model, active = line[10:14].strip(), True
        elif key == "ENDMDL":
            if not active:
                raise ValueError("Unexpected PDB ENDMDL.")
            frames.append(finish())
            rows, active = [], False
        elif key in ("ATOM", "HETATM"):
            if frames and not active:
                raise ValueError("PDB atoms outside a declared model.")
            if line[16:17].strip():
                raise ValueError(
                    "PDB alternate atom locations require an explicit disorder model."
                )
            occupancy = number(line[54:60]) if line[54:60].strip() else 1.0
            if abs(occupancy - 1.0) > 1e-8:
                raise ValueError("PDB partial occupancy is unsupported.")
            symbol = line[76:78].strip().capitalize()
            if not symbol:
                atom_name = line[12:16]
                symbol = (
                    atom_name.strip().lstrip("0123456789")[0]
                    if atom_name.startswith(" ") or atom_name[:1].isdigit()
                    else atom_name[:2].strip().capitalize()
                )
            elements.symbol(symbol)
            charge = line[78:80].strip()
            if charge and (
                len(charge) != 2 or charge[1] not in "+-" or not charge[0].isdigit()
            ):
                raise ValueError("Unsupported PDB formal charge.")
            rows.append(
                {
                    "symbol": symbol,
                    "coords": [
                        number(line[a:b]) for a, b in ((30, 38), (38, 46), (46, 54))
                    ],
                    "id": int(line[6:11]),
                    "names": line[12:16].strip(),
                    "residue_names": line[17:20].strip(),
                    "residue_ids": line[22:27].strip(),
                    "chain_id": line[21:22],
                    "occupancy": occupancy,
                    "b_factor": number(line[60:66]) if line[60:66].strip() else 0.0,
                    "formal_charges": (
                        int(charge[0]) * (1 if charge[1] == "+" else -1)
                        if charge
                        else 0
                    ),
                }
            )
        elif key == "CONECT":
            connects.append(
                [
                    int(line[i : i + 5])
                    for i in range(6, len(line), 5)
                    if line[i : i + 5].strip()
                ]
            )
    if active:
        raise ValueError("Truncated PDB model is missing ENDMDL.")
    if rows:
        frames.append(finish())
    for frame in frames:
        ids = set(frame.site_properties["id"])
        if any(any(value not in ids for value in record) for record in connects):
            raise ValueError("PDB CONECT references missing atoms in a model.")
        if connects:
            frame.io_metadata["pdb_conect"] = connects
    return select(frames, index)
