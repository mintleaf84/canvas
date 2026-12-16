"""Separate ordered CIF records, explicit P1 magnetic CIF and PDBx models."""

from fractions import Fraction
from pathlib import Path
import re
import numpy as np
from .additional_readers import select
from .reliable_readers import number

READ_FORMATS = ("mcif", "mmcif")


def read(filename, format_name, structure_class, **options):
    """Function: Parse complete CIF blocks before record/model selection.

    Args: filename: CIF path. format_name: cif, mcif or mmcif.
        structure_class: Core constructor. **options: index=0/None, symmetry_tolerance.
    Returns: Ordered structures; unsupported occupancy or magnetic symmetry rejects.
    Usage: read(path, 'cif', Structure, index=None).
    """
    from .physical import space_operations
    from .structure_reader import StructureReader

    index = options.pop("index", 0)
    tolerance = options.pop("symmetry_tolerance", 1e-4)
    if options:
        raise ValueError(f"Unsupported {format_name} options: {sorted(options)}.")
    content=Path(filename).read_text(encoding="utf-8-sig")
    chunks=re.split(r"(?im)^data_([^\s]*)[^\n]*\n",content)
    if len(chunks)==1:
        chunks=["","",content]
    frames=[]
    for name,block in zip(chunks[1::2],chunks[2::2]):
        data=StructureReader._parse_cif_text(block)
        for key,values in data.items():
            if key.startswith(("_atom_site","_cell_")):
                def clean(value):
                    return re.sub(r"(?<=\d)\(\d+\)$","",str(value))
                data[key]=[clean(v) for v in values] if isinstance(values,list) else clean(values)
        if format_name == "cif" and any(
            key.startswith("_atom_site_moment") for key in data
        ):
            raise ValueError(
                "Magnetic CIF moment data requires the explicit mCIF reader; it cannot be discarded."
            )
        if format_name == "mmcif":
            frames.extend(read_pdbx(data, structure_class))
            continue
        if not any(key in data for key in ("_atom_site_fract_x", "_atom_site_cartn_x")):
            continue  # Nonstructural metadata blocks are not frames.
        for key in (
            "_atom_site_fract_x",
            "_atom_site_fract_y",
            "_atom_site_fract_z",
            "_atom_site_cartn_x",
            "_atom_site_cartn_y",
            "_atom_site_cartn_z",
        ):
            for value in data.get(key, []):
                number(str(value))
        if format_name == "mcif":
            check_magnetic_identity(data)
            data["_space_group_symop_operation_xyz"] = ["x,y,z"]
        elif not any(
            key in data
            for key in (
                "_symmetry_equiv_pos_as_xyz",
                "_space_group_symop_operation_xyz",
                "_space_group_symop.operation_xyz",
            )
        ):
            group = next((data[k] for k in ("_space_group_it_number","_symmetry_int_tables_number","_space_group_name_h-m_alt","_symmetry_space_group_name_h-m") if k in data),1)
            operations = []
            for rotation, translation in space_operations(group):
                expressions = []
                for row, shift in zip(rotation, translation):
                    terms = "".join(
                        ("+" if coef > 0 else "-")
                        + (str(abs(int(coef))) if abs(coef) != 1 else "")
                        + axis
                        for coef, axis in zip(row, "xyz")
                        if coef
                    )
                    if shift:
                        terms += "+" + str(
                            Fraction(float(shift)).limit_denominator(192)
                        )
                    expressions.append(terms.lstrip("+") or "0")
                operations.append(",".join(expressions))
            data["_space_group_symop_operation_xyz"] = operations
        frame = StructureReader._from_cif_block(
            filename,
            structure_class,
            symmetry_tolerance=tolerance,
            _cif_block=data,
            io_metadata={"cif_block": name},
        )
        if format_name == "mcif":
            attach_moments(frame, data)
        frames.append(frame)
    return select(frames, index)


def check_magnetic_identity(data):
    """Function: Bound magnetic CIF to explicit P1 records with identity operations.

    Args: data: Parsed CIF tags. Returns: None; nonidentity magnetic groups reject.
    Usage: check_magnetic_identity(tags).
    """
    for key, values in data.items():
        if "magn_operation" in key or "magn_centering" in key:
            values = values if isinstance(values, list) else [values]
            if any(
                str(value).replace(" ", "") not in ("x,y,z,+1", "x,y,z,1")
                for value in values
            ):
                raise ValueError(
                    "mCIF subset requires expanded P1 moments; magnetic symmetry expansion is unsupported."
                )
    for key in (
        "_space_group_it_number",
        "_space_group.it_number",
        "_symmetry_int_tables_number",
    ):
        if key in data and int(data[key]) != 1:
            raise ValueError("mCIF subset requires P1 explicitly expanded sites.")
    for key in ("_space_group_symop_operation_xyz", "_symmetry_equiv_pos_as_xyz"):
        values = data.get(key, ["x,y,z"])
        if isinstance(values, str):
            values = [values]
        if any(str(v).replace(" ", "") != "x,y,z" for v in values):
            raise ValueError("mCIF subset requires identity structural symmetry.")


def attach_moments(frame, data):
    """Function: Align explicit crystal-axis magnetic moments to unique site labels.

    Args: frame: Expanded P1 geometry. data: Magnetic CIF tags.
    Returns: None; stores source components in Bohr magnetons with basis metadata.
    Usage: attach_moments(frame, tags).
    """
    labels = data.get("_atom_site_label", [])
    moment_labels = data.get("_atom_site_moment.label", [])
    values = [data.get(f"_atom_site_moment.crystalaxis_{axis}", []) for axis in "xyz"]
    if (
        len(labels) != frame.num_atoms
        or len(set(labels)) != len(labels)
        or len(moment_labels) != len(set(moment_labels))
        or set(labels) != set(moment_labels)
        or any(len(v) != len(moment_labels) for v in values)
    ):
        raise ValueError("mCIF requires one moment for each unique P1 site label.")
    mapping = {label: i for i, label in enumerate(moment_labels)}
    moments = np.array(
        [[number(str(v[mapping[label]])) for v in values] for label in labels]
    )
    frame.add_site_property("magnetic_moment_crystal", moments)
    frame.io_metadata.update(
        magnetic_moment_basis="crystal-axis", magnetic_moment_unit="Bohr-magneton"
    )


def read_pdbx(data, structure_class):
    """Function: Extract PDBx Cartesian models with identifiers and full occupancies.

    Args: data: One PDBx block. structure_class: Core constructor.
    Returns: Nonperiodic listed models; biological/symmetry assemblies are not built.
    Usage: read_pdbx(tags, Structure).
    """
    required = ["_atom_site.type_symbol"] + [f"_atom_site.cartn_{a}" for a in "xyz"]
    if not all(key in data for key in required):
        return []
    count = len(data[required[0]])
    if not count or any(len(data[key]) != count for key in required):
        raise ValueError("Incomplete PDBx Cartesian atom table.")
    for key, values in data.items():
        if key.startswith("_atom_site.") and len(values) != count:
            raise ValueError("Misaligned PDBx atom-site columns.")
    occupancies = data.get("_atom_site.occupancy", [1.0] * count)
    if any(abs(number(str(v)) - 1.0) > 1e-8 for v in occupancies):
        raise ValueError("PDBx partial/mixed occupancy is unsupported.")
    if any(
        v not in (".", "?", "")
        for v in data.get("_atom_site.label_alt_id", ["."] * count)
    ):
        raise ValueError("PDBx alternate locations require an explicit disorder model.")
    models = data.get("_atom_site.pdbx_pdb_model_num", [1] * count)
    frames = []
    properties = {
        "id": "id",
        "label_atom_id": "names",
        "label_comp_id": "residue_names",
        "label_asym_id": "chain_id",
        "label_seq_id": "residue_ids",
        "b_iso_or_equiv": "b_factor",
    }
    for model in dict.fromkeys(models):
        indices = [i for i, value in enumerate(models) if value == model]
        props = {
            name: [data[f"_atom_site.{key}"][i] for i in indices]
            for key, name in properties.items()
            if f"_atom_site.{key}" in data
        }
        coords = [[number(str(data[key][i])) for key in required[1:]] for i in indices]
        symbols = [data[required[0]][i] for i in indices]
        from periodictable import elements

        for symbol in symbols:
            elements.symbol(symbol)
        frames.append(
            structure_class(
                np.zeros((3, 3)),
                symbols,
                coords,
                coords_are_cartesian=True,
                pbc=False,
                site_properties=props,
                io_metadata={
                    "pdbx_model": str(model),
                    "extraction": "listed-model-no-assembly",
                },
            )
        )
    return frames
