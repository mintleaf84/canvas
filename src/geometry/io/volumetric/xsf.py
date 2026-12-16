"""XSF named DATAGRID blocks with sampling geometry independent of atoms."""

import json
from pathlib import Path
import numpy as np
from canvas.geometry.structures import Structure
from canvas.geometry.fields.volumetric_types import (
    GridGeometry,
    FieldChannel,
    FieldDataset,
)
from .common import numbers, canonical, format_values


def read(path, **options):
    """Function: Read all compatible DATAGRID blocks, rejecting different grids.
    Args: path: File; options: quantity/unit/pbc overrides.
    Returns: FieldDataset. Usage: read('fields.xsf').
    """
    lines = [
        line.strip() for line in Path(path).read_text().splitlines() if line.strip()
    ]
    meta = {}
    channels = {}
    geometry = None
    structure = None
    cell = None
    pbc = (False,) * 3
    if "CRYSTAL" in lines:
        pbc = (True,) * 3
    elif "SLAB" in lines:
        pbc = (True, True, False)
    elif "POLYMER" in lines:
        pbc = (True, False, False)
    for line in lines:
        if line.startswith("# ATOMKIT_FIELD "):
            meta = json.loads(line[16:])
    if "PRIMVEC" in lines:
        index = lines.index("PRIMVEC")
        cell = np.array([numbers(line) for line in lines[index + 1 : index + 4]])
        if cell.shape != (3, 3):
            raise ValueError("Invalid XSF lattice.")
    if "PRIMCOORD" in lines or "ATOMS" in lines:
        periodic = "PRIMCOORD" in lines
        index = lines.index("PRIMCOORD" if periodic else "ATOMS") + 1
        if periodic:
            count = int(lines[index].split()[0])
            index += 1
            records = lines[index : index + count]
        else:
            records = []
            while index < len(lines) and not lines[index].startswith(
                ("BEGIN", "END", "#")
            ):
                records.append(lines[index])
                index += 1
        symbols = []
        positions = []
        import periodictable

        for line in records:
            parts = line.split()
            if len(parts) < 4:
                raise ValueError("Truncated XSF atoms.")
            sym = (
                periodictable.elements[int(parts[0])].symbol
                if parts[0].isdigit()
                else parts[0]
            )
            symbols.append(sym)
            positions.append(numbers(" ".join(parts[1:4])))
        if periodic and len(records) != count:
            raise ValueError("Truncated XSF atoms.")
        if symbols:
            structure = Structure(
                meta.get(
                    "structure_lattice", cell if cell is not None else np.zeros((3, 3))
                ),
                symbols,
                positions,
                coords_are_cartesian=True,
            )
    index = 0
    while index < len(lines):
        line = lines[index]
        if not line.startswith(("BEGIN_DATAGRID_3D", "DATAGRID_3D")):
            index += 1
            continue
        prefix = "BEGIN_DATAGRID_3D" if line.startswith("BEGIN_") else "DATAGRID_3D"
        key = line[len(prefix) :].lstrip("_") or f"field_{len(channels)}"
        if key in channels:
            raise ValueError("Duplicate XSF channel ID.")
        if index + 5 >= len(lines):
            raise ValueError("Truncated XSF grid.")
        dims = tuple(int(x) for x in lines[index + 1].split())
        if len(dims) != 3 or min(dims) < 1:
            raise ValueError("Invalid XSF dimensions.")
        origin = numbers(lines[index + 2])
        span = np.array([numbers(line) for line in lines[index + 3 : index + 6]])
        if span.shape != (3, 3):
            raise ValueError("Invalid XSF spans.")
        steps = span / np.maximum(1, np.array(dims) - 1)[:, None]
        endpoints = tuple(meta.get("endpoint_inclusive", (True,) * 3))
        g = GridGeometry(
            dims[::-1],
            origin,
            steps,
            tuple(options.get("pbc", meta.get("pbc", pbc))),
            endpoints,
        )
        if geometry is not None and (
            g.shape_zyx != geometry.shape_zyx
            or not np.array_equal(g.origin_angstrom, geometry.origin_angstrom)
            or not np.array_equal(
                g.step_vectors_angstrom, geometry.step_vectors_angstrom
            )
        ):
            raise ValueError(
                "Different XSF channel geometry; import as separate datasets."
            )
        geometry = g
        index += 6
        records = []
        while index < len(lines) and not lines[index].startswith("END_DATAGRID_3D"):
            records.append(lines[index])
            index += 1
        if index == len(lines):
            raise ValueError("Missing XSF grid terminator.")
        values = numbers(" ".join(records))
        if values.size != np.prod(dims):
            raise ValueError("XSF value count mismatch.")
        info = meta.get("channels", {}).get(key, {})
        q = options.get("quantity") or info.get("quantity", "scalar_unknown")
        unit = options.get("unit") or info.get("unit", "unknown")
        values, unit = canonical(values.reshape(dims[::-1]), q, unit)
        channels[key] = FieldChannel(values, q, unit, {})
        index += 1
    if not channels:
        raise ValueError("Missing XSF DATAGRID.")
    return FieldDataset(
        structure,
        geometry,
        channels,
        next(iter(channels)),
        {"format": "xsf", "filename": str(path)},
        {},
    )


def to_string(dataset, **options):
    """Function: Serialize named scalar grids using their own spans.
    Args: dataset: Source; options: channels, allow_loss.
    Returns: Text and loss report. Usage: to_string(dataset).
    """
    d = dataset
    g = d.geometry
    s = d.structure
    selected = list(options.get("channels") or d.channels)
    if not selected:
        raise ValueError("No XSF channels selected.")
    if any(not k.replace("_", "").isalnum() for k in selected):
        raise ValueError(
            "XSF channel names require alphanumeric characters or underscores."
        )
    meta = {
        "channels": {
            k: {"quantity": d.channels[k].quantity, "unit": d.channels[k].unit}
            for k in selected
        },
        "endpoint_inclusive": list(g.endpoint_inclusive),
        "pbc": list(g.pbc),
    }
    if s is not None:
        meta["structure_lattice"] = s.lattice_vectors.tolist()
    lines = ["# ATOMKIT_FIELD " + json.dumps(meta, separators=(",", ":"))]
    if s is not None:
        labels = {
            (True, True, True): "CRYSTAL",
            (True, True, False): "SLAB",
            (True, False, False): "POLYMER",
            (False, False, False): "ATOMS",
        }
        if g.pbc not in labels:
            raise ValueError("XSF periodic axes require x,xy,xyz or none.")
        label = labels[g.pbc]
        lines.append(label)
        if label != "ATOMS":
            lines += (
                ["PRIMVEC"]
                + [" ".join(f"{v:.17g}" for v in row) for row in s.lattice_vectors]
                + ["PRIMCOORD", f"{s.num_atoms} 1"]
            )
        lines += [
            sym + " " + " ".join(f"{v:.17g}" for v in pos)
            for sym, pos in zip(s.atomic_species, s.cart_coords)
        ]
    lines += ["BEGIN_BLOCK_DATAGRID_3D", "atomkit_fields"]
    dims = g.shape_zyx[::-1]
    span = g.step_vectors_angstrom * np.maximum(1, np.array(dims) - 1)[:, None]
    for key in selected:
        lines += [
            "BEGIN_DATAGRID_3D_" + key,
            " ".join(map(str, dims)),
            " ".join(f"{v:.17g}" for v in g.origin_angstrom),
        ]
        lines += [" ".join(f"{v:.17g}" for v in row) for row in span]
        lines += [format_values(d.channels[key].values.ravel()), "END_DATAGRID_3D"]
    lines += ["END_BLOCK_DATAGRID_3D"]
    losses = [f"unselected channel: {k}" for k in d.channels if k not in selected]
    if any(d.source_format_data.get("augmentation", [])):
        losses.append("PAW augmentation is not representable in XSF")
        if not options.get("allow_loss", False):
            raise ValueError(losses[-1])
    return "\n".join(lines) + "\n", {
        "format": "xsf",
        "channels": selected,
        "losses": losses,
        "extensions": [
            "Atomkit comment preserves quantity, units, atomic cell and endpoint flags; generic readers may ignore it"
        ],
    }


def write(path, dataset, **options):
    """Function: Write validated XSF text. Args: path, dataset, options.
    Returns: Loss report. Usage: write('field.xsf', dataset).
    """
    text, report = to_string(dataset, **options)
    Path(path).write_text(text)
    report["omitted_channels"] = [
        key for key in dataset.channels if key not in report["channels"]
    ]
    return report
