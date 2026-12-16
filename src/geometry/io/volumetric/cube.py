"""Cube scalar grids, interleaved channels and orbital labels without truncation."""

import json
import re
from pathlib import Path
import numpy as np
from canvas.geometry.structures import Structure
from canvas.geometry.fields.volumetric_types import (
    GridGeometry,
    FieldChannel,
    FieldDataset,
)
from .common import BOHR, numbers, canonical, format_values


def read(path, **options):
    """Function: Read Cube records with explicit quantity/unit overrides.
    Args: path: File; options: quantity, unit, pbc.
    Returns: All channels on their original grid. Usage: read('density.cube').
    """
    lines = Path(path).read_text().splitlines()
    if len(lines) < 6:
        raise ValueError("Truncated Cube header.")
    header = numbers(lines[2])
    if len(header) not in (4, 5) or header[0] != int(header[0]):
        raise ValueError("Invalid Cube atom record.")
    nat = int(header[0])
    nval = int(header[4]) if len(header) == 5 else 1
    if nval < 1 or (len(header) == 5 and nval != header[4]):
        raise ValueError("Invalid Cube NVAL.")
    vectors = np.array([numbers(line) for line in lines[3:6]])
    if vectors.shape != (3, 4) or any(n != int(n) or n == 0 for n in vectors[:, 0]):
        raise ValueError("Invalid Cube dimensions.")
    negative = vectors[:, 0] < 0
    if negative.any() and not negative.all():
        raise ValueError("Mixed Cube length unit conventions.")
    scale = 1.0 if negative.all() else BOHR
    dims = abs(vectors[:, 0]).astype(int)
    origin = header[1:4] * scale
    steps = vectors[:, 1:] * scale
    atoms = []
    coords = []
    nuclear = []
    index = 6
    for _ in range(abs(nat)):
        if index >= len(lines):
            raise ValueError("Truncated Cube atoms.")
        row = numbers(lines[index])
        index += 1
        if len(row) != 5 or row[0] != int(row[0]) or not 1 <= row[0] <= 118:
            raise ValueError("Invalid Cube atom.")
        import periodictable

        atoms.append(periodictable.elements[int(row[0])].symbol)
        nuclear.append(float(row[1]))
        coords.append(row[2:] * scale)
    labels = []
    if nat < 0:
        label_tokens = []
        required = None
        while required is None or len(label_tokens) < required + 1:
            if index >= len(lines):
                raise ValueError("Truncated Cube orbital labels.")
            tokens = lines[index].split()
            index += 1
            try:
                label_tokens.extend(int(t) for t in tokens)
            except ValueError as exc:
                raise ValueError("Invalid orbital label.") from exc
            if label_tokens:
                required = label_tokens[0]
            if required is not None and required < 1:
                raise ValueError("Invalid label count.")
        if len(label_tokens) != required + 1 or (nval != 1 and nval != required):
            raise ValueError("Inconsistent Cube label count.")
        labels = label_tokens[1:]
        nval = required
    values = numbers(" ".join(lines[index:]))
    if values.size != int(np.prod(dims)) * nval:
        raise ValueError("Cube grid value count mismatch.")
    axes = re.findall(r"(?:OUTER|MIDDLE|INNER) LOOP:\s*([XYZ])", lines[1].upper())
    order = ["XYZ".index(a) for a in axes] if axes else [0, 1, 2]
    if sorted(order) != [0, 1, 2]:
        raise ValueError("Invalid Cube loop axes.")
    raw = values.reshape(tuple(dims[order]) + (nval,))
    meta = {}
    if lines[0].startswith("ATOMKIT_FIELD "):
        meta = json.loads(lines[0][14:])
    entries = meta.get("channels", [])
    if entries and len(entries) != nval:
        raise ValueError("Cube channel metadata mismatch.")
    channels = {}
    for i in range(nval):
        info = entries[i] if entries else {}
        key = info.get("id", f"orbital_{labels[i]}" if labels else f"field_{i}")
        if key in channels:
            raise ValueError("Duplicate Cube channel ID.")
        quantity = options.get("quantity") or info.get(
            "quantity", "orbital" if labels else "scalar_unknown"
        )
        unit = options.get("unit") or info.get("unit", "unknown")
        array = raw[..., i].transpose(tuple(np.argsort(order))).transpose(2, 1, 0)
        array, unit = canonical(array, quantity, unit)
        channels[key] = FieldChannel(
            array, quantity, unit, {"orbital_id": labels[i]} if labels else {}
        )
    geometry = GridGeometry(
        tuple(dims[::-1]),
        origin,
        steps,
        tuple(options.get("pbc", meta.get("pbc", (False,) * 3))),
        (False,) * 3,
    )
    structure = (
        Structure(
            meta.get("structure_lattice", steps * dims[:, None]),
            atoms,
            np.array(coords),
            coords_are_cartesian=True,
        )
        if atoms
        else None
    )
    return FieldDataset(
        structure,
        geometry,
        channels,
        next(iter(channels)),
        {
            "format": "cube",
            "filename": str(path),
            "pbc_source": (
                "option/comment"
                if "pbc" in options or meta
                else "unspecified_assumed_nonperiodic"
            ),
        },
        {"cube_labels": labels, "nuclear_charges": nuclear},
    )


def to_string(dataset, **options):
    """Function: Serialize scalar Cube channels and declared sampling metadata.
    Args:
        dataset: FieldDataset with ZYX channel arrays and explicit sampling geometry.
        **options: channels optionally selects channel IDs; allow_loss=True permits
            unsupported endpoint or augmentation metadata with an explicit loss report.
    Returns:
        tuple[str, dict]: Owned text and export report. No input arrays, units,
        geometry or metadata are modified.
    Raises:
        ValueError: Selected channels or geometry cannot be represented, or a
            declared non-channel loss is present without allow_loss.
        KeyError: A selected channel ID does not exist.
    Notes:
        BOHR is the Bohr radius in angstrom. Density conversion is
        rho_bohr^-3 = rho_angstrom^-3 * BOHR**3. The multiplication promotes
        float32 input to float64 before formatting; it does not recover precision
        already absent from the input. Scalar text uses the shared format_values.
    Usage:
        import numpy as np
        from canvas.geometry.structures.model import Structure
        from canvas.geometry.fields.volumetric_field import VolumetricData
        from canvas.geometry.io.volumetric.cube import to_string
        host = Structure(np.eye(3), ['H'], [[0., 0., 0.]])
        field = VolumetricData(host, np.ones((2, 3, 4), dtype=np.float32))
        text, report = to_string(field.to_dataset())
    """
    d = dataset
    g = d.geometry
    selected = list(options.get("channels") or d.channels)
    arrays = []
    entries = []
    for key in selected:
        c = d.channels[key]
        values = c.values
        unit = c.unit
        density = {
            "electron/angstrom^3": "electron/bohr^3",
            "e/angstrom^3": "e/bohr^3",
            "mu_B/angstrom^3": "mu_B/bohr^3",
        }
        if unit in density:
            # Perform physical-unit conversion in float64 even for legacy float32
            # grids without changing c.values. Since BOHR has unit angstrom/bohr,
            # rho_bohr^-3 = rho_angstrom^-3 * BOHR**3. Weak scalar promotion
            # would otherwise round the product back to float32 before formatting.
            values = np.asarray(values, dtype=np.float64) * BOHR**3
            unit = density[unit]
        arrays.append(values.transpose(2, 1, 0))
        entries.append({"id": key, "quantity": c.quantity, "unit": unit})
    if not selected:
        raise ValueError("No Cube channels selected.")
    labels = [d.channels[k].metadata.get("orbital_id") for k in selected]
    has_labels = all(v is not None for v in labels)
    n = d.structure.num_atoms if d.structure is not None else 0
    if has_labels and n == 0:
        raise ValueError("Orbital Cube labels require atoms.")
    meta = {"channels": entries, "pbc": list(g.pbc)}
    if d.structure is not None:
        meta["structure_lattice"] = d.structure.lattice_vectors.tolist()
    lines = [
        "ATOMKIT_FIELD " + json.dumps(meta, separators=(",", ":")),
        "OUTER LOOP: X, MIDDLE LOOP: Y, INNER LOOP: Z",
    ]
    lines.append(
        f"{-n if has_labels else n} "
        + " ".join(f"{v:.17g}" for v in g.origin_angstrom / BOHR)
        + f" {len(selected)}"
    )
    for ngrid, step in zip(g.shape_zyx[::-1], g.step_vectors_angstrom):
        lines.append(str(ngrid) + " " + " ".join(f"{v:.17g}" for v in step / BOHR))
    if d.structure is not None:
        import periodictable

        nuclear = d.source_format_data.get("nuclear_charges", [])
        for i, (symbol, coord) in enumerate(
            zip(d.structure.atomic_species, d.structure.cart_coords)
        ):
            z = periodictable.elements.symbol(symbol).number
            lines.append(
                f"{z} {nuclear[i] if len(nuclear)==n else 0:.17g} "
                + " ".join(f"{v:.17g}" for v in coord / BOHR)
            )
    if has_labels:
        lines.append(str(len(labels)) + " " + " ".join(str(int(v)) for v in labels))
    lines.append(format_values(np.stack(arrays, axis=-1).ravel()))
    losses = [f"unselected channel: {k}" for k in d.channels if k not in selected]
    if any(g.endpoint_inclusive):
        losses.append("Cube does not encode inclusive endpoint conventions")
    if any(d.source_format_data.get("augmentation", [])):
        losses.append("PAW augmentation is not representable in Cube")
    if (
        losses
        and not options.get("allow_loss", False)
        and any(not x.startswith("unselected") for x in losses)
    ):
        raise ValueError("; ".join(losses))
    return "\n".join(lines) + "\n", {
        "format": "cube",
        "channels": selected,
        "losses": losses,
        "extensions": [
            "Atomkit comment stores quantity, unit, PBC and atomic cell; generic Cube readers may ignore it"
        ],
    }


def write(path, dataset, **options):
    """Function: Write validated Cube text. Args: path, dataset, options.
    Returns: Loss report. Usage: write('field.cube', dataset).
    """
    text, report = to_string(dataset, **options)
    Path(path).write_text(text)
    report["omitted_channels"] = [
        key for key in dataset.channels if key not in report["channels"]
    ]
    return report
