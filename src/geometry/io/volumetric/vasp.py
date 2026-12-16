"""VASP real-space grids with quantity-specific channels and PAW records."""

from pathlib import Path
from itertools import groupby
import re
import hashlib
import numpy as np
from canvas.geometry.structures import Structure
from canvas.geometry.fields.volumetric_types import (
    GridGeometry,
    FieldChannel,
    FieldDataset,
)


def _numbers(line):
    """Function: Read finite Fortran real tokens. Args: line: Text.
    Returns: Float list. Usage: _numbers('1D0 2.0').
    """
    try:
        values = [float(x.replace("D", "E").replace("d", "e")) for x in line.split()]
    except ValueError as exc:
        raise ValueError("Invalid VASP numeric record.") from exc
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite VASP values.")
    return values


def read(path, **options):
    """Function: Read typed VASP grids and unmodified augmentation records.
    Args: path: File; options: kind override, species for VASP4.
    Returns: FieldDataset. Usage: read('CHGCAR').
    """
    lines = Path(path).read_text().splitlines()
    if len(lines) < 9:
        raise ValueError("Truncated VASP header.")
    scale = np.array(_numbers(lines[1]))
    lattice = np.array([_numbers(line) for line in lines[2:5]])
    if lattice.shape != (3, 3) or scale.size not in (1, 3):
        raise ValueError("Invalid VASP lattice.")
    if scale.size == 1 and scale[0] < 0:
        scale = np.array([(abs(scale[0]) / abs(np.linalg.det(lattice))) ** (1 / 3)])
    if np.any(scale <= 0):
        raise ValueError("VASP scale must be positive after volume conversion.")
    lattice = lattice * scale
    tokens = lines[5].split()
    if all(re.fullmatch(r"\d+", t) for t in tokens):
        counts = list(map(int, tokens))
        species = options.get("species")
        index = 6
        if species is None:
            raise ValueError("VASP4 requires explicit species.")
    else:
        species = tokens
        counts = list(map(int, lines[6].split()))
        index = 7
    if len(species) != len(counts) or sum(counts) < 1:
        raise ValueError("Invalid VASP species counts.")
    selective = lines[index].strip().lower().startswith("s")
    if selective:
        index += 1
    cart = lines[index].strip().lower().startswith(("c", "k"))
    index += 1
    n = sum(counts)
    positions = np.array(
        [_numbers(" ".join(line.split()[:3])) for line in lines[index : index + n]]
    )
    fixed = None
    if selective:
        flags = [line.split()[3:6] for line in lines[index : index + n]]
        if any(
            len(row) != 3 or any(v.upper() not in ("T", "F") for v in row)
            for row in flags
        ):
            raise ValueError("Invalid selective dynamics flags.")
        fixed = np.array([[v.upper() == "F" for v in row] for row in flags])
    if positions.shape != (n, 3):
        raise ValueError("Truncated VASP positions.")
    index += n
    if cart:
        positions *= scale
    symbols = [s for s, c in zip(species, counts) for _ in range(c)]
    structure = Structure(
        lattice, symbols, positions, coords_are_cartesian=cart, fixed_atoms=fixed
    )
    blocks = []
    augmentations = []
    dims = None
    while index < len(lines):
        if not lines[index].strip():
            index += 1
            continue
        tokens = lines[index].split()
        if lines[index].strip().startswith("augmentation occupancies"):
            if not blocks:
                raise ValueError("Augmentation before grid.")
            count = int(tokens[-1])
            start = index
            index += 1
            values = []
            while len(values) < count and index < len(lines):
                values.extend(_numbers(lines[index]))
                index += 1
            if count < 0 or len(values) != count:
                raise ValueError("Truncated augmentation occupancies.")
            augmentations[-1].extend(lines[start:index])
            continue
        if len(tokens) != 3 or not all(re.fullmatch(r"\d+", t) for t in tokens):
            raise ValueError("Unexpected VASP block record.")
        current = tuple(map(int, tokens))
        index += 1
        if min(current) <= 0 or (dims is not None and current != dims):
            raise ValueError("Inconsistent VASP grid dimensions.")
        dims = current
        values = []
        count = int(np.prod(dims))
        while len(values) < count and index < len(lines):
            values.extend(_numbers(lines[index]))
            index += 1
        if len(values) != count:
            raise ValueError("Truncated or excess VASP grid values.")
        blocks.append(np.array(values).reshape(dims[::-1]))
        augmentations.append([])
    if len(blocks) not in (1, 2, 4):
        raise ValueError("VASP requires one, two or four grid blocks.")
    kind = options.get("kind") or Path(path).name.upper()
    kind = next(
        (
            k
            for k in ("LOCPOT", "ELFCAR", "AECCAR", "PARCHG", "CHGCAR", "CHG")
            if k in kind.upper()
        ),
        None,
    )
    if kind is None:
        raise ValueError("Specify VASP field kind for an ambiguous filename.")
    density = kind not in ("LOCPOT", "ELFCAR")
    quantity = (
        "electron_density"
        if density
        else ("elf" if kind == "ELFCAR" else "potential_energy")
    )
    unit = (
        "electron/angstrom^3"
        if density
        else ("dimensionless" if kind == "ELFCAR" else "eV")
    )
    keys = (
        ["total"]
        if len(blocks) == 1
        else (
            ["total", "diff"]
            if density and len(blocks) == 2
            else (
                ["total", "mx", "my", "mz"]
                if density
                else (
                    ["up", "down"] if len(blocks) == 2 else ["scalar", "bx", "by", "bz"]
                )
            )
        )
    )
    if kind == "ELFCAR" and len(blocks) == 4:
        raise ValueError("Noncollinear ELF is not a supported VASP variant.")
    channels = {}
    for key, block in zip(keys, blocks):
        q = (
            quantity
            if key not in ("diff", "mx", "my", "mz")
            else "magnetization_density"
        )
        u = unit if q != "magnetization_density" else "mu_B/angstrom^3"
        channels[key] = FieldChannel(
            block / structure.volume if density else block, q, u, {"vasp_kind": kind}
        )
    geometry = GridGeometry(
        dims[::-1],
        np.zeros(3),
        lattice / np.array(dims)[:, None],
        (True,) * 3,
        (False,) * 3,
    )
    return FieldDataset(
        structure,
        geometry,
        channels,
        keys[0],
        {"format": "vasp", "filename": str(path)},
        {
            "kind": kind,
            "augmentation": augmentations,
            "original_species": symbols,
            "original_lattice": lattice.tolist(),
            "original_frac_coords": structure.frac_coords.tolist(),
            "grid_hashes": {
                k: hashlib.sha256(c.values.tobytes()).hexdigest()
                for k, c in channels.items()
            },
        },
    )


def to_string(dataset, **options):
    """Function: Validate and serialize VASP grids before touching a destination.
    Args: dataset: Typed source; options: kind, channels, require_restart.
    Returns: Text and loss report. Usage: to_string(dataset).
    """
    d = dataset
    s = d.structure
    g = d.geometry
    kind = options.get("kind", d.source_format_data.get("kind"))
    if kind is None:
        q = d.channels[d.primary_channel].quantity
        kind = {
            "electron_density": "CHG",
            "elf": "ELFCAR",
            "potential_energy": "LOCPOT",
        }.get(q)
    if kind is None or s is None:
        raise ValueError("VASP export requires structure and explicit field kind.")
    if (
        not all(g.pbc)
        or any(g.endpoint_inclusive)
        or not np.allclose(g.origin_angstrom, 0)
        or not np.allclose(g.span_vectors, s.lattice_vectors)
    ):
        raise ValueError("VASP requires zero-origin periodic cell-aligned geometry.")
    selected = list(options.get("channels") or d.channels)
    density = kind not in ("LOCPOT", "ELFCAR")
    allowed = (
        [["total"], ["total", "diff"], ["total", "mx", "my", "mz"]]
        if density
        else [["total"], ["up", "down"], ["scalar", "bx", "by", "bz"]]
    )
    if kind == "ELFCAR":
        allowed = [["total"], ["up", "down"]]
    if selected not in allowed:
        raise ValueError("Unsupported VASP channel layout.")
    expected = (
        "electron_density"
        if density
        else "elf" if kind == "ELFCAR" else "potential_energy"
    )
    for key in selected:
        c = d.channels[key]
        q = "magnetization_density" if density and key != "total" else expected
        unit = {
            "electron_density": "electron/angstrom^3",
            "magnetization_density": "mu_B/angstrom^3",
            "elf": "dimensionless",
            "potential_energy": "eV",
        }[q]
        if c.quantity != q or c.unit != unit:
            raise ValueError("VASP quantity/unit mismatch.")
    losses = [f"unselected channel: {k}" for k in d.channels if k not in selected]
    aug = d.source_format_data.get("augmentation", [[] for _ in selected])
    original = d.source_format_data
    if any(aug) and (
        s.atomic_species != original.get("original_species")
        or not np.array_equal(
            s.lattice_vectors, np.asarray(original.get("original_lattice"))
        )
        or not np.allclose(s.frac_coords, original.get("original_frac_coords"))
    ):
        raise ValueError("Cannot reuse augmentation after structural edits.")
    if any(aug) and any(
        hashlib.sha256(c.values.tobytes()).hexdigest()
        != original.get("grid_hashes", {}).get(k)
        for k, c in d.channels.items()
    ):
        raise ValueError("Cannot reuse augmentation after grid edits.")
    if options.get("require_restart") and (
        kind != "CHGCAR" or len(aug) != len(selected) or not all(aug) or losses
    ):
        raise ValueError(
            "Complete CHGCAR restart export requires augmentation for every channel."
        )
    if density and not all(aug):
        losses.append("PAW augmentation unavailable; grid-only export")
    runs = [(key, len(list(group))) for key, group in groupby(s.atomic_species)]
    lines = ["Atomkit " + kind, "1.0"] + [
        " ".join(f"{x:.17g}" for x in v) for v in s.lattice_vectors
    ]
    lines += [" ".join(k for k, _ in runs), " ".join(str(n) for _, n in runs)]
    if s.fixed_atoms is not None:
        lines.append("Selective dynamics")
    lines.append("Direct")
    for i, row in enumerate(s.frac_coords):
        line = " ".join(f"{x:.17g}" for x in row)
        if s.fixed_atoms is not None:
            line += " " + " ".join("F" if v else "T" for v in s.fixed_atoms[i])
        lines.append(line)
    lines += [""]
    all_keys = list(d.channels)
    for key in selected:
        lines.append(" ".join(str(n) for n in g.shape_zyx[::-1]))
        values = d.channels[key].values * (s.volume if density else 1)
        flat = values.ravel()
        lines += [
            " ".join(f"{v:.17E}" for v in flat[i : i + 5])
            for i in range(0, flat.size, 5)
        ]
        index = all_keys.index(key)
        if index < len(aug):
            lines += aug[index]
        lines.append("")
    return "\n".join(lines), {"format": "vasp", "channels": selected, "losses": losses}


def write(path, dataset, **options):
    """Function: Write validated VASP text. Args: path, dataset, options.
    Returns: Loss report. Usage: write('CHG', dataset).
    """
    text, report = to_string(dataset, **options)
    Path(path).write_text(text)
    report["omitted_channels"] = [
        key for key in dataset.channels if key not in report["channels"]
    ]
    return report
