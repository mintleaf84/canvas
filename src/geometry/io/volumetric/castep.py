"""CASTEP formatted density grids with indexed records and explicit header units."""

from pathlib import Path
import re
import numpy as np
from canvas.geometry.fields.volumetric_types import (
    GridGeometry,
    FieldChannel,
    FieldDataset,
)
from .common import numbers


def read(path, **options):
    """Read den_fmt/chdiff_fmt in electrons per cell; validate complete index coverage."""
    lines = Path(path).read_text().splitlines()
    if not lines or lines[0].strip() != "BEGIN header":
        raise ValueError("Missing CASTEP BEGIN header.")
    ends = [i for i, s in enumerate(lines) if s.strip().startswith("END header")]
    if len(ends) != 1:
        raise ValueError("Missing CASTEP END header.")
    end = ends[0]
    data_start = end + 1
    definition = lines[end]
    unit_signature = "electrons/grid_point*numberofgrid_points"
    # CASTEP wraps this definition even in the middle of 'number'.
    while unit_signature not in re.sub(r"\s+", "", definition):
        if data_start >= len(lines):
            break
        continuation = lines[data_start].strip()
        if continuation and not continuation[0].isalpha():
            break
        definition += continuation
        data_start += 1
    header = lines[:data_start]
    try:
        start = next(i for i, s in enumerate(header) if "Real Lattice(A)" in s) + 1
        lattice = np.array(
            [
                numbers(s.split("a =")[0].split("b =")[0].split("c =")[0])[:3]
                for s in header[start : start + 3]
            ]
        )
        nspin = int(next(s.split("!")[0] for s in header if "! nspins" in s))
        dims = numbers(next(s.split("!")[0] for s in header if "! fine FFT grid" in s))
    except (StopIteration, ValueError) as exc:
        raise ValueError("Missing CASTEP grid/lattice header.") from exc
    if len(dims) != 3 or np.any(dims != dims.astype(int)) or min(dims) < 1:
        raise ValueError("Invalid CASTEP grid dimensions.")
    if nspin not in (1, 2):
        raise ValueError("CASTEP spin layout not validated.")
    if unit_signature not in re.sub(r"\s+", "", definition):
        raise ValueError("Unsupported CASTEP density units.")
    labels = re.search(r'"<a b c>\s+([^"]+)"', definition)
    columns = labels.group(1).lower().split() if labels else []
    if columns != (["charge"] if nspin == 1 else ["charge", "spin"]):
        raise ValueError("Unsupported or ambiguous CASTEP density/spin column labels.")
    nx, ny, nz = map(int, dims)
    rows = [s for s in lines[data_start:] if s.strip()]
    if len(rows) != nx * ny * nz:
        raise ValueError("CASTEP grid count mismatch / missing records.")
    data = np.empty((nspin, nz, ny, nx))
    seen = set()
    for line in rows:
        row = numbers(line)
        if len(row) != 3 + nspin or np.any(row[:3] != row[:3].astype(int)):
            raise ValueError("Invalid CASTEP indexed record.")
        i, j, k = map(int, row[:3])
        key = (i, j, k)
        if not (1 <= i <= nx and 1 <= j <= ny and 1 <= k <= nz):
            raise ValueError("CASTEP index out of range.")
        if key in seen:
            raise ValueError("Duplicate CASTEP grid index.")
        seen.add(key)
        data[:, k - 1, j - 1, i - 1] = row[3:]
    volume = abs(np.linalg.det(lattice))
    g = GridGeometry(
        (nz, ny, nx), np.zeros(3), lattice / dims[:, None], (True,) * 3, (False,) * 3
    )
    difference = (
        options.get("kind", Path(path).suffix.lstrip(".")).lower() == "chdiff_fmt"
    )
    channels = {
        "total": FieldChannel(
            data[0] / volume,
            "density_difference" if difference else "electron_density",
            "electron/angstrom^3",
            {},
        )
    }
    if nspin == 2:
        channels["diff"] = FieldChannel(
            data[1] / volume, "magnetization_density", "mu_B/angstrom^3", {}
        )
    return FieldDataset(
        options.get("structure"),
        g,
        channels,
        "total",
        {
            "format": "castep-formatted",
            "filename": str(path),
            "structure_source": (
                "explicit" if options.get("structure") is not None else "absent"
            ),
        },
        {"header": header},
    )
