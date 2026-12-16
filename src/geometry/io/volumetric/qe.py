"""QE formatted filplot density import, per Modules/plot_io.f90.

Native writing and unverified Bravais lattices are deliberately unsupported.
"""

from pathlib import Path
import numpy as np
from canvas.geometry.structures import Structure
from canvas.geometry.fields.volumetric_types import (
    GridGeometry,
    FieldChannel,
    FieldDataset,
)
from .common import BOHR, numbers, canonical


def read(path, **options):
    """Read a complete filplot record; strip FFT storage padding, never pad data."""
    lines = Path(path).read_text().splitlines()
    if len(lines) < 5:
        raise ValueError("Truncated QE filplot lattice/header.")
    dims = numbers(lines[1])
    if len(dims) != 8 or np.any(dims != dims.astype(int)):
        raise ValueError("Invalid QE grid header.")
    nxp, nyp, nzp, nx, ny, nz, nat, ntyp = map(int, dims)
    if (
        min(nxp, nyp, nzp, nx, ny, nz) < 1
        or nx > nxp
        or ny > nyp
        or nz > nzp
        or min(nat, ntyp) < 0
    ):
        raise ValueError("Invalid QE grid dimensions.")
    cell = numbers(lines[2])
    if len(cell) != 7 or cell[0] != int(cell[0]) or cell[1] <= 0:
        raise ValueError("Invalid QE celldm record.")
    ibrav = int(cell[0])
    a = cell[1] * BOHR
    index = 3
    if ibrav == 0:
        lattice = np.array([numbers(row) for row in lines[index : index + 3]]) * a
        index += 3
    elif ibrav == 1:
        lattice = np.eye(3) * a
    elif ibrav == 2:
        lattice = np.array([[-1, 0, 1], [0, 1, 1], [-1, 1, 0]]) * a / 2
    elif ibrav == 3:
        lattice = np.array([[1, 1, 1], [-1, 1, 1], [-1, -1, 1]]) * a / 2
    else:
        raise ValueError(f"QE ibrav={ibrav} not validated; supply ibrav=0 filplot.")
    if lattice.shape != (3, 3):
        raise ValueError("Missing QE lattice vectors.")
    if len(lines) <= index:
        raise ValueError("Truncated QE plot header.")
    plot = numbers(lines[index])
    index += 1
    if len(plot) != 4 or plot[-1] != int(plot[-1]):
        raise ValueError("Invalid QE plot_num header.")
    plot_num = int(plot[-1])
    if plot_num not in (0, 17, 21, 6):
        raise ValueError(
            "This QE adapter supports density plot_num 0,17,21 and magnetization 6 only."
        )
    species = {}
    source_species = []
    for n in range(ntyp):
        if index >= len(lines):
            raise ValueError("Truncated QE species.")
        row = lines[index].split()
        index += 1
        if len(row) != 3 or int(row[0]) != n + 1:
            raise ValueError("Invalid QE species record.")
        species[n + 1] = row[1]
        source_species.append(row)
    symbols = []
    positions = []
    for n in range(nat):
        if index >= len(lines):
            raise ValueError("Truncated QE atoms.")
        row = numbers(lines[index])
        index += 1
        if (
            len(row) != 5
            or row[0] != n + 1
            or row[4] != int(row[4])
            or int(row[4]) not in species
        ):
            raise ValueError("Invalid QE atom record.")
        symbols.append(species[int(row[4])])
        positions.append(row[1:4] * a)
    raw = numbers(" ".join(lines[index:]))
    if raw.size != nxp * nyp * nz:
        raise ValueError("QE grid count mismatch / Truncated data.")
    raw = raw.reshape(nz, nyp, nxp)[:, :ny, :nx]
    q = "magnetization_density" if plot_num == 6 else "electron_density"
    values, unit = canonical(
        raw, q, "mu_B/bohr^3" if plot_num == 6 else "electron/bohr^3"
    )
    g = GridGeometry(
        (nz, ny, nx),
        np.zeros(3),
        lattice / np.array([nx, ny, nz])[:, None],
        (True,) * 3,
        (False,) * 3,
    )
    structure = (
        Structure(lattice, symbols, np.array(positions) @ np.linalg.inv(lattice))
        if nat
        else None
    )
    key = "diff" if plot_num == 6 else "total"
    return FieldDataset(
        structure,
        g,
        {key: FieldChannel(values, q, unit, {"plot_num": plot_num})},
        key,
        {
            "format": "qe-filplot",
            "filename": str(path),
            "unit_source": "QE pp density atomic units",
        },
        {
            "title": lines[0],
            "header": lines[:index],
            "species": source_species,
            "storage_shape": [nxp, nyp, nzp],
        },
    )
