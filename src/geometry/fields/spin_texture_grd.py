"""Read the reciprocal spin grids written by VASPKIT tasks 652 and 653."""

import math
import re

import numpy as np


def spin_grid_dimension(header: str) -> int:
    """Recognize the VASPKIT grid signature together with the three spin columns."""
    if not any(f"s{axis}:" in header for axis in "xyz"):
        return 0
    if "#VASPKIT 2D GRID DATA" in header:
        return 2
    return 3 if "#VASPKIT 3D GRID DATA" in header else 0


def read_spin_grid(text: str, dimensions: int):
    """Return shape, one-based band, reciprocal rows and samples in file order.

    The samples are Cartesian k (Å⁻¹), E−E_F (eV), and signed Cartesian spin
    (ℏ/2). The last grid axis varies fastest in both ordinary and Γ-centered files.
    """
    lines = text.splitlines()
    header = [line.strip() for line in lines if line.lstrip().startswith("#")]
    properties = [line.split(":", 1)[1] for line in header if line.startswith("#Properties:")]
    expected = [f"k{axis}:1:1/angstrom" for axis in "xyz"[:dimensions]]
    expected += ["energy:1:ev", *(f"s{axis}:1:hbar/2" for axis in "xyz")]
    if len(properties) != 1 or [item.strip().lower() for item in properties[0].split(",")] != expected:
        raise ValueError("Invalid VASPKIT spin texture #Properties columns or units")
    dimensions_line = [line for line in header if line.startswith("#Dimensions:")]
    if len(dimensions_line) != 1:
        raise ValueError("Expected one VASPKIT spin texture dimensions line")
    counts = dict(re.findall(r"(nx|ny|nz|iband)\s*=\s*([0-9]+)\b", dimensions_line[0]))
    shape = tuple(int(counts.get("n" + axis, 0)) for axis in "xyz"[:dimensions])
    band = int(counts.get("iband", 0))
    if min(shape) < 2 or not band:
        raise ValueError("Invalid VASPKIT spin texture dimensions or band")
    basis_rows = [re.fullmatch(r"#BASIS_V([123]):\s*(.*)", line) for line in header]
    basis_rows = [item for item in basis_rows if item]
    if sorted(item[1] for item in basis_rows) != ["1", "2", "3"]:
        raise ValueError("Expected three VASPKIT spin texture basis rows")
    basis = np.asarray([
        [float(value) for value in item[2].split()[:3]]
        for item in sorted(basis_rows, key=lambda item: item[1])
    ])
    if basis.shape != (3, 3) or not np.isfinite(basis).all() or np.linalg.matrix_rank(basis) != 3:
        raise ValueError("Invalid VASPKIT spin texture basis")

    data = np.loadtxt(lines, comments="#", ndmin=2)
    if data.shape != (math.prod(shape), dimensions + 4) or not np.isfinite(data).all():
        raise ValueError("Invalid VASPKIT spin texture grid rows")
    return shape, band, basis, data
