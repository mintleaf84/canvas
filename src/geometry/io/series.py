"""Read XSF animations and exchange direct-coordinate VASP trajectories."""

from itertools import groupby
from pathlib import Path

import numpy as np

from .frames import Frame
from .physical import Hartree, chemical_symbols


def read_xsf(filename):
    """Read row cells and Cartesian sites with optional Hartree/angstrom forces."""
    rows = [
        line.strip()
        for line in Path(filename).read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    frames = []
    count = 1
    cell = None
    dims = 0
    i = 0
    while i < len(rows):
        fields = rows[i].split()
        i += 1
        key = fields[0].upper()
        if key == "ANIMSTEPS":
            count = int(fields[1])
        elif key in ("CRYSTAL", "SLAB", "POLYMER"):
            dims = {"CRYSTAL": 3, "SLAB": 2, "POLYMER": 1}[key]
        elif key == "PRIMVEC":
            cell = np.array([row.split() for row in rows[i : i + 3]], float).reshape(
                3, 3
            )
            i += 3
        elif key in ("PRIMCOORD", "ATOMS"):
            if key == "PRIMCOORD":
                if cell is None:
                    raise ValueError("Missing XSF primitive basis.")
                size = int(rows[i].split()[0])
                i += 1
            else:
                size = 0
                while i + size < len(rows) and len(rows[i + size].split()) in (4, 7):
                    size += 1
            records = [row.split() for row in rows[i : i + size]]
            if size <= 0 or len(records) != size or len(records[0]) not in (4, 7):
                raise ValueError("Invalid XSF atom table.")
            i += size
            symbols = [
                chemical_symbols[int(r[0])] if r[0].isdigit() else r[0].capitalize()
                for r in records
            ]
            values = np.array([r[1:] for r in records], float)
            frame = Frame(symbols, values[:, :3], cell, np.arange(3) < dims)
            if values.shape[1] == 6:
                frame.set_results(forces=values[:, 3:] * Hartree)
            frames.append(frame)
    if count != len(frames):
        raise ValueError("Incomplete XSF animation.")
    return frames


def read_xdatcar(filename):
    """Support fixed cells and repeated VASP headers for variable cells."""
    rows = [r.strip() for r in Path(filename).read_text().splitlines() if r.strip()]
    frames = []
    i = 0
    while i < len(rows):
        if not frames or not rows[i].lower().startswith("direct configuration"):
            scale = float(rows[i + 1])
            cell = np.array([r.split() for r in rows[i + 2 : i + 5]], float)
            cell *= (
                scale if scale > 0 else (-scale / abs(np.linalg.det(cell))) ** (1 / 3)
            )
            names = rows[i + 5].split()
            sizes = list(map(int, rows[i + 6].split()))
            if len(names) != len(sizes) or min(sizes) <= 0 or not np.linalg.det(cell):
                raise ValueError("Invalid XDATCAR header.")
            symbols = np.repeat(names, sizes)
            i += 7
        if not rows[i].lower().startswith("direct"):
            raise ValueError("Expected direct XDATCAR coordinates.")
        i += 1
        coords = np.array([r.split() for r in rows[i : i + len(symbols)]], float)
        frames.append(Frame(symbols, coords @ cell, cell, True))
        i += len(symbols)
    if not frames:
        raise ValueError("Empty XDATCAR.")
    return frames


def write_vasp_xdatcar(buffer, frames):
    """Preserve consecutive species groups, including repeated elements."""
    groups = [(s, len(list(items))) for s, items in groupby(frames[0].symbols)]
    buffer.write("CANVAS\n1.0\n")
    np.savetxt(buffer, frames[0].cell, fmt="%.16g")
    for fields in zip(*groups):
        buffer.write(" ".join(map(str, fields)) + "\n")
    for step, frame in enumerate(frames, 1):
        buffer.write(f"Direct configuration= {step:6d}\n")
        np.savetxt(buffer, frame.get_scaled_positions(False), fmt="%.16f")
