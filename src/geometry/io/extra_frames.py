"""Additional structure input records with explicit dimensional conversions."""

import re

import numpy as np

from .frames import Frame
from .physical import Bohr, cellpar_to_cell, label_to_symbol
from .trajectory_frames import read_database


def read_extra(text, fmt):
    if fmt == "ase-json":
        return read_database(text)
    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if fmt == "dmol-incoor":
        keys = [line.lower() for line in lines]
        cell = None
        if "$cell vectors" in keys:
            start = keys.index("$cell vectors") + 1
            cell = np.array([r.split() for r in lines[start : start + 3]], float) * Bohr
        start = keys.index("$coordinates") + 1
        rows = [r.split() for r in lines[start : keys.index("$end", start)]]
        return [
            Frame(
                [r[0].capitalize() for r in rows],
                np.array([r[1:4] for r in rows], float) * Bohr,
                cell,
                cell is not None,
            )
        ]
    if fmt == "wien2k":
        raw = text.splitlines()
        pars = np.array([raw[3][j : j + 10] for j in range(0, 60, 10)], float)
        pars[:3] *= Bohr
        pars[3:][pars[3:] == 0] = 90
        cell = cellpar_to_cell(pars)
        coords = []
        symbols = []
        for line in raw[4:]:
            vals = re.findall(r"[XYZ]=\s*([-+\d.]+)", line)
            if len(vals) == 3:
                coords.append(vals)
            if "NPT=" in line:
                symbols.extend([label_to_symbol(line)] * (len(coords) - len(symbols)))
        kind = raw[1].split()[0]
        if kind == "F":
            cell = (np.ones((3, 3)) - np.eye(3)) @ cell / 2
        elif kind == "B":
            cell = (np.ones((3, 3)) / 2 - np.eye(3)) @ cell
        elif kind not in ("P", "H"):
            raise ValueError(f"Unsupported WIEN2k lattice type {kind}.")
        return [Frame(symbols, np.array(coords, float) @ cell, cell, True)]
    if fmt != "cfg":
        raise ValueError(f"Unknown input format {fmt}")
    count = int(lines[0].split("=")[1])
    scale = float(re.search(r"(?m)^\s*A\s*=\s*(\S+)", text)[1])
    cell = np.zeros((3, 3))
    aux = []
    symbols = []
    masses = []
    rows = []
    for line in lines[1:]:
        item = re.match(r"H0\((\d),(\d)\)\s*=\s*(\S+)", line)
        if item:
            cell[int(item[1]) - 1, int(item[2]) - 1] = float(item[3]) * scale
        elif line.startswith("auxiliary"):
            aux.append(line.split("=")[1].split()[0])
        elif "=" not in line and not line.startswith(".NO_VELOCITY."):
            fields = line.split()
            if len(fields) == 1:
                if line.isalpha():
                    symbol = line
                else:
                    mass = float(line)
                continue
            if len(fields) == 8 and fields[1].isalpha():
                mass, symbol = float(fields[0]), fields[1]
                fields = fields[2:]
            masses.append(mass)
            symbols.append(symbol)
            rows.append(fields)
    if len(rows) != count or not np.linalg.det(cell):
        raise ValueError("Invalid CFG count or basis.")
    data = np.array(rows, float)
    frame = Frame(symbols, data[:, :3] @ cell, cell, True)
    frame.set_masses(masses)
    offset = 3
    if ".NO_VELOCITY." not in text:
        frame.set_velocities(data[:, 3:6] @ cell)
        offset = 6
    if data.shape[1] != offset + len(aux):
        raise ValueError("Invalid CFG column count.")
    for key, values in zip(aux, data[:, offset:].T):
        frame.set_array(key, values)
    return [frame]
