"""Text exchange codecs for AIRSS, BIOSYM, GROMACS and Materials Studio."""

from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from .frames import Frame
from .physical import cellpar_to_cell, fs, label_to_symbol


def _parameters(cell):
    lengths = np.linalg.norm(cell, axis=1)
    unit = cell / lengths[:, None]
    cosines = (unit @ unit.T)[[1, 0, 0], [2, 2, 1]]
    return " ".join(
        f"{v:.14g}" for v in [*lengths, *np.degrees(np.arccos(np.clip(cosines, -1, 1)))]
    )


def read_res(text):
    lines = [line.split() for line in text.splitlines() if line.strip()]
    cell = cellpar_to_cell(next(r[2:8] for r in lines if r[0] == "CELL"))
    i = next(i for i, r in enumerate(lines) if r[0] == "SFAC")
    rows = lines[i + 1 : lines.index(["END"], i)]
    symbols = [lines[i][int(r[1])] for r in rows]
    return Frame(symbols, np.array([r[2:5] for r in rows], float) @ cell, cell, True)


def res_text(frame):
    info = frame.info
    species = list(dict.fromkeys(frame.symbols))
    lines = [
        f"TITL {info.get('name') or 'canvas'} {info.get('pressure')} {frame.get_volume():.14g} {info.get('energy')} 0.0 0.0 {len(frame)} (P1) n - 1",
        f"CELL 1.0 {_parameters(frame.cell)}",
        "LATT -1",
        "SFAC " + " ".join(species),
    ]
    for s, xyz in zip(frame.symbols, frame.get_scaled_positions(False)):
        lines.append(
            f"{s} {species.index(s)+1} " + " ".join(f"{v:.14g}" for v in xyz) + " 1"
        )
    return "\n".join(lines + ["END"])


def write_dmol_car(buffer, atoms):
    periodic = atoms.pbc.all()
    buffer.write(
        "!BIOSYM archive 3\nPBC=" + ("ON" if periodic else "OFF") + "\nCANVAS\n!DATE\n"
    )
    pos = atoms.positions
    if periodic:
        pars = _parameters(atoms.cell)
        buffer.write(f"PBC {pars} (P1)\n")
        pos = atoms.get_scaled_positions(False) @ cellpar_to_cell(pars.split())
    for s, xyz in zip(atoms.symbols, pos):
        buffer.write(
            f"{s:<6} " + " ".join(f"{v:.12f}" for v in xyz) + f" XXXX 1 xx {s} 0.0\n"
        )
    buffer.write("end\nend\n")


_BOX = (0, 4, 8, 1, 2, 3, 5, 6, 7)


def write_gromacs(buffer, atoms):
    """Convert angstrom and internal velocities to nm and nm/ps."""
    buffer.write(f"CANVAS\n{len(atoms):5d}\n")
    vel = (
        atoms.get_velocities() * fs * 100
        if atoms.has("momenta")
        else np.zeros_like(atoms.positions)
    )
    names = atoms.arrays.get("atomtypes", atoms.symbols)
    residues = atoms.arrays.get("residuenames", ["MOL"] * len(atoms))
    ids = atoms.arrays.get("residuenumbers", [1] * len(atoms))
    for i, xyz in enumerate(atoms.positions / 10):
        buffer.write(f"{ids[i]:5d}{residues[i]:<5}{names[i]:>5}{i+1:5d}")
        buffer.write(
            "".join(f"{v:8.3f}" for v in xyz)
            + "".join(f"{v:8.4f}" for v in vel[i])
            + "\n"
        )
    buffer.write(
        " ".join(f"{v:.10f}" for v in atoms.cell.ravel()[list(_BOX)] / 10) + "\n"
    )


def _gro(text):
    lines = text.splitlines()
    size = int(lines[1])
    rows = lines[2 : 2 + size]
    box = np.array(lines[2 + size].split(), float) * 10
    cell = np.zeros(9)
    cell[list(_BOX[: len(box)])] = box
    names = [r[10:15].strip() for r in rows]

    def columns(start):
        return np.array(
            [[r[j : j + 8] for j in range(start, start + 24, 8)] for r in rows], float
        )

    frame = Frame(
        [label_to_symbol(s) for s in names], columns(20) * 10, cell, np.any(cell)
    )
    frame.set_array("atomtypes", names)
    frame.set_array("residuenames", [r[5:10].strip() for r in rows])
    frame.set_array("residuenumbers", [int(r[:5]) for r in rows])
    if any(r[44:].strip() for r in rows):
        frame.set_velocities(columns(44) / (100 * fs))
    return frame


def write_xsd(buffer, atoms, connectivity=None):
    def vector(row):
        return ",".join(map(str, row))

    root = ET.Element("XSD", Version="6.0")
    tree = ET.SubElement(root, "AtomisticTreeRoot", ID="1", NumProperties="0")
    pos = atoms.positions
    if atoms.pbc.all():
        system = ET.SubElement(tree, "SymmetrySystem", ID="2")
        parent = ET.SubElement(system, "MappingSet", ID="3")
        parent = ET.SubElement(parent, "MappingFamily", ID="4")
        parent = ET.SubElement(parent, "IdentityMapping", ID="5")
        ET.SubElement(
            parent,
            "SpaceGroup",
            ID="6",
            Name="P1",
            **{c + "Vector": vector(v) for c, v in zip("ABC", atoms.cell)},
        )
        pos = atoms.get_scaled_positions(False)
    else:
        parent = ET.SubElement(tree, "Molecule", ID="2")
    for i, (s, xyz) in enumerate(zip(atoms.symbols, pos), 7):
        ET.SubElement(parent, "Atom3d", ID=str(i), Components=s, XYZ=vector(xyz))
    if connectivity is not None:
        for k, (i, j) in enumerate(
            np.argwhere(np.triu(connectivity, 1)), 7 + len(atoms)
        ):
            ET.SubElement(parent, "Bond", ID=str(k), Connects=f"{i+7},{j+7}")
    buffer.write(ET.tostring(root, encoding="unicode"))


def read_images(filename, fmt):
    text = Path(filename).read_text()
    if fmt == "gro":
        return [_gro(text)]
    if fmt == "xsd":
        root = ET.fromstring(text)
        nodes = list(root.iter("Atom3d"))
        group = root.find(".//SpaceGroup")
        cell = None
        pos = np.array([r.get("XYZ", "0,0,0").split(",") for r in nodes], float)
        if group is not None:
            cell = np.array([group.get(c + "Vector").split(",") for c in "ABC"], float)
            pos = pos @ cell
        return [
            Frame([r.get("Components") for r in nodes], pos, cell, cell is not None)
        ]
    frames = []
    for block in text.split("!DATE")[1:]:
        lines = [r.split() for r in block.splitlines()[1:] if r.strip()]
        cell = None
        if lines[0][0] == "PBC":
            cell = cellpar_to_cell(lines.pop(0)[1:7])
        rows = lines[: lines.index(["end"])]
        frames.append(
            Frame([r[7] for r in rows], [r[1:4] for r in rows], cell, cell is not None)
        )
    return frames
