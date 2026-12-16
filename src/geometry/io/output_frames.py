"""Extract complete ionic frames and explicitly identified physical results."""

import re
from xml.etree import ElementTree as ET

import numpy as np

from .frames import Frame
from .physical import Bohr, Hartree, fs, label_to_symbol


def _vectors(node, name):
    return np.array(
        [v.text.split() for v in node.findall(f"varray[@name='{name}']/v")], float
    )


def _stress(matrix):
    """Convert a symmetric tensor to xx yy zz yz xz xy ordering."""
    return np.asarray(matrix).reshape(3, 3).flat[[0, 4, 8, 5, 2, 1]]


def vasp_xml(root):
    """Recover total energies including ionic corrections and tensile stresses."""
    symbols = [
        r.findtext("c").strip()
        for r in root.findall("atominfo/array[@name='atoms']/set/rc")
    ]
    frames = []
    for step in root.findall("calculation"):
        structure = step.find("structure")
        if structure is None or not symbols or structure.find("crystal") is None:
            raise ValueError("Incomplete VASP ionic frame.")
        cell = _vectors(structure.find("crystal"), "basis")
        frame = Frame(symbols, _vectors(structure, "positions") @ cell, cell, True)
        results = {}
        energies = {i.get("name"): float(i.text) for i in step.findall("energy/i")}
        if "e_fr_energy" in energies:
            free = results["free_energy"] = energies["e_fr_energy"]
            electronic = step.findall("scstep/energy")
            last = (
                {i.get("name"): float(i.text) for i in electronic[-1]}
                if electronic
                else energies
            )
            if "e_0_energy" in last and "e_fr_energy" in last:
                results["energy"] = free + (last["e_0_energy"] - last["e_fr_energy"])
        if "energy" not in results and "e_0_energy" in energies:
            results["energy"] = energies["e_0_energy"]
        forces = _vectors(step, "forces")
        if forces.size:
            results["forces"] = forces.reshape(len(frame), 3)
        stress = _vectors(step, "stress")
        if stress.size:
            results["stress"] = _stress(stress) / -1602.1766208
        frame.set_results(**results)
        frames.append(frame)
    return frames


def _outcar(text):
    species = re.findall(r"VRHFIN\s*=\s*([A-Za-z]+)", text)
    if not species:
        species = re.findall(r"POTCAR:\s+\S+\s+([A-Z][a-z]?)", text)
    counts = list(map(int, re.search(r"ions per type\s*=([^\n]+)", text)[1].split()))
    symbols = np.repeat(species[: len(counts)], counts)
    frames = []
    lines = text.splitlines()
    cell = None
    stress = None
    for i, line in enumerate(lines):
        if "direct lattice vectors" in line:
            cell = np.array([r.split()[:3] for r in lines[i + 1 : i + 4]], float)
        elif line.strip().startswith("in kB"):
            stress = (
                np.array(line.split()[2:8], float)[[0, 1, 2, 4, 5, 3]] / -1602.1766208
            )
        elif re.match(r"\s*POSITION\s+TOTAL-FORCE", line):
            if cell is None:
                raise ValueError("OUTCAR lacks lattice vectors.")
            data = np.array(
                [r.split() for r in lines[i + 2 : i + 2 + len(symbols)]], float
            ).reshape(len(symbols), 6)
            frame = Frame(symbols, data[:, :3], cell, True)
            frame.set_results(forces=data[:, 3:])
            if stress is not None:
                frame.calc.results["stress"] = stress
                stress = None
            frames.append(frame)
        elif frames and "energy(sigma->0)" in line:
            frame.calc.results["energy"] = float(line.split("=")[-1])
        elif frames and "TOTEN" in line and "free  energy" in line:
            frame.calc.results["free_energy"] = float(line.split("=")[1].split()[0])
    return frames


def _qe(text):
    """Track variable lattice parameters and associate results by ionic step."""
    lines = text.splitlines()
    frames = []
    alat = cell = None
    for i, line in enumerate(lines):
        header = line.strip().lower()
        if "number of atoms/cell" in header:
            nat = int(line.split("=")[1])
        elif "lattice parameter (alat)" in header or header.startswith("celldm(1)="):
            alat = float(line.split("=")[1].split()[0]) * Bohr
        elif header.startswith("crystal axes:"):
            cell = (
                np.array(
                    [
                        r.split("(")[-1].split(")")[0].split()
                        for r in lines[i + 1 : i + 4]
                    ],
                    float,
                )
                * alat
            )
        elif header.startswith(("cell_parameters", "atomic_positions", "site n.")):
            if "alat=" in header:
                alat = float(header.split("=")[1].split(")")[0]) * Bohr
            unit = 1 if "angstrom" in header else Bohr if "bohr" in header else alat
            if header.startswith("cell_parameters"):
                cell = np.array([r.split() for r in lines[i + 1 : i + 4]], float) * unit
                continue
            if cell is None:
                raise ValueError("Missing QE cell.")
            rows = [r.split() for r in lines[i + 1 : i + 1 + nat]]
            initial = header.startswith("site n.")
            symbols = [label_to_symbol(r[int(initial)]) for r in rows]
            xyz = np.array([r[-4:-1] if initial else r[1:4] for r in rows], float)
            pos = xyz @ cell if "crystal" in header else xyz * unit
            frame = Frame(symbols, pos, cell, True)
            frame.set_results()
            frames.append(frame)
        elif frames and header.startswith("!") and "total energy" in header:
            frame.calc.results["energy"] = (
                float(header.split("=")[1].split()[0]) * Hartree / 2
            )
        elif frames and header.startswith("forces acting on atoms"):
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j < len(lines) and "force =" in lines[j]:
                data = np.array([r.split()[-3:] for r in lines[j : j + nat]], float)
                frame.calc.results["forces"] = (
                    data.reshape(nat, 3) * Hartree / (2 * Bohr)
                )
        elif frames and header.startswith("total    stress"):
            data = np.array([r.split()[:3] for r in lines[i + 1 : i + 4]], float)
            frame.calc.results["stress"] = -_stress(data) * Hartree / (2 * Bohr**3)
    return frames


def read_output(text, format_name):
    """Return complete ionic geometries in file order."""
    if format_name == "vasp-xml":
        return vasp_xml(ET.fromstring(text))
    if format_name == "vasp-out":
        return _outcar(text)
    if format_name == "qe-out":
        return _qe(text)
    frames = []
    if format_name in ("castep-md", "castep-geom"):
        blocks = re.split(r"(?m)^(?=[^\n]*<--\s*E\s*$)", text)[1:]
        for block in blocks:

            def table(tag):
                return [
                    r.split()
                    for r in re.findall(r"(?m)^([^\n]+)<--\s*" + tag + r"\s*$", block)
                ]

            cell = np.array(table("h"), float) * Bohr
            rows = table("R")
            pos = np.array([r[2:] for r in rows], float) * Bohr
            frame = Frame([r[0] for r in rows], pos, cell, True)
            frame.set_results(energy=float(table("E")[0][0]) * Hartree)
            if table("F"):
                frame.calc.results["forces"] = (
                    np.array([r[2:] for r in table("F")], float).reshape(len(rows), 3)
                    * Hartree
                    / Bohr
                )
            if table("V"):
                frame.set_velocities(
                    np.array([r[2:] for r in table("V")], float)
                    * Bohr
                    / (0.024188843265857 * fs)
                )
            frames.append(frame)
    elif format_name == "nwchem-out":
        for block in re.split(r'(?m)^\s*Geometry\s+"', text)[1:]:
            rows = re.findall(
                r"(?m)^\s*\d+\s+([A-Za-z]+\d*)\s+[\d.]+\s+([-+\d.Ee]+)\s+([-+\d.Ee]+)\s+([-+\d.Ee]+)\s*$",
                block.split("Atomic Mass")[0],
            )
            if not rows:
                raise ValueError("Missing NWChem coordinates.")
            unit = (
                Bohr
                if re.search("Output coordinates in (?:a.u.|bohr)", block, re.I)
                else 1
            )
            frame = Frame(
                [label_to_symbol(r[0]) for r in rows],
                np.array([r[1:] for r in rows], float) * unit,
            )
            energies = re.findall(r"Total \S+ energy\s*=\s*(\S+)", block)
            if energies:
                frame.set_results(energy=float(energies[-1]) * Hartree)
            frames.append(frame)
    elif format_name == "castep-out":
        for match in re.finditer(r"(?m)^\s*Cell Contents\s*$", text):
            basis = (
                text[: match.start()].rsplit("Real Lattice", 1)[-1].splitlines()[1:4]
            )
            cell = np.array([r.split()[:3] for r in basis], float)
            block = text[match.end() :].split("Cell Contents")[0]
            rows = re.findall(
                r"(?m)^\s*x\s+([A-Z][a-z]?)\s+\d+\s+(\S+)\s+(\S+)\s+(\S+)\s+x\s*$",
                block,
            )
            if not rows:
                raise ValueError("Missing CASTEP coordinates.")
            frame = Frame(
                [r[0] for r in rows],
                np.array([r[1:] for r in rows], float) @ cell,
                cell,
                True,
            )
            frames.append(frame)
    return frames
