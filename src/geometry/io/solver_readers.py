"""Read solver geometries without running a solver or following file inclusions.

All Cartesian coordinates and cells returned by this module are in angstrom.
Lattice vectors are rows, so Cartesian positions satisfy ``r = f @ cell``.
SIESTA FDF structure blocks are parsed directly.
"""

from __future__ import annotations

import operator
import re
from pathlib import Path

import numpy as np


def _label(value):
    """Function: Normalize case-insensitive FDF labels and coordinate modes.

    Args:
        value: Label text, whose punctuation is insignificant in FDF.
    Returns:
        Lowercase label without hyphens, underscores or periods.
    Usage:
        key = _label('Lattice_Constant')
    """
    return re.sub(r"[-_.]", "", value).lower()


def _lines(text):
    """Function: Strip solver comments and blank lines.

    Args:
        text: Solver input text with hash or exclamation comments.
    Returns:
        Nonempty lines in their original order.
    Usage:
        records = _lines(text)
    """
    return [line for raw in text.splitlines()
            if (line := re.split(r"[#!]", raw, maxsplit=1)[0].strip())]


def _blocks(lines):
    """Function: Collect inline percent-delimited blocks and scalar fields.

    Args:
        lines: Input lines with comments removed.
    Returns:
        Pair of normalized block and scalar dictionaries.
    Usage:
        blocks, values = _blocks(_lines(text))
    """
    blocks, values = {}, {}
    current = None
    for line in lines:
        tokens = line.split()
        key = _label(tokens[0])
        if "<" in line or key == "%include":
            raise ValueError("External file inclusion is not supported for solver geometry.")
        if key == "%block":
            if current is not None or len(tokens) != 2:
                raise ValueError("Malformed or nested geometry block.")
            current = _label(tokens[1])
            if current in blocks:
                raise ValueError(f"Duplicate geometry block: {current}.")
            blocks[current] = []
        elif key == "%endblock":
            if current is None or (len(tokens) > 1 and _label(tokens[1]) != current):
                raise ValueError("Mismatched geometry block terminator.")
            current = None
        elif current is not None:
            blocks[current].append(tokens)
        else:
            values.setdefault(key, tokens[1:])
    if current is not None:
        raise ValueError("Unterminated geometry block.")
    return blocks, values


def _length_unit(unit):
    """Function: Convert a SIESTA length unit to angstrom.

    Args:
        unit: FDF length identifier (m, cm, nm, Ang or Bohr).
    Returns:
        Positive length conversion factor.
    Usage:
        scale = _length_unit('Bohr')
    """
    from canvas.geometry.io.physical import Bohr

    key = _label(unit)
    if key in {"ang", "angstrom", "angstroms"}:
        return 1.0
    if key in {"bohr", "au"}:
        return Bohr
    if key in {"m", "cm", "nm"}:
        return {"m": 1e10, "cm": 1e8, "nm": 10.0}[key]
    raise ValueError(f"Unsupported length unit: {unit}.")


def _read_siesta(text):
    """Function: Read explicit FDF lattice vectors and atom/species blocks.

    Args:
        text: SIESTA FDF text. External inclusions, ghost species, implicit
            cells and coordinate-origin shifts are unsupported.
    Returns:
        CANVAS frame with source species labels in its interchange metadata.
    Usage:
        atoms = _read_siesta(text)
    """
    from .frames import Frame
    from canvas.geometry.io.physical import chemical_symbols

    blocks, values = _blocks(_lines(text))
    if "atomiccoordinatesorigin" in blocks or "atomiccoordinatesorigin" in values:
        raise ValueError("SIESTA AtomicCoordinatesOrigin shifts are not supported.")
    if "supercell" in blocks:
        raise ValueError("SIESTA SuperCell expansion is unsupported; supply an explicit final cell.")
    if "geometryconstraints" in blocks:
        raise ValueError("SIESTA geometry constraints are not supported by this reader.")
    required = ("chemicalspecieslabel", "latticevectors", "atomiccoordinatesandatomicspecies")
    if any(key not in blocks for key in required):
        raise ValueError("SIESTA geometry requires explicit species, lattice vectors and atom blocks.")
    constant = values.get("latticeconstant", ["1", "Ang"])
    if len(constant) != 2:
        raise ValueError("LatticeConstant requires a value and length unit.")
    scale = float(constant[0]) * _length_unit(constant[1])
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("LatticeConstant must be finite and positive.")
    lattice = np.array(blocks["latticevectors"], dtype=float)
    if lattice.shape != (3, 3):
        raise ValueError("LatticeVectors must contain three three-component vectors.")
    lattice *= scale
    species, labels = {}, {}
    for tokens in blocks["chemicalspecieslabel"]:
        if len(tokens) != 3:
            raise ValueError("Each ChemicalSpeciesLabel row requires species, atomic number and label.")
        index, number = int(tokens[0]), int(tokens[1])
        if number <= 0:
            raise ValueError("SIESTA ghost and floating species are unsupported.")
        if index <= 0 or index in species or number >= len(chemical_symbols):
            raise ValueError("Invalid or duplicate SIESTA species identifier/atomic number.")
        species[index], labels[index] = chemical_symbols[number], tokens[2]
    positions, symbols, identifiers = [], [], []
    for tokens in blocks["atomiccoordinatesandatomicspecies"]:
        if len(tokens) < 4:
            raise ValueError("SIESTA atom rows require three coordinates and a species identifier.")
        index = int(tokens[3])
        if index not in species:
            raise ValueError(f"Unknown SIESTA species identifier: {index}.")
        positions.append([float(value) for value in tokens[:3]])
        symbols.append(species[index])
        identifiers.append(index)
    if not positions:
        raise ValueError("SIESTA atom block is empty.")
    for key, count in (("numberofatoms", len(symbols)), ("numberofspecies", len(species))):
        if key in values and (len(values[key]) != 1 or int(values[key][0]) != count):
            raise ValueError(f"SIESTA {key} does not match the supplied atom/species block.")
    coords = np.asarray(positions)
    mode = _label(values.get("atomiccoordinatesformat", ["Bohr"])[0])
    if mode in {"fractional", "scaledbylatticevectors"}:
        coords = coords @ lattice
    elif mode in {"scaledcartesian", "latticeconstant"}:
        coords *= scale
    elif mode in {"ang", "angstrom", "notscaledcartesianang"}:
        pass
    elif mode in {"bohr", "notscaledcartesianbohr"}:
        coords *= _length_unit("Bohr")
    else:
        raise ValueError(f"Unsupported SIESTA coordinate unit/format: {mode}.")
    atoms = Frame(symbols, positions=coords, cell=lattice, pbc=True)
    atoms.new_array("siesta_species_ids", np.array(identifiers, dtype=int))
    atoms.info["siesta_species_labels"] = labels
    return atoms


def _read_gen(text):
    """Function: Read GEN text or inline HSD GenFormat directly.

    Args:
        text: GEN data or complete DFTB+ input containing one inline geometry.
            External inclusions are rejected; GEN atom rows retain source order.
    Returns:
        CANVAS frame with the original GEN origin recorded as metadata. DFTB+
        ignores that origin when interpreting coordinates.
    Usage:
        atoms = _read_gen(text)
    """

    clean = "\n".join(_lines(text))
    if "<<<" in clean:
        raise ValueError("External HSD file inclusion is unsupported; supply inline GenFormat data.")
    matches = list(re.finditer(r"\bGeometry\s*=\s*GenFormat\s*\{", clean, re.I))
    if matches:
        if len(matches) != 1:
            raise ValueError("Only one HSD GenFormat geometry is supported.")
        start = matches[0].end()
        end = clean.find("}", start)
        if end < 0 or "{" in clean[start:end]:
            raise ValueError("Unbalanced or nested HSD geometry braces.")
        clean = clean[start:end]
    elif re.search(r"\bGeometry\s*=", clean, re.I):
        raise ValueError("DFTB+ geometry must use inline GenFormat.")
    lines = _lines(clean)
    try:
        header = lines[0].split()
        count, flag = int(header[0]), header[1].upper()
        if flag == "H":
            raise ValueError("GEN helical geometry is unsupported.")
        if count <= 0 or flag not in {"C", "S", "F"}:
            raise ValueError("Invalid GEN atom count or periodic flag.")
        expected = count + (2 if flag == "C" else 6)
        if len(lines) != expected:
            raise ValueError("GEN record count does not match its atom count and periodic flag.")
        lines[0] = f"{count} {flag}"
        for line in lines[2:2 + count]:
            tokens = line.split()
            if len(tokens) != 5:
                raise ValueError("GEN atom rows require index, type and three coordinates.")
            int(tokens[0])
        from .frames import Frame
        types=lines[1].split()
        rows=[line.split() for line in lines[2:2+count]]
        if any(not 1<=int(row[1])<=len(types) for row in rows):
            raise ValueError("Invalid GEN atom type")
        symbols=[types[int(row[1])-1] for row in rows]
        coords=np.array([row[2:] for row in rows],float)
        lattice=np.array([r.split() for r in lines[-3:]],float) if flag!="C" else None
        if flag=="F":
            coords=coords@lattice+np.array(lines[count+2].split(),float)
        atoms=Frame(symbols,coords,lattice,flag!="C")
        if flag != "C":
            origin = np.array(lines[count + 2].split(), dtype=float)
            if origin.shape != (3,) or not np.isfinite(origin).all():
                raise ValueError("GEN origin must contain three finite coordinates.")
            atoms.info["gen_origin"] = origin.tolist()
        return atoms
    except (IndexError, KeyError, TypeError, OSError) as error:
        raise ValueError(f"Malformed GEN geometry: {error}") from error


def _read_castep(text):
    """Function: Read CASTEP geometry without invoking a CASTEP executable.

    Args:
        text: Cell input. Cartesian axis constraints are representable; oblique
            linear constraints are rejected rather than converted to masks.
    Returns:
        CANVAS frame with Cartesian axis constraints.
    Usage:
        atoms = _read_castep(text)
    """
    from .frames import FixCartesian

    blocks, _ = _blocks(_lines(text))
    units = {"bohr", "ang", "m", "cm", "nm", "pm"}
    for key in ("latticecart", "latticeabc", "positionsabs"):
        rows = blocks.get(key, [])
        if rows and len(rows[0]) == 1 and rows[0][0].lower() not in units:
            raise ValueError(f"Unsupported CASTEP length unit: {rows[0][0]}.")
    if "positionsfrac" in blocks and "positionsabs" in blocks:
        raise ValueError("CASTEP contains ambiguous absolute and fractional positions.")
    if "latticecart" in blocks and "latticeabc" in blocks:
        raise ValueError("CASTEP contains ambiguous lattice definitions.")
    from .solver_frames import castep_frame
    atoms=castep_frame(blocks)
    masks = np.zeros((len(atoms), 3), dtype=bool)
    indices = atoms.symbols.indices()
    for row in blocks.get("ionicconstraints", []):
        if len(row) != 6:
            raise ValueError("Malformed CASTEP ionic constraint row.")
        try:
            atom_index = indices[row[1]][int(row[2]) - 1]
        except (KeyError, IndexError) as error:
            raise ValueError("CASTEP constraint references an unknown species/atom.") from error
        if int(row[2]) <= 0:
            raise ValueError("CASTEP constraint species indices start at one.")
        direction = np.asarray(row[3:], dtype=float)
        active = ~np.isclose(direction, 0, atol=1e-12)
        if not np.isfinite(direction).all() or np.count_nonzero(active) != 1:
            raise ValueError("Only Cartesian axis CASTEP ionic constraints are supported.")
        masks[atom_index] |= active
    atoms.set_constraint([FixCartesian(index, mask) for index, mask in enumerate(masks) if mask.any()])
    atoms.calc = None
    return atoms


def _read_aims(text):
    """Function: Read FHI-aims geometry with Cartesian fixed-axis semantics.

    Args:
        text: geometry.in input; zero to three independent lattice vectors.
            Fractional atoms require a full three-dimensional cell.
    Returns:
        CANVAS frame with original PBC flags and unmodified Cartesian positions.
    Usage:
        atoms = _read_aims(text)
    """
    from .solver_frames import aims_frame

    clean = _lines(text)
    vectors = [list(map(float, line.split()[1:])) for line in clean
               if line.split()[0] == "lattice_vector"]
    count = len(vectors)
    if count and (count > 3 or np.asarray(vectors).shape != (count, 3)
                  or not np.isfinite(vectors).all()
                  or np.linalg.matrix_rank(vectors) != count):
        raise ValueError("FHI-aims requires finite, nonsingular periodic lattice vectors.")
    if any(line.split()[0] == "atom_frac" for line in clean) and count != 3:
        raise ValueError("FHI-aims fractional coordinates require three lattice vectors.")
    have_atom = False
    for line in clean:
        tokens = line.split()
        if tokens[0].startswith("symmetry_"):
            raise ValueError("FHI-aims parametric symmetry constraints are unsupported.")
        if tokens[0] in {"atom", "atom_frac", "lattice_vector"}:
            have_atom = tokens[0] != "lattice_vector"
        if tokens[0] == "constrain_relaxation" and not have_atom:
            raise ValueError("FHI-aims lattice/orphan constraints are unsupported.")
        if tokens[0] == "constrain_relaxation" and (
                len(tokens) != 2 or tokens[1] not in {"x", "y", "z", ".true.", ".false."}):
            raise ValueError("Unsupported FHI-aims constraint syntax.")
    # The frame constructor requires a 3x3 cell even for valid 1D/2D inputs.
    if 0 < count < 3:
        clean.extend(["lattice_vector 0 0 0"] * (3 - count))
    atoms = aims_frame(clean)
    atoms.set_pbc(np.arange(3) < count)
    return atoms


def _validate_geometry(atoms):
    """Function: Validate finite coordinates and independent periodic vectors.

    Args:
        atoms: Parsed geometry, in angstrom.
    Returns:
        None; raises ValueError for empty, nonfinite or singular geometry.
    Usage:
        _validate_geometry(atoms)
    """
    cell = np.asarray(atoms.cell)
    if not len(atoms) or not np.isfinite(atoms.positions).all() or not np.isfinite(cell).all():
        raise ValueError("Solver geometry must contain atoms and finite coordinates/cell vectors.")
    periodic = np.asarray(atoms.pbc, dtype=bool)
    if periodic.any() and np.linalg.matrix_rank(cell[periodic]) != int(periodic.sum()):
        raise ValueError("Solver geometry has a singular periodic lattice.")


def read(filename, format_name, structure_class=None, **options):
    """Function: Read one CASTEP, FHI-aims, SIESTA or DFTB+ geometry.

    Args:
        filename: Local UTF-8 input file path; external inclusions are not read.
        format_name: castep, fhi-aims/aims, siesta/fdf or dftbplus/gen/hsd.
        structure_class: Optional target Structure class, passed to the frame converter.
        **options: ``index`` is 0 or -1 for the single geometry, or None for a
            one-element list. Other indices raise IndexError.
    Returns:
        Structure, or a one-element list when index=None. Coordinates and cells
        use angstrom; constraint masks are in the declared Cartesian basis.
    Usage:
        structure = read('geometry.in', 'fhi-aims', Structure)
    """
    index = options.get("index", 0)
    if index is not None:
        if isinstance(index, (bool, np.bool_)):
            raise TypeError("Geometry index must be an integer, not a boolean.")
        index = operator.index(index)
        if index not in (0, -1):
            raise IndexError("Solver input contains one geometry; index must be 0 or -1.")
    text = Path(filename).read_text(encoding="utf-8")
    name = format_name.lower()
    if name in {"castep", "castep-cell", "cell"}:
        atoms = _read_castep(text)
    elif name in {"fhi-aims", "aims"}:
        atoms = _read_aims(text)
    elif name in {"siesta", "fdf"}:
        atoms = _read_siesta(text)
    elif name in {"dftbplus", "dftb+", "gen", "hsd"}:
        atoms = _read_gen(text)
    else:
        raise ValueError(f"Unsupported solver geometry format: {format_name}.")
    _validate_geometry(atoms)
    comments = [line.strip()[1:].strip() for line in text.splitlines()
                if line.strip().startswith(("#", "!"))]
    if comments:
        atoms.info["comment"] = "\n".join(comments)
    if atoms.constraints:
        atoms.info["constraint_basis"] = "cartesian"
    from .ase_bridge import from_ase

    structure = from_ase(atoms, structure_class=structure_class)
    return [structure] if index is None else structure
