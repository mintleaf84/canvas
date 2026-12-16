"""Explicit, expanded geometry subsets for specialized electronic-structure tools."""

from pathlib import Path
import re
import xml.etree.ElementTree as ET
import numpy as np
from canvas.geometry.io.physical import chemical_symbols
from .reliable_readers import BOHR, number

READ_FORMATS = (
    "crystal",
    "exciting",
    "jdftx",
    "fleur",
    "fleur-xml",
    "cpmd",
    "gulp",
    "rspt",
    "elk",
)


def read_fort34(text, structure_class):
    """Function: Read explicit fort.34 atoms and symmetry using header dimensionality.

    Args: text: Geometry file. structure_class: Core constructor.
    Returns: Geometry in angstrom with header-defined periodic axes.
    Usage: read_fort34(text, Structure).
    """
    rows = [line.split() for line in text.splitlines() if line.strip()]
    if len(rows) < 11:
        raise ValueError("Incomplete fort.34 geometry.")
    dimension = int(rows[0][0])
    nops = int(rows[4][0])
    if dimension not in range(4) or nops <= 0:
        raise ValueError(
            "fort.34 subset requires dimensionality 0..3 and expanded P1 geometry."
        )
    cell = np.array([[number(v) for v in row] for row in rows[1:4]])
    end = 5 + 4 * nops
    operations = np.array([[number(v) for v in row] for row in rows[5:end]])
    if operations.shape != (4 * nops, 3) or not np.isfinite(operations).all():
        raise ValueError("Incomplete fort.34 symmetry operations.")
    count = int(rows[end][0])
    atoms = rows[end + 1:end + 1 + count]
    tail = rows[end + 1 + count:]
    if tail and (len(tail) != 1 or len(tail[0]) != 2
                 or not 1 <= int(tail[0][0]) <= 230 or int(tail[0][1]) != nops):
        raise ValueError("Unsupported fort.34 trailing records.")
    if count <= 0 or len(atoms) != count or any(len(row) != 4 for row in atoms):
        raise ValueError("Incomplete fort.34 atom table.")
    numbers = [int(row[0]) for row in atoms]
    if any(z < 1 or z >= len(chemical_symbols) for z in numbers):
        raise ValueError(
            "fort.34 pseudopotential-coded numbers require explicit mapping."
        )
    coords = np.array([[number(v) for v in row[1:]] for row in atoms])
    if cell.shape != (3, 3) or not np.isfinite(cell).all():
        raise ValueError("Invalid fort.34 cell.")
    flags = np.arange(3) < dimension
    if np.linalg.matrix_rank(cell[flags]) < dimension or not np.isfinite(coords).all():
        raise ValueError("Invalid fort.34 geometry or dependent periodic vectors.")
    return structure_class(
        cell,
        [chemical_symbols[z] for z in numbers],
        coords,
        coords_are_cartesian=True,
        pbc=flags,
        io_metadata={"source_format": "crystal-fort34", "symmetry_operations": operations.reshape(nops, 4, 3).tolist()},
    )


def build(structure_class, cell, species, coords, cartesian=False, **kwargs):
    """Function: Validate an explicit periodic geometry before constructing it.

    Args: structure_class: Constructor. cell: Row vectors in angstrom.
        species: Element symbols. coords: N x 3. cartesian: Coordinate basis.
        **kwargs: Known metadata/properties.
    Returns: Finite nonsingular periodic structure without wrapping/reordering.
    Usage: build(Structure, cell, symbols, fractions).
    """
    from periodictable import elements

    cell, coords = np.asarray(cell, float), np.asarray(coords, float)
    if (
        cell.shape != (3, 3)
        or not np.isfinite(cell).all()
        or abs(np.linalg.det(cell)) < 1e-14
    ):
        raise ValueError(
            "Explicit periodic geometry requires a finite nonsingular cell."
        )
    if (
        not species
        or coords.shape != (len(species), 3)
        or not np.isfinite(coords).all()
    ):
        raise ValueError("Explicit geometry requires finite complete atom records.")
    for symbol in species:
        elements.symbol(symbol)
    return structure_class(
        cell, species, coords, coords_are_cartesian=cartesian, pbc=kwargs.pop("pbc", True), **kwargs
    )


def read(filename, format_name, structure_class, **options):
    """Function: Dispatch an explicitly named specialized geometry subset.

    Args: filename: Input path. format_name: Registered variant.
        structure_class: Core constructor. **options: index=0 or None.
    Returns: Validated geometry; unsupported variants fail explicitly.
    Usage: read(path, 'crystal', Structure).
    """
    from .additional_readers import select

    index = options.pop("index", 0)
    if options:
        raise ValueError(f"Unsupported {format_name} options: {sorted(options)}.")
    parser = {
        "crystal": crystal_input,
        "exciting": exciting_xml,
        "jdftx": jdftx_input,
        "fleur": fleur_inpgen,
        "fleur-xml": fleur_xml,
        "cpmd": cpmd_input,
        "gulp": gulp_input,
        "rspt": rspt_input,
        "elk": elk_input,
    }[format_name]
    frame = parser(Path(filename).read_text(), structure_class)
    return select([frame], index)


def crystal_input(text, structure_class):
    """Function: Read CRYSTAL P1/cubic asymmetric units or C1 MOLECULE geometry.

    Args: text: d12 input. structure_class: Core constructor.
    Returns: Expanded primitive periodic geometry or explicit molecular coordinates.
    Usage: crystal_input(text, Structure).
    """
    from canvas.geometry.io.physical import cellpar_to_cell

    rows = [line.strip() for line in text.splitlines() if line.strip()]
    if len(rows) < 5:
        raise ValueError("Incomplete CRYSTAL geometry.")
    mode = rows[1].upper()
    if mode == "CRYSTAL":
        spacegroup = int(rows[3])
        if rows[2].split() != ["0", "0", "0"] or not (spacegroup == 1 or 195 <= spacegroup <= 230):
            raise ValueError("CRYSTAL input subset requires expanded P1 geometry.")
        pars = [number(v) for v in rows[4].split()]
        if spacegroup >= 195 and len(pars) == 1:
            pars = pars * 3 + [90, 90, 90]
        if len(pars) != 6:
            raise ValueError("CRYSTAL P1 requires six cell parameters.")
        cell, i = cellpar_to_cell(pars), 5
    elif mode == "MOLECULE" and rows[2] == "1":
        cell, i = np.zeros((3, 3)), 3
    else:
        raise ValueError("Unsupported CRYSTAL dimensionality or point group.")
    count = int(rows[i])
    atoms = [row.split() for row in rows[i + 1 : i + 1 + count]]
    if count <= 0 or len(atoms) != count or any(len(row) != 4 for row in atoms):
        raise ValueError("Incomplete CRYSTAL atom table.")
    if len(rows) <= i + 1 + count or rows[i + 1 + count].upper() not in (
        "END",
        "OPTGEOM",
        "EXTPRT",
        "TESTGEOM",
    ):
        raise ValueError("Missing CRYSTAL geometry terminator.")
    numbers = [int(row[0]) for row in atoms]
    if any(z < 1 or z >= len(chemical_symbols) for z in numbers):
        raise ValueError(
            "CRYSTAL pseudopotential-coded atom numbers require explicit mapping."
        )
    species, coords = [chemical_symbols[z] for z in numbers], [
        [number(v) for v in row[1:]] for row in atoms
    ]
    if mode == "MOLECULE":
        return structure_class(
            cell, species, coords, coords_are_cartesian=True, pbc=False
        )
    if spacegroup != 1:
        import spglib
        from .physical import atomic_numbers, space_operations
        sites, numbers = [], []
        for symbol, pos in zip(species,coords):
            previous=len(sites)
            for rot, shift in space_operations(spacegroup):
                point=(rot@pos+shift)%1.
                if sites:
                    diff=point-np.array(sites)
                    matches=np.flatnonzero(np.linalg.norm(diff-np.rint(diff),axis=1)<1e-7)
                    if len(matches):
                        if matches[0]<previous:
                            raise ValueError("Duplicate site in asymmetric unit")
                        continue
                sites.append(point)
                numbers.append(atomic_numbers[symbol])
        primitive=spglib.standardize_cell((cell,sites,numbers),to_primitive=True,no_idealize=True)
        if primitive is None:
            raise ValueError("Cannot reduce CRYSTAL basis")
        lattice,frac,types=primitive
        return structure_class(lattice,[chemical_symbols[z] for z in types],frac,
            io_metadata={"spacegroup":{"number":spacegroup,"setting":1}})
    return build(structure_class, cell, species, coords)


def exciting_xml(text, structure_class):
    """Function: Read exciting XML explicit crystal/species geometry in Bohr.

    Args: text: input XML. structure_class: Core constructor.
    Returns: Geometry with scale/stretch and Cartesian/fractional coordinates.
    Usage: exciting_xml(text, Structure).
    """
    root = ET.fromstring(text)
    if any(node.tag.rsplit("}", 1)[-1] == "include" for node in root.iter()):
        raise ValueError(
            "exciting XML external include references are unsupported; provide expanded geometry."
        )
    structures = root.findall("./structure")
    if len(structures) != 1:
        raise ValueError("exciting XML requires one inline structure.")
    structure = structures[0]
    crystal = structure.find("crystal")
    if crystal is None:
        raise ValueError("exciting XML is missing crystal.")
    scale = number(crystal.get("scale", "1"))
    stretch = np.array([number(v) for v in crystal.get("stretch", "1 1 1").split()])
    if stretch.shape != (3,) or np.any(stretch <= 0) or scale <= 0:
        raise ValueError("Invalid exciting scale/stretch.")
    cell = np.array(
        [[number(v) for v in row.text.split()] for row in crystal.findall("basevect")]
    )
    cell = cell * stretch[:, None] * scale * BOHR
    symbols, coords = [], []
    for species in structure.findall("species"):
        symbol = species.get("chemicalSymbol") or element_from_filename(
            species.get("speciesfile", "")
        )
        for atom in species.findall("atom"):
            symbols.append(symbol)
            coords.append([number(v) for v in atom.get("coord", "").split()])
    cartesian = structure.get("cartesian", "false").lower()
    if cartesian not in ("true", "false"):
        raise ValueError("Invalid exciting Cartesian flag.")
    coords = np.array(coords) * (BOHR if cartesian == "true" else 1.0)
    return build(structure_class, cell, symbols, coords, cartesian=cartesian == "true")


def jdftx_input(text, structure_class):
    """Function: Read JDFTx explicit lattice columns and ion commands in atomic units.

    Args: text: Expanded input. structure_class: Core constructor.
    Returns: Geometry, whole-atom mobility, optional ionic velocity columns.
    Usage: jdftx_input(text, Structure).
    """
    statements, partial = [], ""
    for raw in text.splitlines():
        line = raw.split("#")[0].strip()
        if not line:
            continue
        partial += " " + line.rstrip("\\").strip()
        if not line.endswith("\\"):
            statements.append(partial.split())
            partial = ""
    if partial:
        raise ValueError("Unterminated JDFTx continuation.")
    if any(row[0] in ("include", "lattice-scale", "latt-scale") for row in statements):
        raise ValueError(
            "JDFTx subset requires inline unscaled lattice and no external references."
        )
    lattice = [row for row in statements if row[0] == "lattice"]
    modes = [row[1].lower() for row in statements if row[0] == "coords-type"]
    if len(lattice) != 1 or len(modes) > 1:
        raise ValueError("JDFTx requires one explicit 3x3 lattice and coordinate mode.")
    parameters = lattice[0][1:]
    if len(parameters) == 9:
        cell = np.array([number(v) for v in parameters]).reshape(3, 3).T * BOHR
    else:
        named = [v.lower() for v in parameters]
        center = named.pop(0) if named and named[0] in ("face-centered", "body-centered") else None
        if len(named) != 2 or named[0] != "cubic":
            raise ValueError("JDFTx named lattice subset supports Cubic with optional Face/Body-Centered only.")
        scale = number(named[1]) * BOHR
        if scale <= 0:
            raise ValueError("JDFTx cubic lattice length must be positive.")
        basis = {None: np.eye(3), "face-centered": (np.ones((3, 3)) - np.eye(3)) / 2,
                 "body-centered": (np.ones((3, 3)) - 2 * np.eye(3)) / 2}[center]
        cell = basis * scale
    mode = modes[0] if modes else "lattice"
    if mode not in ("lattice", "cartesian"):
        raise ValueError("Unsupported JDFTx coordinate mode.")
    rows = [row for row in statements if row[0] == "ion"]
    if not rows or any(len(row) != 6 or row[5] not in ("0", "1") for row in rows):
        raise ValueError("JDFTx ion subset requires element, xyz and 0/1 mobility.")
    coords = np.array([[number(v) for v in row[2:5]] for row in rows])
    if mode == "cartesian":
        coords *= BOHR
    return build(
        structure_class,
        cell,
        [row[1] for row in rows],
        coords,
        cartesian=mode == "cartesian",
        fixed_atoms=[row[5] == "0" for row in rows],
    )


def fleur_inpgen(text, structure_class):
    """Function: Read inpgen explicit bulk Bravais matrix, scale and atom records.

    Args: text: inpgen input. structure_class: Core constructor.
    Returns: Expanded bulk geometry; film and lattice-name variants are rejected.
    Usage: fleur_inpgen(text, Structure).
    """
    rows = [
        line.split("!")[0].strip()
        for line in text.splitlines()
        if line.split("!")[0].strip()
    ]
    i, switches = 1, ""
    if i < len(rows) and rows[i].lower().startswith("&input"):
        switches = rows[i].lower()
        while "/" not in rows[i]:
            i += 1
            if i >= len(rows):
                raise ValueError("Unterminated FLEUR input namelist.")
            switches += " " + rows[i].lower()
        i += 1
    if re.search(r"film\s*=\s*\.?t", switches):
        raise ValueError("FLEUR inpgen subset currently requires bulk geometry.")
    raw_cell = np.array([[number(v) for v in row.split()] for row in rows[i : i + 3]])
    if raw_cell.shape != (3, 3):
        raise ValueError("FLEUR requires an explicit three-vector bulk matrix.")
    i += 3
    scale = number(rows[i])
    i += 1
    axes = np.array([number(v) for v in rows[i].split()])
    i += 1
    if axes.shape != (3,) or scale <= 0:
        raise ValueError("Invalid FLEUR lattice scaling.")
    axes = np.array(
        [np.sqrt(abs(v)) if v < 0 else (1.0 if v == 0 else v) for v in axes]
    )
    cell = raw_cell * axes * scale * BOHR
    count = int(rows[i])
    i += 1
    atoms = [row.split() for row in rows[i : i + count]]
    if count <= 0 or len(atoms) != count or any(len(row) != 4 for row in atoms):
        raise ValueError(
            "FLEUR requires a complete expanded positive-count atom table."
        )
    atomic_numbers = [int(number(row[0])) for row in atoms]
    if any(z < 1 or z >= len(chemical_symbols) for z in atomic_numbers):
        raise ValueError("Invalid FLEUR atomic identifier.")
    coords = np.array([[number(v) for v in row[1:]] for row in atoms])
    if any(
        re.match(r"&(?:shift|factor|sym|gen)\b", row, re.I) for row in rows[i + count :]
    ):
        raise ValueError(
            "FLEUR shift/factor/symmetry modifiers require explicitly expanded geometry."
        )
    cartesian = bool(re.search(r"cartesian\s*=\s*\.?t", switches))
    if cartesian:
        coords *= axes * scale * BOHR
    return build(
        structure_class,
        cell,
        [chemical_symbols[z] for z in atomic_numbers],
        coords,
        cartesian=cartesian,
        site_properties={"species_identifier": [number(row[0]) for row in atoms]},
    )


def fleur_xml(text, structure_class):
    """Function: Read FLEUR bulk XML explicit Bravais matrix and listed atom groups.

    Args: text: inp.xml. structure_class: Core constructor.
    Returns: Geometry of every listed atom; films/implicit lattice variants reject.
    Usage: fleur_xml(text, Structure).
    """
    from fractions import Fraction

    def scalar(value):
        """Function: Convert a literal or rational XML scalar without executing code.

        Args: value: Finite scalar literal. Returns: Float.
        Usage: scalar('1/2').
        """
        if "/" in value:
            numerator, denominator = value.split("/")
            return float(Fraction(numerator) / Fraction(denominator))
        return number(value)

    root = ET.fromstring(text)
    # Only geometry references affect structure extraction. Optional root-level
    # relaxation includes with an empty fallback do not supply atoms or a cell.
    includes = [node for node in root.iter() if node.tag.rsplit("}", 1)[-1] == "include"]
    optional_relax = [node for node in list(root)
                      if node.tag.rsplit("}", 1)[-1] == "include"
                      and node.get("href") == "relax.xml"
                      and len(node) == 1
                      and node[0].tag == "{http://www.w3.org/2001/XInclude}fallback"
                      and not len(node[0]) and not (node[0].text or "").strip()]
    if any(node not in optional_relax for node in includes):
        raise ValueError(
            "FLEUR XML external include references are unsupported; provide expanded geometry."
        )
    lattice = root.find("./cell/bulkLattice")
    if lattice is None or lattice.find("bravaisMatrix") is None:
        raise ValueError("FLEUR XML subset requires an explicit bulk bravaisMatrix.")
    matrix = lattice.find("bravaisMatrix")
    cell = np.array(
        [[scalar(v) for v in matrix.find(f"row-{j}").text.split()] for j in (1, 2, 3)]
    )
    cell *= scalar(lattice.get("scale", "1")) * BOHR
    species = {
        node.get("name"): int(node.get("atomicNumber"))
        for node in root.findall("./atomSpecies/species")
    }
    symbols, coords = [], []
    for group in root.findall("./atomGroups/atomGroup"):
        z = species.get(group.get("species"))
        if z is None or z < 1 or z >= len(chemical_symbols):
            raise ValueError("FLEUR XML atom group requires an explicit atomicNumber.")
        for pos in group:
            if pos.tag == "relPos":
                values = np.array([scalar(v) for v in pos.text.split()])
                if values.shape != (3,):
                    raise ValueError("Invalid FLEUR position record.")
                coords.append(values @ cell)
                symbols.append(chemical_symbols[z])
            elif pos.tag in ("filmPos", "absPos"):
                raise ValueError("FLEUR XML subset currently accepts bulk relPos only.")
    return build(structure_class, cell, symbols, coords, cartesian=True)


def cpmd_input(text, structure_class):
    """Function: Read CPMD CELL/CELL VECTORS and pseudopotential atom groups.

    Args: text: Input text. structure_class: Core constructor.
    Returns: Expanded Cartesian geometry, with Bohr or ANGSTROM units.
    Usage: cpmd_input(text, Structure).
    """
    rows = [
        line.split("!")[0].strip()
        for line in text.splitlines()
        if line.split("!")[0].strip()
    ]
    upper = [row.upper() for row in rows]
    if any(row.startswith(("SCALED", "CONSTRAINTS", "FIX")) for row in upper):
        raise ValueError(
            "CPMD scaled coordinates/constraints are outside this input subset."
        )
    if "&ATOMS" not in upper or "&SYSTEM" not in upper:
        raise ValueError("CPMD requires SYSTEM CELL and explicit ATOMS.")
    factor = 1.0 if "ANGSTROM" in upper else BOHR
    if "CELL VECTORS" in upper:
        i = upper.index("CELL VECTORS") + 1
        cell = np.array([[number(v) for v in row.split()] for row in rows[i:i + 3]]) * factor
    else:
        from canvas.geometry.io.physical import cellpar_to_cell

        cells = [j for j, row in enumerate(upper) if row == "CELL" or row.startswith("CELL ")]
        if len(cells) != 1:
            raise ValueError("CPMD requires one explicit CELL record.")
        i = cells[0]
        modifiers = upper[i].split()[1:]
        if any(v not in ("ABSOLUTE", "DEGREE") for v in modifiers):
            raise ValueError("Unsupported CPMD CELL modifier.")
        pars = np.array([number(v) for v in rows[i + 1].split()])
        if pars.shape != (6,):
            raise ValueError("CPMD CELL requires six parameters.")
        if "ABSOLUTE" not in modifiers:
            pars[1:3] *= pars[0]
        if "DEGREE" not in modifiers:
            if np.any(np.abs(pars[3:]) > 1):
                raise ValueError("Invalid CPMD cell angle cosine.")
            pars[3:] = np.degrees(np.arccos(pars[3:]))
        pars[:3] *= factor
        cell = cellpar_to_cell(pars)
    symmetry = None
    if "SYMMETRY" in upper:
        symmetry = rows[upper.index("SYMMETRY") + 1].upper()
    i = upper.index("&ATOMS") + 1
    symbols, coords, pseudos = [], [], []
    while i < len(rows) and upper[i] != "&END":
        if not rows[i].startswith("*"):
            raise ValueError("CPMD atom group requires a pseudopotential filename.")
        pseudo = rows[i][1:].split()[0]
        symbol = element_from_filename(pseudo)
        i += 1
        if i >= len(rows) or not upper[i].startswith("LMAX="):
            raise ValueError("CPMD atom group requires an explicit LMAX record.")
        i += 1
        count = int(rows[i])
        i += 1
        if count <= 0:
            raise ValueError("CPMD atom count must be positive.")
        atoms = [row.split() for row in rows[i : i + count]]
        if len(atoms) != count or any(len(row) != 3 for row in atoms):
            raise ValueError("Incomplete CPMD atom group.")
        coords.extend([[number(v) * factor for v in row] for row in atoms])
        symbols.extend([symbol] * count)
        pseudos.extend([pseudo] * count)
        i += count
    if i >= len(rows):
        raise ValueError("Unterminated CPMD ATOMS section.")
    return build(
        structure_class,
        cell,
        symbols,
        coords,
        cartesian=True,
        site_properties={"pseudopotential": pseudos},
        pbc=symmetry not in ("0", "ISOLATED"),
    )


def gulp_input(text, structure_class):
    """Function: Read GULP P1 core-only geometry with optional charge records.

    Args: text: gin input. structure_class: Core constructor.
    Returns: Periodic geometry; shells, disorder, regions and symmetry expansion reject.
    Usage: gulp_input(text, Structure).
    """
    from canvas.geometry.io.physical import cellpar_to_cell

    rows = [
        line.split("#")[0].strip()
        for line in text.splitlines()
        if line.split("#")[0].strip()
    ]
    keys = [row.lower() for row in rows]
    if any(
        key.startswith(("space", "supercell", "fractional region", "cartesian region"))
        for key in keys
    ):
        raise ValueError(
            "GULP subset requires expanded P1 geometry without region modifiers."
        )
    cells = [i for i, key in enumerate(keys) if key in ("vectors", "cell")]
    modes = [i for i, key in enumerate(keys) if key.split()[0] in ("fractional", "frac", "cartesian", "cart")]
    if len(cells) != 1 or len(modes) != 1:
        raise ValueError("GULP requires one explicit cell and coordinate block.")
    i = cells[0] + 1
    if keys[cells[0]] == "vectors":
        cell = [[number(v) for v in row.split()] for row in rows[i : i + 3]]
    else:
        pars = [number(v) for v in rows[i].split()]
        if len(pars) != 6:
            raise ValueError("GULP cell requires six parameters.")
        cell = cellpar_to_cell(pars)
    header = keys[modes[0]].split()
    if len(header) > 2 or (len(header) == 2 and not header[1].isdigit()):
        raise ValueError("Unsupported GULP coordinate modifiers.")
    symbols, coords, atom_fields = [], [], []
    for raw in rows[modes[0] + 1 :]:
        fields = raw.split()
        if len(fields) < 2 or fields[1].lower() not in ("core", "shel", "shell"):
            if not symbols:
                raise ValueError("GULP core coordinate table is empty.")
            break
        if fields[1].lower() != "core" or len(fields) not in (5, 8):
            raise ValueError(
                "GULP shells or unsupported atom fields/constraints are unsupported."
            )
        match = re.fullmatch(r"([A-Z][a-z]?)[0-9]*", fields[0])
        if match is None:
            raise ValueError(
                "GULP custom atom types require an explicit chemical mapping; use element-labelled core sites."
            )
        symbols.append(match[1])
        coords.append([number(v) for v in fields[2:5]])
        if len(fields) == 8 and (number(fields[6]) != 1 or number(fields[7]) != 0):
            raise ValueError("GULP partial occupancy/breathing cores are unsupported.")
        atom_fields.append(fields)
    if len(header) == 2 and int(header[1]) != len(symbols):
        raise ValueError("GULP coordinate count does not match its table.")
    properties = {}
    if all(len(row) == 8 for row in atom_fields):
        properties['charges'] = [number(row[5]) for row in atom_fields]
    return build(
        structure_class, cell, symbols, coords, cartesian=header[0] in ("cartesian", "cart"),
        site_properties=properties, io_metadata={"gulp_atom_records": atom_fields},
    )


def rspt_input(text, structure_class):
    """Function: Read keyword symt.inp explicit lattice columns and atom table.

    Args: text: RSPt symt input. structure_class: Core constructor.
    Returns: Geometry; only explicitly marked lattice (l) atom coordinates accepted.
    Usage: rspt_input(text, Structure).
    """
    rows = [
        line.split("#")[0].strip()
        for line in text.splitlines()
        if line.split("#")[0].strip()
    ]
    keys = [row.lower() for row in rows]
    if any(keys.count(key) != 1 for key in ("lengthscale", "latticevectors", "atoms")):
        raise ValueError(
            "RSPt subset requires one lengthscale, latticevectors and atoms record."
        )
    scale = number(rows[keys.index("lengthscale") + 1]) * BOHR
    if scale <= 0:
        raise ValueError("RSPt lengthscale must be positive.")
    i = keys.index("latticevectors") + 1
    cell = (
        np.array([[number(v) for v in row.split()] for row in rows[i : i + 3]]).T
        * scale
    )
    i = keys.index("atoms") + 1
    count = int(rows[i])
    i += 1
    atoms = [row.split() for row in rows[i : i + count]]
    if (
        count <= 0
        or len(atoms) != count
        or any(len(row) != 6 or row[4] != "l" or not re.fullmatch(r"[A-Za-z][\w-]*", row[5]) for row in atoms)
    ):
        raise ValueError("RSPt subset requires complete xyz Z l label atom records.")
    numbers = [int(row[3]) for row in atoms]
    if any(z < 1 or z >= len(chemical_symbols) for z in numbers):
        raise ValueError("Invalid RSPt atomic number.")
    return build(
        structure_class,
        cell,
        [chemical_symbols[z] for z in numbers],
        [[number(v) for v in row[:3]] for row in atoms],
        site_properties={"rspt_site_label": [row[5] for row in atoms]},
    )


def elk_input(text, structure_class):
    """Function: Read ELK avec/scales and species groups without requiring comments.

    Args: text: Expanded elk.in geometry. structure_class: Core constructor.
    Returns: Geometry and bfcmt applied-field vectors, never mislabeled as moments.
    Usage: elk_input(text, Structure).
    """
    rows = [
        re.split(r"[!:]", line, maxsplit=1)[0].strip() for line in text.splitlines()
    ]
    rows = [row for row in rows if row]
    if rows.count("avec") != 1 or rows.count("atoms") != 1:
        raise ValueError("ELK requires one explicit avec and atoms block.")
    scales = np.ones(4)
    for j, key in enumerate(("scale", "scale1", "scale2", "scale3")):
        if rows.count(key) > 1:
            raise ValueError("Duplicate ELK cell scale.")
        if key in rows:
            scales[j] = number(rows[rows.index(key) + 1])
    if np.any(scales <= 0):
        raise ValueError("ELK cell scales must be positive.")
    i = rows.index("avec") + 1
    cell = np.array([[number(v) for v in row.split()] for row in rows[i : i + 3]])
    cell *= scales[1:, None] * scales[0] * BOHR
    i = rows.index("atoms") + 1
    groups = int(rows[i])
    i += 1
    symbols, coords, fields, filenames = [], [], [], []
    if groups <= 0:
        raise ValueError("ELK species count must be positive.")
    for _ in range(groups):
        filename = rows[i].strip("'\"")
        i += 1
        symbol = element_from_filename(filename)
        count = int(rows[i])
        i += 1
        atoms = [row.split() for row in rows[i : i + count]]
        if (
            count <= 0
            or len(atoms) != count
            or any(len(row) not in (3, 6) for row in atoms)
        ):
            raise ValueError("Incomplete ELK atom group.")
        coords.extend([[number(v) for v in row[:3]] for row in atoms])
        fields.extend(
            [
                [number(v) for v in row[3:]] if len(row) == 6 else [0.0, 0.0, 0.0]
                for row in atoms
            ]
        )
        symbols.extend([symbol] * count)
        filenames.extend([filename] * count)
        i += count
    return build(
        structure_class,
        cell,
        symbols,
        coords,
        site_properties={"bfcmt": fields, "species_file": filenames},
        io_metadata={"bfcmt_unit": "atomic-unit-magnetic-field"},
    )


def element_from_filename(filename):
    """Function: Resolve only explicit element tokens in species filenames.

    Args: filename: Element-prefixed basename such as Si.in or Si_PBE.psp.
    Returns: Valid element; arbitrary custom names require explicit mapping.
    Usage: element_from_filename('Si_PBE.psp').
    """
    from periodictable import elements

    token = re.split(r"[._-]", Path(filename).name)[0].capitalize()
    try:
        elements.symbol(token)
    except (ValueError, KeyError) as exc:
        raise ValueError(
            f"Species file {filename!r} has no explicit element token; supply an expanded element-labelled input."
        ) from exc
    return token
