"""Bounded legacy input readers with explicit units and record boundaries."""

from pathlib import Path
import re
import numpy as np

BOHR = 0.529177210903


def number(value):
    """Function: Parse a finite Fortran/decimal number.

    Args: value: Numeric text, including D exponents.
    Returns: Finite float.
    Usage: number('1.d0').
    """
    result = float(value.replace("D", "e").replace("d", "e"))
    if not np.isfinite(result):
        raise ValueError("Scientific coordinates and units must be finite.")
    return result


def read_qe(filename, structure_class, **options):
    """Function: Read explicit QE input cells and exactly nat atom records.

    Args:
        filename: Input deck; ibrav=0 and explicit unit cards are supported.
        structure_class: Core structure constructor.
        **options: Additional constructor metadata.
    Returns: Structure in angstrom with True=fixed Cartesian masks, amu masses,
        original QE species labels and pseudopotential filenames.
    Usage: read_qe(path, Structure).
    """
    from canvas.geometry.io.physical import label_to_symbol

    lines = [
        re.split(r"[!#]", line)[0].strip()
        for line in Path(filename).read_text().splitlines()
    ]
    text = "\n".join(lines)

    def scalar(key, default=None):
        match = re.search(
            r"(?<![\w])" + re.escape(key) + r"\s*=\s*([^,\s/]+)", text, re.I
        )
        return default if match is None else number(match[1])

    nat = scalar("nat")
    if nat is None or nat <= 0 or int(nat) != nat:
        raise ValueError("QE requires a positive integer nat.")
    if scalar("ibrav", 0) != 0:
        raise ValueError(
            "QE nonzero ibrav is not supported; provide CELL_PARAMETERS with ibrav=0."
        )
    alat = scalar("celldm(1)")
    alat = scalar("a") if alat is None else alat * BOHR
    lattice = coords = fixed = None
    species_map = {}
    species_data = {}
    labels = []
    species = []
    for i, line in enumerate(lines):
        key = line.split()[0].upper() if line else ""
        if key == "ATOMIC_SPECIES":
            for row in lines[i + 1 :]:
                fields = row.split()
                if not fields:
                    continue
                if len(fields) < 3 or not re.match(r"^[+-]?[\d.]", fields[1]):
                    break
                species_map[fields[0]] = label_to_symbol(fields[0])
                mass = number(fields[1])
                if mass <= 0 or fields[0] in species_data:
                    raise ValueError('QE species masses must be positive and labels unique.')
                species_data[fields[0]] = {'element': species_map[fields[0]],
                                           'mass': mass, 'pseudopotential': fields[2]}
        if key not in ("CELL_PARAMETERS", "ATOMIC_POSITIONS"):
            continue
        unit = line[len(key) :].strip().strip("(){}").strip().lower()
        allowed = ("angstrom", "bohr", "alat") + (
            ("crystal",) if key == "ATOMIC_POSITIONS" else ()
        )
        if unit not in allowed:
            raise ValueError(f"Unsupported or missing QE {key} unit: {unit}.")
        factor = {"angstrom": 1.0, "bohr": BOHR, "alat": alat, "crystal": 1.0}[unit]
        if factor is None or factor <= 0:
            raise ValueError("QE alat needs positive A or celldm(1).")
        count = 3 if key == "CELL_PARAMETERS" else int(nat)
        rows = [row.split() for row in lines[i + 1 :] if row][:count]
        if len(rows) != count:
            raise ValueError(f"Truncated QE {key}.")
        if key == "CELL_PARAMETERS":
            if any(len(row) != 3 for row in rows):
                raise ValueError(
                    "QE cell requires exactly three numeric components per row."
                )
            lattice = np.array([[number(v) for v in row] for row in rows]) * factor
        else:
            if any(len(row) not in (4, 7) for row in rows):
                raise ValueError("Malformed QE atom records.")
            species = [species_map.get(row[0], label_to_symbol(row[0])) for row in rows]
            labels = [row[0] for row in rows]
            coords = np.array([[number(v) for v in row[1:4]] for row in rows]) * factor
            flags = [row[4:7] if len(row) == 7 else ["1"] * 3 for row in rows]
            if any(v not in ("0", "1") for row in flags for v in row):
                raise ValueError("QE mobility flags must be 0/1.")
            fixed = np.array([[v == "0" for v in row] for row in flags])
            cartesian = unit != "crystal"
    if lattice is None or coords is None or abs(np.linalg.det(lattice)) < 1e-14:
        raise ValueError("QE needs a nonsingular CELL_PARAMETERS and ATOMIC_POSITIONS.")
    info = dict(options.pop("io_metadata", {}))
    info["constraint_basis"] = "cartesian"
    if species_data:
        info['qe_atomic_species'] = species_data
    properties = dict(options.pop('site_properties', {}) or {})
    fields = {'qe_species': np.array(labels)}
    if all(label in species_data for label in labels):
        fields['masses'] = np.array([species_data[label]['mass'] for label in labels])
    for name, values in fields.items():
        if name in properties and not np.array_equal(properties[name], values):
            raise ValueError(f'Conflicting QE site property: {name}.')
        properties[name] = values
    return structure_class(
        lattice,
        species,
        coords,
        coords_are_cartesian=cartesian,
        fixed_atoms=fixed,
        site_properties=properties,
        io_metadata=info,
        **options,
    )


def length_unit(unit):
    """Function: Convert supported explicit length units into angstrom.

    Args: unit: CP2K unit name, optionally bracketed.
    Returns: Positive conversion factor.
    Usage: length_unit('[bohr]').
    """
    key = unit.strip("[]").lower()
    factors = {"angstrom": 1.0, "ang": 1.0, "bohr": BOHR, "a.u.": BOHR, "nm": 10.0}
    if key not in factors:
        raise ValueError(f"Unsupported length unit: {unit}.")
    return factors[key]


def read_cp2k(filename, structure_class, **options):
    """Function: Parse bounded inline CP2K cells, coordinates and fixed atoms.

    Args:
        filename: CP2K input/restart without includes or preprocessor variables.
        structure_class: Core constructor.
        **options: Optional vacuum for a file without a CELL section.
    Returns: Structure with explicit PBC and fractional-basis CP2K constraints.
    Usage: read_cp2k(path, Structure).
    """
    from canvas.geometry.io.physical import cellpar_to_cell
    from periodictable import elements

    stack, vectors, coords, species, constraints, kinds = [], {}, [], [], [], {}
    scaled, coord_unit, periodic, cell_seen = False, 1.0, None, False
    abc, angles, current_fix, current_kind = None, [90.0, 90.0, 90.0], None, None
    for raw in Path(filename).read_text().splitlines():
        line = re.split(r"[!#]", raw)[0].strip()
        if not line:
            continue
        if line.startswith("@") or "${" in line:
            raise ValueError(
                "CP2K preprocessor/includes are unsupported; provide expanded inline geometry."
            )
        fields = line.split()
        key = fields[0].upper()
        if key == "&END":
            if not stack or (len(fields) > 1 and fields[1].upper() != stack[-1]):
                raise ValueError("Mismatched CP2K section terminator.")
            if stack[-1] == "FIXED_ATOMS":
                constraints.append(current_fix)
            stack.pop()
            continue
        if key.startswith("&"):
            stack.append(key[1:])
            if key == "&CELL":
                cell_seen = True
            if key == "&FIXED_ATOMS":
                current_fix = {"components": "XYZ", "indices": []}
            if key == "&KIND":
                current_kind = fields[1]
            continue
        section = stack[-1] if stack else ""
        values = fields[1:]
        if section == "KIND" and key == "ELEMENT":
            kinds[current_kind] = values[0].capitalize()
        if section == "CELL":
            if key in ("A", "B", "C", "ABC"):
                factor = (
                    length_unit(values.pop(0))
                    if values and values[0].startswith("[")
                    else 1.0
                )
                if len(values) != 3:
                    raise ValueError("CP2K cell needs three values.")
                v = np.array([number(x) for x in values]) * factor
                if key == "ABC":
                    abc = v
                else:
                    vectors[key] = v
            elif key in ("ALPHA_BETA_GAMMA", "ANGLES"):
                if values and values[0].startswith("["):
                    if values.pop(0).lower() != "[deg]":
                        raise ValueError("CP2K cell angles require degrees.")
                angles = [number(x) for x in values]
                if len(angles) != 3:
                    raise ValueError("CP2K needs three angles.")
            elif key == "PERIODIC":
                token = values[0].upper()
                if token != "NONE" and (not token or set(token) - set("XYZ")):
                    raise ValueError("Invalid CP2K PERIODIC axes.")
                periodic = (
                    [axis in token for axis in "XYZ"]
                    if token != "NONE"
                    else [False] * 3
                )
        elif section == "COORD":
            if key == "SCALED":
                scaled = not values or values[0].upper() in (
                    "T",
                    "TRUE",
                    ".TRUE.",
                    "YES",
                    "ON",
                    "1",
                )
            elif key == "UNIT":
                coord_unit = length_unit(values[0])
            else:
                if len(values) != 3:
                    raise ValueError(
                        "CP2K inline coordinates require exactly three components."
                    )
                species.append(fields[0])
                coords.append([number(v) for v in values])
        elif section == "FIXED_ATOMS":
            if key == "COMPONENTS_TO_FIX":
                current_fix["components"] = values[0].upper()
            elif key == "LIST":
                for v in values:
                    if ".." in v:
                        a, b = map(int, v.split(".."))
                        current_fix["indices"].extend(range(a, b + 1))
                    else:
                        current_fix["indices"].append(int(v))
    if stack:
        raise ValueError("Unterminated CP2K section.")
    if not species:
        raise ValueError("CP2K contains no inline atom coordinates.")
    species = [kinds.get(s, s.capitalize()) for s in species]
    for s in species:
        elements.symbol(s)
    coords = np.asarray(coords) * (1.0 if scaled else coord_unit)
    if cell_seen:
        if abc is not None:
            if np.any(abc <= 0) or any(not 0 < a < 180 for a in angles):
                raise ValueError("Invalid CP2K cell lengths/angles.")
            lattice = np.asarray(cellpar_to_cell(list(abc) + angles))
        elif set(vectors) == set("ABC"):
            lattice = np.array([vectors[a] for a in "ABC"])
        else:
            raise ValueError("Unsupported or incomplete CP2K CELL definition.")
        if abs(np.linalg.det(lattice)) < 1e-14:
            raise ValueError("CP2K cell is singular.")
    else:
        if scaled:
            raise ValueError("Scaled CP2K coordinates need a cell.")
        lattice = np.diag(np.ptp(coords, axis=0) + options.pop("vacuum", 15.0))
        coords = (
            coords
            - coords.min(axis=0)
            + 0.5 * (np.diag(lattice) - np.ptp(coords, axis=0))
        )
    fixed = np.zeros((len(species), 3), dtype=bool)
    for group in constraints:
        if set(group["components"]) - set("XYZ"):
            raise ValueError("Invalid CP2K fixed components.")
        for index in group["indices"]:
            if not 1 <= index <= len(species):
                raise ValueError("CP2K fixed atom index out of range.")
            for axis in group["components"]:
                fixed[index - 1, "XYZ".index(axis)] = True
    info = dict(options.pop("io_metadata", {}))
    if constraints:
        info["constraint_basis"] = "fractional"
    options.setdefault("pbc", periodic if periodic is not None else [cell_seen] * 3)
    return structure_class(
        lattice,
        species,
        coords,
        coords_are_cartesian=not scaled,
        fixed_atoms=fixed if constraints else None,
        io_metadata=info,
        **options,
    )


def read_gaussian(filename, structure_class, **options):
    """Function: Read Gaussian Cartesian inputs or the legacy final output geometry.

    Args:
        filename: Gaussian input/output path; inline Cartesian input is supported.
        structure_class: Core constructor.
        **options: Additional constructor options and molecular vacuum.
    Returns: Geometry with fixed atoms and declared electronic state preserved.
    Usage: read_gaussian(path, Structure).
    """
    from canvas.geometry.io.structure_reader import StructureReader

    lines = Path(filename).read_text().splitlines()
    output = any(
        "Entering Gaussian System" in line or "Cite this work as:" in line
        for line in lines[:100]
    )
    metadata = dict(options.pop("io_metadata", {}))
    fixed = None
    if output:
        species, coords, tv = StructureReader._parse_gaussian_output(lines)
    else:
        if any("--link1--" in line.lower() for line in lines):
            raise ValueError(
                "Multiple Gaussian input jobs require explicit job selection."
            )
        route = next(
            (i for i, line in enumerate(lines) if line.strip().startswith("#")), None
        )
        if route is None:
            raise ValueError("Gaussian route section is missing.")
        state = next(
            (
                i
                for i in range(route + 1, len(lines))
                if re.fullmatch(r"\s*[+-]?\d+\s+\d+\s*", lines[i])
            ),
            None,
        )
        if state is None:
            raise ValueError("Gaussian charge/multiplicity is missing.")
        charge, spin = map(int, lines[state].split())
        if spin < 1:
            raise ValueError("Gaussian multiplicity must be positive.")
        metadata.update(charge=charge, multiplicity=spin)
        route_text = " ".join(
            lines[
                route : next(
                    (j for j in range(route + 1, len(lines)) if not lines[j].strip()),
                    state,
                )
            ]
        ).lower()
        factor = (
            BOHR
            if re.search(r"units\s*=\s*\(?\s*(bohr|au|a\.u\.)", route_text)
            else 1.0
        )
        species, coords, tv, fixed = [], [], [], []
        for line in lines[state + 1 :]:
            if not line.strip():
                break
            fields = line.replace(",", " ").split()
            if len(fields) not in (4, 5):
                raise ValueError("Only Gaussian Cartesian atom records are supported.")
            symbol = fields[0].capitalize()
            frozen = False
            if len(fields) == 5:
                if fields[1] not in ("0", "-1"):
                    raise ValueError("Unsupported Gaussian Cartesian freeze code.")
                frozen = fields[1] == "-1"
            position = [number(v) * factor for v in fields[-3:]]
            if symbol.lower() == "tv":
                tv.append(position)
            else:
                species.append(symbol)
                coords.append(position)
                fixed.append([frozen] * 3)
    if not species:
        raise ValueError("Gaussian contains no supported atoms.")
    coords = np.array(coords)
    if tv:
        if len(tv) > 3:
            raise ValueError("Gaussian supports at most three translation vectors.")
        lattice = np.array(
            tv + (np.eye(3)[len(tv) :] * options.pop("vacuum", 15.0)).tolist()
        )
        if abs(np.linalg.det(lattice)) < 1e-14:
            raise ValueError("Gaussian translation vectors are dependent.")
    else:
        lattice, coords, _ = StructureReader._center_and_box_molecule(
            coords, options.pop("vacuum", 15.0)
        )
    options.setdefault("pbc", [i < len(tv) for i in range(3)])
    options.setdefault("comment", Path(filename).name)
    return structure_class(
        lattice,
        species,
        coords,
        coords_are_cartesian=True,
        fixed_atoms=fixed,
        io_metadata=metadata,
        **options,
    )
