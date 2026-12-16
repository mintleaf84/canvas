"""LAMMPS data import and text dump interchange without inferred type chemistry.

Distances use angstrom internally, forces eV/angstrom and velocities angstrom/fs.
Data files have no boundary flags: callers may override the periodic default.
Dump coordinates remain unwrapped and source row ordering is retained.
"""

from __future__ import annotations

import math
import operator
from pathlib import Path
import re

import numpy as np


def _dot3(first, second):
    """Return a separately rounded three-term Cartesian scalar product.

    Inputs are length-three rows in compatible units; no mutation. The fixed order
    matches the independent restricted-prism frame. Example: _dot3([1,0,0], [2,3,4]) == 2.
    """
    return ((float(first[0]) * float(second[0]) + float(first[1]) * float(second[1]))
            + float(first[2]) * float(second[2]))


class _RestrictedPrism:
    """Unreduced LAMMPS frame from residual-normalized Cartesian axes.

    Unlike subtracting nearly equal squared lengths, normalization of b-(b.e0)e0
    retains small perpendicular cell components. No wrapping or lattice reduction.
    """

    def __init__(self, cell):
        """Own the orthonormal frame and lower-triangular angstrom cell.

        Borrowed finite right-handed nonsingular row cell; callers validate it.
        Example: prism = _RestrictedPrism(np.diag([4., 3., 2.])).
        """
        a, b, _ = np.asarray(cell, dtype=float)
        first = a * (1.0 / math.sqrt(_dot3(a, a)))
        projection = _dot3(b, first)
        residual = b - projection * first
        second = residual * (1.0 / math.sqrt(_dot3(residual, residual)))
        third = np.array([first[1]*second[2] - first[2]*second[1],
                          first[2]*second[0] - first[0]*second[2],
                          first[0]*second[1] - first[1]*second[0]])
        self.axes = np.array([first, second, third])
        self.cell = np.array([[_dot3(row, axis) if j <= i else 0.
                               for j, axis in enumerate(self.axes)]
                              for i, row in enumerate(cell)])

    def vector_to_lammps(self, vectors):
        """Rotate owned vector output by v'=v E^T, retaining shape and physical units.

        Borrowed (...,3) vectors are not wrapped or mutated. Scalar products use
        the same explicit order for one/many rows. Example: prism.vector_to_lammps([1,2,3]).
        """
        values = np.asarray(vectors, dtype=float)
        output = np.empty_like(values)
        for index in np.ndindex(values.shape[:-1]):
            output[index] = [_dot3(values[index], axis) for axis in self.axes]
        return output


def _write_velocities(structure, prism, units, options):
    """Rotate validated velocity rows with one final float64 unit-conversion cast.

    Declared units are ase or angstrom/fs; lammps is data-only target-style input.
    Extended dot*forward/denominator avoids intermediate binary64 rotation/unit
    rounding and ASE momentum artifacts. np.longdouble is platform-defined (64
    significand bits on tested Intel macOS, possibly53 elsewhere); no universal
    correctly-rounded sum is promised. Final nonfinite float64 raises ValueError.
    Shape/order are retained without mutation. Example: values =
    _write_velocities(structure, prism, 'metal', {}).
    """
    from .lammps_units import convert
    from canvas.geometry.io.physical import fs

    unit = options.get('velocity_unit',
                       getattr(structure, 'io_metadata', {}).get('velocity_unit'))
    wide = np.longdouble
    forward = wide(1.0 if unit == 'lammps' else convert(1., 'velocity', 'ASE', units))
    denominator = wide(fs if unit == 'angstrom/fs' else 1.0)
    values = np.asarray(np.asarray(structure.velocities, dtype=float), dtype=wide)
    axes = np.asarray(prism.axes, dtype=wide)
    output = np.empty(values.shape, dtype=float)
    for index in np.ndindex(values.shape[:-1]):
        row = values[index]
        for j in range(3):
            total = row[0] * axes[j, 0]
            total += row[1] * axes[j, 1]
            total += row[2] * axes[j, 2]
            output[index + (j,)] = total * forward / denominator
    if not np.all(np.isfinite(output)):
        raise ValueError('Velocity export exceeds binary64 range')
    return output


def _units(options):
    """Function: Validate a physical LAMMPS units style.

    Args:
        options: Format options with optional units (default metal).
    Returns:
        Supported dimensional units style.
    Usage:
        units = _units({'units': 'real'})
    """
    from .lammps_units import UNITSETS

    units = options.get('units', 'metal')
    if units not in UNITSETS or units == 'ASE':
        raise ValueError(f'Unsupported LAMMPS units style: {units!r}.')
    return units


def _mapping(options):
    """Function: Validate explicit atom type to element mappings.

    Args:
        options: type_map dictionary or one-based specorder list.
    Returns:
        Integer type to element-symbol dictionary.
    Usage:
        mapping = _mapping({'specorder': ['Si', 'O']})
    """
    from canvas.geometry.io.physical import atomic_numbers

    if options.get('type_map') is not None and options.get('specorder') is not None:
        raise ValueError('Supply type_map or specorder, not both.')
    values = options.get('type_map')
    if values is None:
        values = dict(enumerate(options.get('specorder') or [], 1))
    result = {}
    for key, symbol in values.items():
        number = int(key)
        if number < 1 or str(number) != str(key) or symbol not in atomic_numbers:
            raise ValueError('type_map requires positive integer types and element symbols.')
        result[number] = symbol
    return result


def _ids(values, count):
    """Function: Validate unique positive atom identifiers without reordering.

    Args:
        values: Source identifiers.
        count: Expected atom count.
    Returns:
        One-dimensional integer identifiers.
    Usage:
        ids = _ids([20, 4], 2)
    """
    raw = np.asarray(values)
    ids = raw.astype(int)
    if (ids.shape != (count,) or np.any(ids <= 0)
            or len(np.unique(ids)) != count or np.any(raw.astype(float) != ids)):
        raise ValueError('LAMMPS atom IDs must be unique positive integers.')
    return ids


def _dump_geometry(block):
    """Return accurate restricted cell/origin in source units, or no correction.

    Exact partial summation rounds the parsed binary64 bounds/tilts once, retaining
    narrow extents at large origins. The frame parser handles general triclinic boxes separately.
    Example: geometry = _dump_geometry(frame_lines).
    """
    labels = block[4].split()[3:]
    if labels and labels[0] == 'abc':
        return None
    bounds = [list(map(float, row.split())) for row in block[5:8]]
    if all(len(row) == 2 for row in bounds):
        xy = xz = yz = 0.0
    elif all(len(row) == 3 for row in bounds):
        tilts = [row[2] for row in bounds]
        xy, xz, yz = [tilts[labels.index(name)] for name in ('xy', 'xz', 'yz')]
    else:
        return None
    if not all(math.isfinite(value) for row in bounds for value in row):
        return None
    try:
        lengths = [math.fsum([bounds[0][1], -bounds[0][0], -abs(xy), -abs(xz)]),
                   math.fsum([bounds[1][1], -bounds[1][0], -abs(yz)]),
                   bounds[2][1] - bounds[2][0]]
        origin = [math.fsum([bounds[0][0], -min(0., xy), -min(0., xz)]),
                  math.fsum([bounds[1][0], -min(0., yz)]), bounds[2][0]]
    except OverflowError:
        return None
    if not all(math.isfinite(value) and value > 0. for value in lengths):
        return None
    vectors = [[lengths[0], 0., 0.], [xy, lengths[1], 0.], [xz, yz, lengths[2]]]
    return np.asarray(vectors), np.asarray(origin)


def _read_dump(text, mapping, units):
    """Function: Parse complete dump frames and preserve IDs and origins.

    Args:
        text: Text dump contents.
        mapping: Explicit type-to-element map, used without an element column.
        units: Dimensional LAMMPS units style.
    Returns:
        Ordered CANVAS frames frames with physical positions and aligned properties.
    Usage:
        frames = _read_dump(text, {1: 'Si'}, 'metal')
    """
    from .lammps_units import convert
    from .lammps_units import dump_frame

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    frames = []
    offset = 0
    while offset < len(lines):
        block = lines[offset:]
        if (len(block) < 9 or block[0] != 'ITEM: TIMESTEP'
                or block[2] != 'ITEM: NUMBER OF ATOMS'
                or not block[4].startswith('ITEM: BOX BOUNDS ')
                or not block[8].startswith('ITEM: ATOMS ')):
            raise ValueError('Malformed LAMMPS dump frame header.')
        timestep, count = int(block[1]), int(block[3])
        if count <= 0 or len(block) < 9 + count:
            raise ValueError('Incomplete LAMMPS dump atom records.')
        columns = block[8].split()[2:]
        rows = [line.split() for line in block[9:9 + count]]
        if len(set(columns)) != len(columns) or any(len(row) != len(columns) for row in rows):
            raise ValueError('LAMMPS dump columns do not match atom records.')
        for group in [('x', 'y', 'z'), ('xs', 'ys', 'zs'), ('xu', 'yu', 'zu'),
                      ('xsu', 'ysu', 'zsu'), ('vx', 'vy', 'vz'), ('fx', 'fy', 'fz')]:
            present = [name in columns for name in group]
            if any(present) and not all(present):
                raise ValueError(f'Incomplete LAMMPS dump vector columns: {group}.')
        ids = (_ids([row[columns.index('id')] for row in rows], count)
               if 'id' in columns else None)
        if 'element' not in columns:
            if 'type' not in columns or not mapping:
                raise ValueError('LAMMPS dump needs an element column, type_map or specorder.')
            type_index = columns.index('type')
            try:
                symbols = [mapping[int(row[type_index])] for row in rows]
            except (KeyError, ValueError) as exc:
                raise ValueError('Incomplete LAMMPS atom type mapping.') from exc
            columns.append('element')
            rows = [row + [symbol] for row, symbol in zip(rows, symbols)]
        atoms = dump_frame(block,columns,rows,units)
        geometry = _dump_geometry(block)
        if geometry is not None:
            cell, origin = [convert(value, 'distance', units, 'ASE') for value in geometry]
            atoms.set_cell(cell, scale_atoms=False)
            atoms.set_celldisp(origin)
            if 'x' not in columns and ('xs' in columns or 'xu' not in columns):
                names = ('xs', 'ys', 'zs') if 'xs' in columns else ('xsu', 'ysu', 'zsu')
                scaled = np.asarray([[float(row[columns.index(name)]) for name in names]
                                     for row in rows])
                atoms.set_scaled_positions(scaled)
        origin = np.asarray(atoms.get_celldisp()).reshape(3)
        if 'x' not in columns and ('xs' in columns or 'xu' not in columns):
            atoms.positions += origin
        if not np.isfinite(atoms.positions).all() or not np.isfinite(atoms.cell).all():
            raise ValueError('LAMMPS coordinates and cell must be finite.')
        if ids is not None:
            atoms.new_array('id', ids)
        if 'type' in columns and 'type' not in atoms.arrays:
            atoms.new_array('type', np.asarray([row[columns.index('type')] for row in rows],
                                               dtype=int))
        for name in columns:
            if name.startswith(('c_', 'f_', 'v_', 'd_', 'd2_', 'i_', 'i2_')):
                values = atoms.arrays.get(name)
                if values is not None and values.shape == (count, 1):
                    atoms.arrays[name] = values[:, 0].copy()
        atoms.info.update(timestep=timestep, lammps_origin=origin.tolist(),
                          lammps_units=units)
        frames.append(atoms)
        offset += 9 + count
    if not frames:
        raise ValueError('LAMMPS dump contains no frames.')
    return frames


def _read_data(text, mapping, units, options):
    """Function: Read data with explicit chemistry or an unambiguous mass match.

    Args:
        text: Data file contents.
        mapping: Explicit type-to-element mapping.
        units: Dimensional LAMMPS units style.
        options: Optional atom_style, pbc and read_image_flags (default False).
    Returns:
        CANVAS frames preserving source atom order and identifiers. Masses divide by the
        rounded ASE-to-style factor; no lower precision or output rounding is used.
    Usage:
        atoms = _read_data(text, {1: 'C'}, 'metal', {})
    """
    from .lammps_units import convert
    from canvas.geometry.io.physical import atomic_masses, chemical_symbols
    from .lammps_units import data_frame

    if not mapping:
        masses = re.search(r'^[ \t]*Masses\s*(?:#.*)?\n(.*?)(?=^[ \t]*[A-Za-z]|\Z)',
                           text, re.M | re.S)
        if masses:
            for line in masses[1].splitlines():
                fields = line.split('#', 1)[0].split()
                if not fields:
                    continue
                mass = float(fields[1]) / convert(1., 'mass', 'ASE', units)
                matches = np.flatnonzero(np.abs(atomic_masses[1:] - mass) < .01) + 1
                if len(matches) != 1:
                    raise ValueError('Ambiguous/non-elemental mass; supply type_map or specorder.')
                mapping[int(fields[0])] = chemical_symbols[matches[0]]
        if not mapping:
            raise ValueError('LAMMPS data requires type_map, specorder or reliable elemental masses.')
    section = re.search(r'^[ \t]*Atoms\s*(?:#([^\n]*))?\n(.*?)(?=^[ \t]*[A-Za-z]|\Z)',
                        text, re.M | re.S)
    records = [] if section is None else [line.split('#', 1)[0].split()
                                           for line in section[2].splitlines()
                                           if line.split('#', 1)[0].strip()]
    style = options.get('atom_style')
    if style is None and section is not None and section[1]:
        style = section[1].strip()
    if style is None and records:
        style = 'atomic' if len(records[0]) in (5, 8) else 'full'
    if style is not None and style not in {'atomic', 'charge', 'full'}:
        raise ValueError('Supported LAMMPS atom_style values: atomic, charge, full.')
    try:
        atoms = data_frame(text,records,mapping,style,units,options.get("read_image_flags",False))
    except (KeyError, IndexError, StopIteration) as exc:
        raise ValueError('Malformed LAMMPS data or incomplete atom type mapping.') from exc
    _ids(atoms.arrays['id'], len(atoms))
    # Decode mass using the forward physical scale, without a second rounded
    # reverse coefficient. This improves the retained O/Si exact-input errors.
    mass_section = re.search(r'^[ \t]*Masses\s*(?:#.*)?\n(.*?)(?=^[ \t]*[A-Za-z]|\Z)',
                             text, re.M | re.S)
    if mass_section:
        mass_by_type = {int(fields[0]): float(fields[1])
                        for line in mass_section[1].splitlines()
                        if (fields := line.split('#', 1)[0].split())}
        factor = convert(1., 'mass', 'ASE', units)
        existing = atoms.get_masses()
        atoms.set_masses([mass_by_type[int(atom_type)] / factor
                          if int(atom_type) in mass_by_type else existing[index]
                          for index, atom_type in enumerate(atoms.arrays['type'])])
    if style in ('charge', 'full'):
        charge_column = 2 if style == 'charge' else 3
        charges = convert(np.array([float(row[charge_column]) for row in records]),
                          'charge', units, 'ASE')
        atoms.set_initial_charges(charges)
        atoms.set_array('mmcharges', charges.copy())
    if style == 'full':
        atoms.set_array('mol-id', np.array([int(row[1]) for row in records]))
    base_width = {'atomic': 5, 'charge': 6, 'full': 7}[style]
    has_images = [len(row) == base_width + 3 for row in records]
    if any(has_images) and not all(has_images):
        raise ValueError('LAMMPS image flags must be supplied for every atom.')
    if all(has_images) and records and not options.get('read_image_flags', False):
        atoms.set_array('image_flags', np.array([[int(v) for v in row[-3:]] for row in records]))
    if not np.isfinite(atoms.positions).all() or not np.isfinite(atoms.cell).all():
        raise ValueError('LAMMPS coordinates and cell must be finite.')
    atoms.set_pbc(options.get('pbc', True))
    origin = np.asarray(atoms.get_celldisp()).reshape(3)
    for axis, label in enumerate('xyz'):
        bound = re.search(r'^\s*(\S+)\s+\S+\s+' + label + r'lo\s+' + label + r'hi(?:\s|$)', text, re.M)
        if bound:
            origin[axis] = float(bound[1])
    origin = convert(origin, 'distance', units, 'ASE')
    atoms.info.update(lammps_origin=origin.tolist(), lammps_units=units,
                      lammps_atom_style=style)
    topology = {name: int(count) for count, name in
                re.findall(r'^\s*(\d+)\s+(bonds|angles|dihedrals|impropers)\s*$', text, re.M)
                if int(count)}
    if topology:
        atoms.info['lammps_topology'] = topology
    return atoms


def read(filename, format_name, structure_class, **options):
    """Function: Import LAMMPS data or ordered text dump frames.

    Args:
        filename: Source text file path.
        format_name: lammps (data) or lammps-dump.
        structure_class: Structure class accepted by the shared frame converter.
        **options: index=0 (None for all, negative allowed), units='metal',
            type_map or specorder; data also accepts atom_style and pbc.
            Data read_image_flags=False preserves coordinates and image flags;
            True explicitly adds image translations and consumes the flags.
    Returns:
        One Structure, or a list when index=None; positions are angstrom. Data-file
        velocities convert once to angstrom/fs from parsed values, without an ASE
        momentum roundtrip. Missing/malformed records retain parser validation.
    Usage:
        frames = read('run.dump', 'lammps-dump', Structure, index=None,
                      specorder=['Si', 'O'])
    """
    from .ase_bridge import from_ase

    units, mapping = _units(options), _mapping(options)
    text = Path(filename).read_text()
    if format_name == 'lammps-dump':
        frames = _read_dump(text, mapping, units)
    elif format_name == 'lammps':
        frames = [_read_data(text, mapping, units, options)]
    else:
        raise ValueError(f'Unsupported LAMMPS format: {format_name}.')
    raw_velocity = {}
    if format_name == 'lammps':
        section = re.search(r'^[ \t]*Velocities\s*(?:#.*)?\n(.*?)(?=^[ \t]*[A-Za-z]|\Z)',
                            text, re.M | re.S)
        if section:
            raw_velocity = {int(fields[0]): list(map(float, fields[1:4]))
                            for line in section[1].splitlines()
                            if (fields := line.split('#', 1)[0].split())}

    def convert_frame(atoms):
        """Decode one frame, retaining direct physical data-file velocities.

        One style-to-angstrom/fs factor avoids the ASE velocity/momentum roundtrip.
        IDs preserve source order. Example: result = convert_frame(frames[0]).
        """
        result = from_ase(atoms, structure_class)
        if raw_velocity:
            from .lammps_units import convert
            from canvas.geometry.io.physical import fs
            values = np.array([raw_velocity[int(atom_id)] for atom_id in atoms.arrays['id']])
            result.velocities = values * (fs / convert(1., 'velocity', 'ASE', units))
        return result

    index = options.get('index', 0)
    if index is None:
        return [convert_frame(atoms) for atoms in frames]
    if isinstance(index, bool):
        raise TypeError('index must be an integer or None.')
    return convert_frame(frames[operator.index(index)])



def _check_export(structure):
    """Function: Reject source data that standard LAMMPS records cannot retain.

    Args:
        structure: Core structure with fixed masks and optional topology metadata.
    Returns:
        None; raises ValueError before emitting incomplete records.
    Usage:
        _check_export(structure)
    """
    info = getattr(structure, 'io_metadata', {})
    if (info.get('lammps_topology') or info.get('bonds')
            or any(key in structure.site_properties for key in
                   ('bonds', 'angles', 'dihedrals', 'impropers'))):
        raise ValueError('LAMMPS export cannot preserve force-field topology.')
    if structure.fixed_atoms is not None and np.any(structure.fixed_atoms):
        raise ValueError('LAMMPS export cannot preserve fixed_atoms constraints.')

def _export_types(atoms, mapping):
    """Function: Retain explicit type identities and validate their chemistry.

    Args:
        atoms: ASE atoms with optional positive integer type array.
        mapping: Explicit type-to-element map, populated when absent.
    Returns:
        Integer types aligned with the original atom order.
    Usage:
        types = _export_types(atoms, {1: 'C', 2: 'C'})
    """
    symbols = atoms.get_chemical_symbols()
    if 'type' in atoms.arrays:
        types = np.asarray(atoms.arrays['type'])
        if types.shape != (len(atoms),) or types.dtype.kind not in 'iu' or np.any(types < 1):
            raise ValueError('LAMMPS types must be positive integers.')
        explicit = bool(mapping)
        for number, symbol in zip(types, symbols):
            if (explicit and number not in mapping) or (number in mapping and mapping[number] != symbol):
                raise ValueError('LAMMPS atom type mapping conflicts with source types/elements.')
            mapping[int(number)] = symbol
        return types.copy()
    if not mapping:
        mapping.update(enumerate(dict.fromkeys(symbols), 1))
    reverse = {}
    for number, symbol in mapping.items():
        reverse.setdefault(symbol, []).append(number)
    if any(len(reverse.get(symbol, [])) != 1 for symbol in symbols):
        raise ValueError('Ambiguous or incomplete LAMMPS atom type mapping; supply per-atom types.')
    return np.array([reverse[symbol][0] for symbol in symbols])


def write(frames, format_name, **options):
    """Function: Serialize ordered structures to a dimensional LAMMPS text dump.

    Args:
        frames: Ordered Structure sequence; no wrapping or sorting is performed.
        format_name: lammps-dump. Existing facade owns legacy data writing.
        **options: units='metal', optional type_map/specorder and timestep.
            Origin/timestep metadata are preserved. Site id/type arrays are used
            when provided; positions, forces and velocities rotate with the cell.
    Returns:
        Dump text with element names, explicit IDs and boundary flags. The residual-
        normalized frame rotates all vectors without Gram difference-of-squares,
        wrapping or lattice reduction; scalar rounding is independent of row count.
    Usage:
        text = write([structure], 'lammps-dump', units='real')
    """
    from .lammps_units import convert
    from .ase_bridge import to_ase

    if format_name != 'lammps-dump':
        raise ValueError('LAMMPS data output is provided by StructureWriter.')
    units, mapping = _units(options), _mapping(options)
    output = []
    if not frames:
        raise ValueError('LAMMPS dump requires at least one frame.')
    for frame_index, structure in enumerate(frames):
        _check_export(structure)
        atoms = to_ase(structure, options)
        if len(atoms) == 0 or np.linalg.det(atoms.cell) <= 0:
            raise ValueError('LAMMPS dump requires atoms and a right-handed nonzero cell.')
        prism = _RestrictedPrism(atoms.cell.array)
        cell = convert(prism.cell, 'distance', 'ASE', units)
        origin = np.asarray(getattr(structure, 'io_metadata', {}).get('lammps_origin', [0., 0., 0.]))
        if origin.shape != (3,) or not np.isfinite(origin).all():
            raise ValueError('lammps_origin must contain three finite angstrom values.')
        origin = convert(prism.vector_to_lammps(origin), 'distance', 'ASE', units)
        xlo, ylo, zlo = origin
        lx, ly, lz = np.diag(cell)
        xy, xz, yz = cell[1, 0], cell[2, 0], cell[2, 1]
        bounds = [[xlo + min(0., xy, xz, xy + xz), xlo + lx + max(0., xy, xz, xy + xz), xy],
                  [ylo + min(0., yz), ylo + ly + max(0., yz), xz],
                  [zlo, zlo + lz, yz]]
        ids = _ids(atoms.arrays.get('id', np.arange(1, len(atoms) + 1)), len(atoms))
        symbols = atoms.get_chemical_symbols()
        types = _export_types(atoms, mapping)
        columns = ['id', 'type', 'element', 'x', 'y', 'z']
        positions = convert(prism.vector_to_lammps(atoms.positions), 'distance', 'ASE', units)
        quantities = [positions]
        if atoms.has('initial_charges'):
            columns.append('q')
            quantities.append(convert(atoms.get_initial_charges()[:, None], 'charge', 'ASE', units))
        if atoms.has('momenta'):
            columns.extend(['vx', 'vy', 'vz'])
            quantities.append(_write_velocities(structure, prism, units, options))
        forces = atoms.calc.results.get('forces') if atoms.calc is not None else atoms.arrays.get('forces')
        if forces is not None:
            columns.extend(['fx', 'fy', 'fz'])
            quantities.append(convert(prism.vector_to_lammps(np.asarray(forces)), 'force', 'ASE', units))
        custom = []
        for name, values in atoms.arrays.items():
            if not name.startswith(('c_', 'f_', 'v_', 'd_', 'd2_', 'i_', 'i2_')):
                continue
            array = np.asarray(values)
            if array.shape == (len(atoms), 1):
                array = array[:, 0]
            if (array.shape != (len(atoms),) or array.dtype.kind not in 'iuf'
                    or not np.isfinite(array).all() or any(c.isspace() for c in name)):
                raise ValueError(f'Unsupported LAMMPS custom scalar column: {name}.')
            columns.append(name)
            custom.append(array)
        if custom:
            original_units = atoms.info.get('lammps_units', units)
            if original_units != units or not np.allclose(prism.vector_to_lammps(np.eye(3)), np.eye(3), atol=1e-12):
                raise ValueError('Custom LAMMPS columns require unchanged units and Cartesian axes.')
        data = np.column_stack(quantities)
        if not np.isfinite(data).all():
            raise ValueError('LAMMPS atom fields must be finite.')
        step = options.get('timestep', getattr(structure, 'io_metadata', {}).get('timestep', frame_index))
        if isinstance(step, bool):
            raise ValueError('LAMMPS timestep must be an integer.')
        step = operator.index(step)
        output.extend(['ITEM: TIMESTEP', str(step), 'ITEM: NUMBER OF ATOMS', str(len(atoms)),
                       'ITEM: BOX BOUNDS xy xz yz ' + ' '.join('pp' if p else 'ff' for p in atoms.pbc)])
        output.extend(' '.join(f'{value:.16g}' for value in row) for row in bounds)
        output.append('ITEM: ATOMS ' + ' '.join(columns))
        output.extend(f'{int(atom_id)} {int(atom_type)} {symbol} ' + ' '.join(f'{value:.16g}' for value in row)
                      + ''.join(' ' + (str(int(array[i])) if array.dtype.kind in 'iu' else f'{array[i]:.16g}')
                                for array in custom)
                      for i, (atom_id, atom_type, symbol, row) in enumerate(zip(ids, types, symbols, data)))
    return '\n'.join(output) + '\n'


def write_data(structure, **options):
    """Function: Export a LAMMPS data record retaining imported atom identity.

    Args:
        structure: Core structure with optional id, type, mol-id and image_flags.
        **options: atom_style (atomic/charge/full), type_map or specorder,
            molecule_ids, units (default original lammps_units, otherwise metal).
            Imported angstrom/fs velocities convert to the target style;
            velocity_unit='lammps' explicitly supplies target-style velocities.
            No wrapping is performed. Force-field topology is rejected.
    Returns:
        Data text with rotated coordinates/vectors and preserved box origin.
        All-periodic boundaries are required: this format has no boundary flags;
        mixed/nonperiodic input raises ValueError instead of discarding its PBC.
    Usage:
        text = write_data(structure, atom_style='full', units='real')
    """
    from .lammps_units import convert
    from canvas.geometry.io.physical import atomic_masses, atomic_numbers
    from .ase_bridge import to_ase

    info = getattr(structure, 'io_metadata', {})
    _check_export(structure)
    units = _units({'units': options.get('units', info.get('lammps_units', 'metal'))})
    style = options.get('atom_style', info.get('lammps_atom_style', 'full'))
    if style not in ('atomic', 'charge', 'full'):
        raise ValueError('Supported LAMMPS atom_style values: atomic, charge, full.')
    bridge_options = dict(options)
    if options.get('velocity_unit') == 'lammps':
        bridge_options['velocity_unit'] = 'ase'
    atoms = to_ase(structure, bridge_options)
    if not np.all(atoms.pbc):
        raise ValueError('Format cannot represent requested pbc flags')
    if len(atoms) == 0 or np.linalg.det(atoms.cell) <= 0:
        raise ValueError('LAMMPS data requires atoms and a right-handed nonzero cell.')
    ids = _ids(atoms.arrays.get('id', np.arange(1, len(atoms) + 1)), len(atoms))
    mapping = _mapping(options)
    symbols = atoms.get_chemical_symbols()
    types = _export_types(atoms, mapping)
    molecules = np.asarray(options.get('molecule_ids', atoms.arrays.get('mol-id', np.ones(len(atoms), dtype=int))))
    if molecules.shape != (len(atoms),) or molecules.dtype.kind not in 'iu' or np.any(molecules < 0):
        raise ValueError('molecule_ids must contain N nonnegative integers.')
    image_flags = atoms.arrays.get('image_flags')
    if image_flags is not None:
        image_flags = np.asarray(image_flags)
        if image_flags.shape != (len(atoms), 3) or image_flags.dtype.kind not in 'iu':
            raise ValueError('image_flags must contain N integer triples.')
    prism = _RestrictedPrism(atoms.cell.array)
    cell = convert(prism.cell, 'distance', 'ASE', units)
    positions = convert(prism.vector_to_lammps(atoms.positions), 'distance', 'ASE', units)
    origin = np.asarray(info.get('lammps_origin', [0., 0., 0.]))
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError('lammps_origin must contain three finite angstrom values.')
    origin = convert(prism.vector_to_lammps(origin), 'distance', 'ASE', units)
    charges = convert(atoms.get_initial_charges(), 'charge', 'ASE', units)
    lines = [' '.join(str(structure.comment).split()) or '# LAMMPS data generated by ATOMKIT',
             '', f'{len(atoms)} atoms', f'{max(mapping)} atom types', '']
    for axis, label in enumerate('xyz'):
        lines.append(f'{origin[axis]:.16g} {origin[axis] + cell[axis, axis]:.16g} {label}lo {label}hi')
    lines.append(' '.join(f'{value:.16g}' for value in cell[[1, 2, 2], [0, 0, 1]]) + ' xy xz yz')
    # Masses is optional. A gap in numeric types has no known elemental mass;
    # omit the section rather than fabricate an unused type's identity.
    if set(mapping) == set(range(1, max(mapping) + 1)):
        lines.extend(['', 'Masses', ''])
        for number, symbol in sorted(mapping.items()):
            indices = np.flatnonzero(types == number)
            masses = atoms.get_masses()[indices]
            if len(masses) and not np.allclose(masses, masses[0], rtol=0, atol=1e-10):
                raise ValueError('LAMMPS data requires one mass per atom type.')
            mass = masses[0] if len(masses) else atomic_masses[atomic_numbers[symbol]]
            mass = convert(mass, 'mass', 'ASE', units)
            lines.append(f'{number} {mass:.16g}')
    lines.extend(['', f'Atoms # {style}', ''])
    for index, (atom_id, atom_type, position) in enumerate(zip(ids, types, positions)):
        fields = [str(atom_id)]
        if style == 'full':
            fields.append(str(molecules[index]))
        fields.append(str(atom_type))
        if style in ('charge', 'full'):
            fields.append(f'{charges[index]:.16g}')
        fields.extend(f'{value:.16g}' for value in position)
        if image_flags is not None:
            fields.extend(str(value) for value in image_flags[index])
        lines.append(' '.join(fields))
    if atoms.has('momenta'):
        velocities = _write_velocities(structure, prism, units, options)
        lines.extend(['', 'Velocities', ''])
        lines.extend(f'{atom_id} ' + ' '.join(f'{value:.16g}' for value in velocity)
                     for atom_id, velocity in zip(ids, velocities))
    return '\n'.join(lines) + '\n'
