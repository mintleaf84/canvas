"""Materials and molecular exchange adapters with explicit format limitations."""
from __future__ import annotations

from io import BytesIO, StringIO
import operator
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from canvas.geometry.io.ase_bridge import from_ase, to_ase

_FORMATS = {'xsd', 'car', 'arc', 'traj', 'mol', 'sdf', 'gro', 'res'}
_ARRAY_KEY = '_atomkit_site_arrays'


def _select(frames, index):
    """Function: Select the default/last/all interchange frames.

    Args:
        frames: Nonempty ordered structure list.
        index: Integer frame index or None for all.
    Returns:
        One structure or all structures; invalid indices raise ValueError.
    Usage:
        result = _select(frames, -1)
    """
    if not frames:
        raise ValueError('No structure frames were found.')
    if index is None:
        return frames
    if isinstance(index, bool):
        raise ValueError('Frame index must be an integer or None.')
    try:
        return frames[operator.index(index)]
    except (TypeError, IndexError) as exc:
        raise ValueError('Frame index is invalid or out of range.') from exc


def _car_properties(text, atoms_list):
    """Function: Restore CAR/ARC atom labels and partial charges.

    Args:
        text: BIOSYM archive text.
        atoms_list: Ordered CANVAS frames to enrich in place.
    Returns:
        None.
    Usage:
        _car_properties(text, images)
    """
    records, active = [], None
    for line in text.splitlines():
        if line.startswith('!DATE'):
            active = []
            records.append(active)
        elif active is not None and line.startswith('end'):
            active = None
        elif active is not None and line.strip() and not line.startswith('PBC'):
            fields = line.split()
            if len(fields) >= 9:
                active.append(fields)
    for atoms, rows in zip(atoms_list, records):
        if len(rows) != len(atoms):
            raise ValueError('Malformed CAR/ARC atom table.')
        atoms.set_initial_charges([float(row[8]) for row in rows])
        atoms.set_array('names', np.asarray([row[0] for row in rows]))


def _xsd_properties(text, atoms):
    """Function: Restore XSD molecular coordinates, labels, charges and bonds.

    Args:
        text: XML document parsed independently of ASE topology handling.
        atoms: CANVAS geometry to enrich in place.
    Returns:
        None.
    Usage:
        _xsd_properties(text, atoms)
    """
    root = ET.fromstring(text)
    nodes = list(root.iter('Atom3d'))
    if len(nodes) != len(atoms):
        raise ValueError('Unsupported XSD document with multiple atom mappings.')
    ids = {node.get('ID'): i for i, node in enumerate(nodes)}
    types = {'Single': 1, 'Double': 2, 'Triple': 3, 'Aromatic': 4}
    bonds = []
    for node in root.iter('Bond'):
        ends = node.get('Connects', '').split(',')
        if len(ends) != 2 or any(end not in ids for end in ends):
            raise ValueError('Invalid XSD bond atom reference.')
        bond_type = node.get('Type', 'Single')
        if bond_type not in types:
            raise ValueError(f'Unsupported XSD bond type: {bond_type}.')
        bonds.append([ids[ends[0]], ids[ends[1]], types[bond_type]])
    if bonds:
        atoms.info['bonds'] = bonds
    if any(node.get('Charge') is not None for node in nodes):
        atoms.set_initial_charges([float(node.get('Charge', '0')) for node in nodes])
    atoms.set_array('names', np.asarray([node.get('Name', symbol)
                                       for node, symbol in zip(nodes, atoms.get_chemical_symbols())]))


def read(filename, format_name, structure_class=None, **options):
    """Function: Import supported exchange files without guessing bond orders.

    Args:
        filename: Existing text or native binary ASE trajectory path.
        format_name: xsd, car, arc, traj, mol, sdf, gro or res.
        structure_class: Optional core constructor used for parsed structures.
        **options: index=0 selects first, negative integers select from the end,
            and index=None returns every frame in source order.
    Returns:
        One structure or an ordered list. Coordinates are angstrom; imported
        velocities are angstrom/fs. V2000 MOL/SDF supports explicit topology,
        charges and SDF properties; isotope/radical/stereo records are rejected.
    Usage:
        frames = read('movie.traj', 'traj', index=None)
    """
    if format_name not in _FORMATS:
        raise ValueError(f'Unsupported exchange format: {format_name}.')
    index = options.get('index', 0)
    if structure_class is None:
        from canvas.geometry.structures import Structure
        structure_class = Structure
    if format_name in ('mol', 'sdf'):
        from canvas.geometry.io.molecular import read_records
        frames = read_records(Path(filename).read_text(), structure_class)
        if format_name == 'mol' and len(frames) != 1:
            raise ValueError('MOL supports only one structure; use SDF for multiple records.')
        return _select(frames, index)
    if format_name == 'traj':
        from .trajectory_frames import read_traj
        images = read_traj(filename)
        for atoms in images:
            for name, array in atoms.info.pop(_ARRAY_KEY, {}).items():
                atoms.set_array(name, np.asarray(array))
    elif format_name == 'res':
        from .exchange_frames import read_res
        text = Path(filename).read_text()
        atoms = read_res(text)
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        # Older ASE writers put None in unknown AIRSS title fields. Recover only
        # known values after checking the title's atom count and physical volume.
        title = next((line.split() for line in lines if line.startswith('TITL ')), [])
        try:
            if (len(title) >= 8 and int(title[7]) == len(atoms)
                    and np.isclose(float(title[3]), atoms.get_volume())):
                for name, column in (('pressure', 2), ('energy', 4)):
                    if title[column] != 'None':
                        atoms.info.setdefault(name, float(title[column]))
                if title[1] != 'None':
                    atoms.info.setdefault('name', title[1])
        except ValueError:
            pass  # Generic SHELX titles need not contain AIRSS metadata.
        start = next(i for i, line in enumerate(lines) if line.startswith('SFAC ')) + 1
        rows = [line.split() for line in lines[start:lines.index('END', start)]]
        if len(rows) != len(atoms) or any(len(row) not in (6, 7) for row in rows):
            raise ValueError('Unsupported RES atom table.')
        occupancy = np.array([float(row[5]) for row in rows])
        if not np.isfinite(occupancy).all() or np.any((occupancy < 0) | (occupancy > 1)):
            raise ValueError('RES occupancy must lie in [0, 1]; free-variable expressions are unsupported.')
        atoms.set_array('occupancy', occupancy)
        if any(len(row) == 7 for row in rows):
            if not all(len(row) == 7 for row in rows):
                raise ValueError('RES spin values must be provided for every atom.')
            atoms.set_initial_magnetic_moments([float(row[6]) for row in rows])
        images = [atoms]
    else:
        from .exchange_frames import read_images
        images = read_images(filename, format_name)
        if format_name in ('car', 'arc'):
            _car_properties(Path(filename).read_text(), images)
        elif format_name == 'xsd':
            _xsd_properties(Path(filename).read_text(), images[0])
        elif format_name == 'gro':
            images[0].set_array('names', images[0].get_array('atomtypes'))
            if not np.any(images[0].cell):
                images[0].set_pbc(False)
    return _select([from_ase(atoms, structure_class) for atoms in images], index)


def _validate(images, format_name):
    """Function: Reject unrepresentable frame cardinality and boundary conditions.

    Args:
        images: Ordered CANVAS structures.
        format_name: Canonical export format name.
    Returns:
        None; raises ValueError before serialization on unsupported inputs.
    Usage:
        _validate(images, 'xsd')
    """
    if not images:
        raise ValueError('At least one structure is required.')
    if format_name != 'traj' and any(atoms.constraints for atoms in images):
        raise ValueError(f'{format_name.upper()} export does not preserve fixed_atoms constraints; use TRAJ.')
    if format_name not in ('arc', 'traj', 'sdf') and len(images) != 1:
        raise ValueError(f'{format_name.upper()} supports only one structure in a single file.')
    if format_name in ('xsd', 'car', 'arc', 'gro', 'res'):
        for atoms in images:
            if atoms.pbc.any() and not atoms.pbc.all():
                raise ValueError(f'{format_name.upper()} cannot represent partial periodic PBC.')
            if atoms.pbc.any() and abs(np.linalg.det(atoms.cell)) < 1e-14:
                raise ValueError('Periodic cell must be nonsingular.')
    if format_name == 'res' and not images[0].pbc.all():
        raise ValueError('RES requires a fully periodic cell.')
    if format_name == 'arc' and any(not np.array_equal(atoms.pbc, images[0].pbc) for atoms in images):
        raise ValueError('ARC requires identical periodic PBC flags for every frame.')


def write(frames, format_name, **options):
    """Function: Serialize exchange geometry or a native binary ASE trajectory.

    Args:
        frames: Explicit ordered sequence of core structures, never mutated.
        format_name: xsd, car, arc, traj, mol, sdf, gro or res.
        **options: Shared bridge options, including explicit velocity_unit when
            source velocities lack unit metadata.
    Returns:
        Text for ordinary formats; bytes containing ASE's native ULM trajectory
        for traj. CAR/ARC/RES use canonical cell orientation. MOL/SDF requires
        explicit zero-based io_metadata['bonds'] for polyatomic structures.
        Nonstandard trajectory site arrays use a reserved ASE info entry.
        Fixed constraints are preserved by traj; other exports reject them.
        RES preserves occupancies and scalar collinear moments; vector moments
        are rejected. MOL/SDF rejects non-singlet or inconsistent charge metadata.
    Usage:
        payload = write([structure], 'traj')
    """
    if format_name not in _FORMATS:
        raise ValueError(f'Unsupported exchange format: {format_name}.')
    images = [to_ase(frame, options) for frame in frames]
    _validate(images, format_name)
    if format_name in ('mol', 'sdf'):
        from canvas.geometry.io.molecular import write_records
        return write_records(images, sdf=format_name == 'sdf')
    if format_name == 'traj':
        from .trajectory_frames import encode, write_traj
        for atoms in images:
            try:
                encode(atoms.info)
            except (TypeError, ValueError) as exc:
                raise ValueError('Trajectory metadata must be ASE JSON serializable.') from exc
        buffer = BytesIO()
        for atoms in images:
            if _ARRAY_KEY in atoms.info:
                raise ValueError(f'{_ARRAY_KEY} is reserved for native trajectory site arrays.')
            atoms.info[_ARRAY_KEY] = {name: array.copy() for name, array in atoms.arrays.items()
                                       if name not in ('numbers', 'positions', 'momenta')}
        write_traj(buffer, images)
        return buffer.getvalue()
    if format_name == 'res':
        from .exchange_frames import res_text
        # RES stores fractions in a canonical cell. Preserve unwrapped fractions.
        atoms = images[0]
        lines = res_text(atoms).splitlines()
        occupancy = np.asarray(atoms.arrays.get('occupancy', np.ones(len(atoms))), dtype=float)
        if (occupancy.shape != (len(atoms),) or not np.isfinite(occupancy).all()
                or np.any((occupancy < 0) | (occupancy > 1))):
            raise ValueError('RES occupancy must contain N finite values in [0, 1].')
        moments = atoms.get_initial_magnetic_moments() if atoms.has('initial_magmoms') else None
        if moments is not None and moments.shape != (len(atoms),):
            raise ValueError('RES supports only scalar collinear magnetic moments.')
        if moments is not None:
            prefix, suffix = lines[0].rsplit(' 0.0 0.0 ', 1)
            lines[0] = f'{prefix} {moments.sum():.12g} {np.abs(moments).sum():.12g} {suffix}'
        offset = next(i for i, line in enumerate(lines) if line.startswith('SFAC ')) + 1
        for i in range(len(atoms)):
            fields = lines[offset + i].split()
            fields[5] = f'{occupancy[i]:.12g}'
            if moments is not None:
                fields.append(f'{moments[i]:.12g}')
            lines[offset + i] = ' '.join(fields)
        return '\n'.join(lines) + '\n'
    if format_name in ('car', 'arc'):
        from .exchange_frames import write_dmol_car
        records = []
        for atoms in images:
            buffer = StringIO()
            write_dmol_car(buffer, atoms)
            lines = buffer.getvalue().splitlines()
            offset = 5 if atoms.pbc.all() else 4
            charges = atoms.get_initial_charges()
            names = atoms.arrays.get('names')
            for i in range(len(atoms)):
                fields = lines[offset + i].rsplit(None, 1)
                lines[offset + i] = fields[0] + f' {charges[i]:.8f}'
                if names is not None:
                    label = str(names[i])
                    if not label or len(label) > 6 or any(char.isspace() for char in label):
                        raise ValueError('CAR atom names must contain one to six nonspace characters.')
                    lines[offset + i] = f'{label:<6s}' + lines[offset + i][6:]
            # ARC has a single archive/PBC header, followed by dated records.
            records.append('\n'.join(lines if not records else lines[3:]) + '\n')
        return ''.join(records)
    if format_name == 'gro':
        from .exchange_frames import write_gromacs
        atoms = images[0]
        if atoms.pbc.all():
            if atoms.cell.handedness <= 0:
                raise ValueError('GRO requires a right-handed periodic cell.')
            cell, axes = atoms.cell.standard_form()
            atoms.positions[:] = atoms.positions @ axes.T
            if atoms.has('momenta'):
                atoms.set_momenta(atoms.get_momenta() @ axes.T, apply_constraint=False)
            atoms.set_cell(cell, scale_atoms=False)
        if 'names' in atoms.arrays:
            atoms.set_array('atomtypes', atoms.arrays['names'].copy())
        for name in ('atomtypes', 'residuenames'):
            if name in atoms.arrays and any(not str(v) or len(str(v)) > 5 or '\n' in str(v)
                                           for v in atoms.arrays[name]):
                raise ValueError('GRO atom and residue names must fit five columns.')
        if len(atoms) > 99999 or ('residuenumbers' in atoms.arrays and
                                 np.any((atoms.arrays['residuenumbers'] < 0) |
                                        (atoms.arrays['residuenumbers'] > 99999))):
            raise ValueError('GRO atom/residue indices exceed five columns.')
        buffer = StringIO()
        write_gromacs(buffer, atoms)
        lines = buffer.getvalue().splitlines()
        if any(len(line) != 68 for line in lines[2:2 + len(atoms)]):
            raise ValueError('GRO atom record exceeds fixed column width.')
        if not atoms.has('momenta'):
            lines[2:2 + len(atoms)] = [line[:44] for line in lines[2:2 + len(atoms)]]
        if not atoms.pbc.any():
            lines[-1] = '   0.00000   0.00000   0.00000'
        return '\n'.join(lines) + '\n'
    from .exchange_frames import write_xsd
    from canvas.geometry.io.molecular import _topology
    atoms = images[0]
    connectivity = None
    bonds = []
    if 'bonds' in atoms.info:
        bonds, _ = _topology(atoms.info, len(atoms))
        connectivity = np.zeros((len(atoms), len(atoms)), dtype=int)
        for i, j, _ in bonds:
            connectivity[i, j] = connectivity[j, i] = 1
    buffer = StringIO()
    write_xsd(buffer, atoms, connectivity=connectivity)
    root = ET.fromstring(buffer.getvalue())
    atom_nodes = list(root.iter('Atom3d'))
    index = {node.get('ID'): i for i, node in enumerate(atom_nodes)}
    orders = {tuple(sorted((i, j))): order for i, j, order in bonds}
    names = {1: 'Single', 2: 'Double', 3: 'Triple', 4: 'Aromatic'}
    for node in root.iter('Bond'):
        pair = tuple(sorted(index[value] for value in node.get('Connects').split(',')))
        node.set('Type', names[orders[pair]])
    for i, node in enumerate(atom_nodes):
        if 'initial_charges' in atoms.arrays:
            node.set('Charge', str(atoms.get_initial_charges()[i]))
        if 'names' in atoms.arrays:
            node.set('Name', str(atoms.arrays['names'][i]))
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding='unicode') + '\n'
