"""Explicit V2000 connection tables without bond perception or RDKit dependency."""
from __future__ import annotations

import operator
import re
import numpy as np


def _topology(metadata, count):
    """Function: Validate zero-based explicit bonds and integer formal charges.

    Args:
        metadata: Molecular interchange dictionary.
        count: Number of atoms.
    Returns:
        Validated bond triples and atom charges.
    Usage:
        bonds, charges = _topology(metadata, len(symbols))
    """
    if count > 1 and 'bonds' not in metadata:
        raise ValueError('Molecular export requires explicit io_metadata bonds; bond orders are never inferred.')
    bonds, seen = [], set()
    for row in metadata.get('bonds', []):
        if len(row) != 3:
            raise ValueError('Each molecular bond requires [i, j, order].')
        try:
            i, j, order = (operator.index(value) for value in row)
        except TypeError as exc:
            raise ValueError('Bond indices and orders must be integers.') from exc
        pair = tuple(sorted((i, j)))
        if not (0 <= i < count and 0 <= j < count) or i == j or pair in seen:
            raise ValueError('Invalid or duplicate molecular bond indices.')
        if order not in (1, 2, 3, 4):
            raise ValueError('V2000 supports explicit single/double/triple/aromatic bonds (1/2/3/4).')
        seen.add(pair)
        bonds.append([i, j, order])
    charges = metadata.get('formal_charges', [0] * count)
    if len(charges) != count:
        raise ValueError('formal_charges must have one integer per atom.')
    try:
        charges = [operator.index(value) for value in charges]
    except TypeError as exc:
        raise ValueError('formal_charges must contain integers.') from exc
    if any(abs(charge) > 999 for charge in charges):
        raise ValueError('Formal charge exceeds V2000 field width.')
    return bonds, charges


def read_records(text, structure_class):
    """Function: Parse MOL/SDF V2000 geometry and explicit molecular topology.

    Args:
        text: UTF-8 decoded MOL/SDF content, angstrom coordinates.
        structure_class: Core structure constructor.
    Returns:
        Ordered list of nonperiodic structures with bonds and SDF properties.
    Usage:
        frames = read_records(path.read_text(), Structure)
    """
    from canvas.geometry.io.physical import atomic_numbers

    frames = []
    records = re.split(r'(?m)^\$\$\$\$[ \t]*\r?$', text)
    for record in records:
        if not record.strip():
            continue
        # A delimiter consumes its own line, not the following molecule title.
        if frames and record.startswith('\n'):
            record = record[1:]
        lines = record.splitlines()
        if len(lines) < 4 or 'V2000' not in lines[3]:
            raise ValueError('Only explicit MOL/SDF V2000 connection tables are supported.')
        count, nbonds = int(lines[3][:3]), int(lines[3][3:6])
        if count <= 0 or nbonds < 0 or len(lines) < 4 + count + nbonds:
            raise ValueError('Truncated or empty V2000 connection table.')
        symbols, positions, charges, bonds = [], [], [], []
        charge_codes = {0: 0, 1: 3, 2: 2, 3: 1, 5: -1, 6: -2, 7: -3}
        for line in lines[4:4 + count]:
            symbol = line[31:34].strip()
            if symbol not in atomic_numbers or symbol == 'X':
                raise ValueError(f'Unsupported MOL atom symbol: {symbol}.')
            symbols.append(symbol)
            positions.append([float(line[start:start + 10]) for start in (0, 10, 20)])
            code = int(line[36:39].strip() or '0')
            if code not in charge_codes:
                raise ValueError('MOL radical atom codes are unsupported.')
            if int(line[34:36].strip() or '0') or int(line[39:42].strip() or '0'):
                raise ValueError('MOL isotope offsets and atom stereochemistry are unsupported.')
            charges.append(charge_codes[code])
        for line in lines[4 + count:4 + count + nbonds]:
            bonds.append([int(line[:3]) - 1, int(line[3:6]) - 1, int(line[6:9])])
            if int(line[9:12].strip() or '0'):
                raise ValueError('MOL bond stereochemistry is unsupported.')
        metadata = {'name': lines[0], 'bonds': bonds, 'formal_charges': charges}
        end = None
        for i in range(4 + count + nbonds, len(lines)):
            line = lines[i]
            if line.startswith('M  END'):
                end = i + 1
                break
            if line.startswith('M  CHG'):
                fields = line.split()
                nvalues = int(fields[2])
                if len(fields) != 3 + 2 * nvalues:
                    raise ValueError('Malformed MOL charge record.')
                for offset in range(nvalues):
                    index, charge = map(int, fields[3 + 2 * offset:5 + 2 * offset])
                    if not 1 <= index <= count:
                        raise ValueError('MOL charge atom index is out of range.')
                    charges[index - 1] = charge
            elif line.strip():
                raise ValueError(f'Unsupported MOL property record: {line[:12]}.')
        if end is None:
            raise ValueError('MOL record is missing M  END.')
        properties = {}
        while end < len(lines):
            line = lines[end]
            end += 1
            if not line.strip():
                continue
            match = re.match(r'>\s*.*?<([^>]+)>', line)
            if not match:
                raise ValueError('Malformed SDF property header.')
            values = []
            while end < len(lines) and lines[end].strip():
                values.append(lines[end])
                end += 1
            properties[match.group(1)] = '\n'.join(values)
        if properties:
            metadata['sdf_properties'] = properties
        _topology(metadata, count)
        positions = np.asarray(positions)
        if not np.all(np.isfinite(positions)):
            raise ValueError('Molecular coordinates must be finite.')
        frames.append(structure_class(lattice=np.zeros((3, 3)), species=symbols,
                                     coords=positions, coords_are_cartesian=True,
                                     pbc=[False]*3, io_metadata=metadata,
                                     comment=metadata['name']))
    if not frames:
        raise ValueError('No molecular records were found.')
    return frames


def write_records(atoms_list, sdf=False):
    """Function: Write explicit nonperiodic V2000 connection tables.

    Args:
        atoms_list: ASE structures with angstrom positions and explicit bonds.
        sdf: Include SDF properties and record delimiters when true.
    Returns:
        MOL or SDF text. No connectivity or charge states are inferred.
        Non-singlet multiplicity and inconsistent total/formal charges are rejected.
    Usage:
        text = write_records([atoms], sdf=True)
    """
    records = []
    for atoms in atoms_list:
        if np.any(atoms.pbc):
            raise ValueError('MOL/SDF cannot represent periodic boundary conditions.')
        count = len(atoms)
        bonds, charges = _topology(atoms.info, count)
        if atoms.info.get('multiplicity', 1) != 1:
            raise ValueError('MOL/SDF export cannot preserve non-singlet multiplicity without explicit radical states.')
        if 'charge' in atoms.info and atoms.info['charge'] != sum(charges):
            raise ValueError('MOL/SDF total charge must equal the sum of explicit formal_charges.')
        if count > 999 or len(bonds) > 999:
            raise ValueError('V2000 supports at most 999 atoms and 999 bonds.')
        name = str(atoms.info.get('name', atoms.info.get('comment', '')))
        if '\n' in name or '\r' in name:
            raise ValueError('MOL name must be a single line.')
        lines = [name, '  ATOMKIT'.ljust(20) + '3D', '', f'{count:3d}{len(bonds):3d}  0  0  0  0            999 V2000']
        for symbol, position in zip(atoms.get_chemical_symbols(), atoms.positions):
            coordinates = [f'{value:10.4f}' for value in position]
            if any(len(value) != 10 for value in coordinates):
                raise ValueError('MOL coordinate exceeds V2000 field width.')
            lines.append(''.join(coordinates) + f' {symbol:<3s} 0  0  0  0  0  0  0  0  0  0  0  0')
        lines.extend(f'{i+1:3d}{j+1:3d}{order:3d}  0  0  0  0' for i, j, order in bonds)
        charged = [(i + 1, charge) for i, charge in enumerate(charges) if charge]
        for start in range(0, len(charged), 8):
            chunk = charged[start:start + 8]
            lines.append(f'M  CHG{len(chunk):3d}' + ''.join(f'{i:4d}{charge:4d}' for i, charge in chunk))
        lines.append('M  END')
        if sdf:
            for key, value in atoms.info.get('sdf_properties', {}).items():
                key, value = str(key), str(value)
                if any(char in key for char in '\n\r<>') or '\n\n' in value or '$$$$' in value:
                    raise ValueError('SDF property cannot contain delimiters or blank value lines.')
                lines.extend([f'>  <{key}>', value, ''])
            lines.append('$$$$')
        records.append('\n'.join(lines) + '\n')
    return ''.join(records)
