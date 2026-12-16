"""Convert interchange structures without changing geometry or guessing units."""

from __future__ import annotations

from copy import deepcopy

import numpy as np


def to_ase(structure, options=None):
    """Function: Convert one core structure to an independent CANVAS exchange frame.

    Args:
        structure: Core structure; row cells and Cartesian positions are angstrom.
        options: Optional pbc, constraint_basis and velocity_unit overrides.
            Velocities require 'angstrom/fs' or 'ase' (ASE internal time units).
    Returns:
        CANVAS frame with explicit boundaries, aligned arrays and known results.
    Usage:
        atoms = to_ase(structure, {'velocity_unit': 'angstrom/fs'})
    """
    from .frames import Frame
    from .frames import FixCartesian, FixScaled
    from canvas.geometry.io.physical import fs

    options = options or {}
    cell = np.asarray(structure.lattice_vectors, dtype=float)
    positions = np.asarray(structure.cart_coords, dtype=float)
    if cell.shape != (3, 3) or positions.shape != (structure.num_atoms, 3):
        raise ValueError('Structure requires a 3x3 cell and N x 3 coordinates.')
    if not np.all(np.isfinite(cell)) or not np.all(np.isfinite(positions)):
        raise ValueError('Structure geometry must be finite.')
    flags = np.asarray(options.get('pbc', getattr(structure, 'pbc',
                                                [structure.is_crystal] * 3)))
    if flags.ndim == 0:
        flags = np.repeat(flags, 3)
    if flags.shape != (3,) or not np.all(np.isin(flags, [False, True])):
        raise ValueError('pbc must contain three boolean flags.')
    if np.any(flags) and np.linalg.matrix_rank(cell[flags.astype(bool)]) < np.count_nonzero(flags):
        raise ValueError('Periodic cell vectors must be linearly independent.')
    info = deepcopy(getattr(structure, 'io_metadata', {}))
    atoms = Frame(symbols=structure.atomic_species, positions=positions.copy(),
                  cell=cell.copy(), pbc=flags.astype(bool), info=info)
    if structure.comment:
        atoms.info.setdefault('comment', structure.comment)
    results = {}
    for name, values in structure.site_properties.items():
        if name in ('fixed_atoms', 'velocities'):
            continue
        array = np.asarray(values)
        if array.dtype.kind == 'O':
            raise ValueError(f'Unsupported object-valued site property: {name}.')
        if array.dtype.kind in 'fc' and not np.all(np.isfinite(array)):
            raise ValueError(f'Site property {name} must be finite.')
        if name == 'charges':
            atoms.set_initial_charges(array.copy())
        elif name == 'mag_moments':
            atoms.set_initial_magnetic_moments(array.copy())
        elif name not in ('positions', 'numbers', 'momenta'):
            atoms.set_array(name, array.copy())
        if name == 'forces':
            if array.shape != positions.shape:
                raise ValueError('forces must have shape N x 3.')
            results[name] = array.copy()
    velocity = structure.velocities
    if velocity is not None:
        unit = options.get('velocity_unit', info.get('velocity_unit'))
        if unit not in ('angstrom/fs', 'ase'):
            raise ValueError("velocity_unit must be 'angstrom/fs' or 'ase'.")
        velocity = np.asarray(velocity, dtype=float)
        if velocity.shape != positions.shape or not np.all(np.isfinite(velocity)):
            raise ValueError('Velocities must be finite N x 3 values.')
        atoms.set_velocities(velocity / fs if unit == 'angstrom/fs' else velocity)
    fixed = structure.fixed_atoms
    if fixed is not None and np.any(fixed):
        fixed = np.asarray(fixed, dtype=bool)
        if fixed.shape == (len(atoms),):
            fixed = np.repeat(fixed[:, None], 3, axis=1)
        if fixed.shape != positions.shape:
            raise ValueError('fixed_atoms must have shape N or N x 3.')
        basis = options.get('constraint_basis', info.get('constraint_basis', 'cartesian'))
        if basis not in ('cartesian', 'fractional'):
            raise ValueError('Unknown constraint_basis.')
        constructor = FixScaled if basis == 'fractional' else FixCartesian
        atoms.set_constraint([constructor(i, mask=mask)
                              for i, mask in enumerate(fixed) if np.any(mask)])
    for name in ('energy', 'free_energy', 'stress'):
        if name in info:
            value = np.asarray(info[name], dtype=float)
            if not np.all(np.isfinite(value)):
                raise ValueError(f'Result {name} must be finite.')
            results[name] = info[name]
    if results:
        atoms.set_results(**results)
    return atoms


def from_ase(atoms, structure_class=None):
    """Function: Preserve an ASE geometry and supported indexed physical data.

    Args:
        atoms: Parsed ASE Atoms; no calculator evaluations are performed.
        structure_class: Optional core constructor, imported lazily by default.
    Returns:
        Core structure with explicit pbc and io_metadata; velocities in angstrom/fs.
    Usage:
        structure = from_ase(atoms)
    """
    from canvas.geometry.io.physical import fs

    if structure_class is None:
        from canvas.geometry.structures import Structure
        structure_class = Structure
    properties = {}
    aliases = {'initial_charges': 'charges', 'initial_magmoms': 'mag_moments'}
    for name, value in atoms.arrays.items():
        if name not in ('positions', 'numbers', 'momenta'):
            properties[aliases.get(name, name)] = value.copy()
    info = deepcopy(atoms.info)
    velocity = atoms.get_velocities() if atoms.has('momenta') else None
    if velocity is not None:
        properties['velocities'] = velocity * fs
        info['velocity_unit'] = 'angstrom/fs'
    fixed = np.zeros((len(atoms), 3), dtype=bool)
    basis = set()
    for constraint in atoms.constraints:
        if type(constraint).__name__ == "FixAtoms":
            fixed[constraint.get_indices()] = True
        elif type(constraint).__name__ in ("FixCartesian", "FixScaled"):
            fixed[constraint.get_indices()] |= constraint.mask
            if not np.all(constraint.mask):
                basis.add('fractional' if type(constraint).__name__ == "FixScaled" else 'cartesian')
        else:
            raise ValueError(f'Cannot represent constraint {type(constraint).__name__} as a fixed mask.')
    if len(basis) > 1:
        raise ValueError('Mixed Cartesian and fractional directional constraints cannot share one mask.')
    if np.any(fixed):
        properties['fixed_atoms'] = fixed
        info['constraint_basis'] = next(iter(basis), 'cartesian')
    if atoms.calc is not None:
        for name, value in atoms.calc.results.items():
            if name in ('forces', 'charges', 'magmoms'):
                properties[{'magmoms': 'mag_moments'}.get(name, name)] = np.array(value, copy=True)
            elif name in ('energy', 'free_energy', 'stress'):
                info[name] = np.asarray(value).tolist()
    result = structure_class(lattice=np.asarray(atoms.cell).copy(),
                             species=atoms.get_chemical_symbols(),
                             coords=atoms.positions.copy(), coords_are_cartesian=True,
                             site_properties=properties, pbc=atoms.pbc.copy(),
                             io_metadata=info, comment=str(info.get('comment', '')))
    if not np.all(np.isfinite(result.cart_coords)) or not np.all(np.isfinite(result.lattice_vectors)):
        raise ValueError('Parsed geometry must be finite.')
    return result
