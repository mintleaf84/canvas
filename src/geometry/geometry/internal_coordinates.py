"""Raw Cartesian molecular edits, without wrapping or automatic fragment choice.

Lengths use angstroms and angles use degrees. Explicit moving subsets include the
terminal atom and exclude every reference atom. This is a rigid geometric edit,
not a bond-order, ring-cleavage or periodic torsion model.
"""

from numbers import Integral, Real

import numpy as np


def _indices(structure, indices):
    """Validate distinct zero-based integer atom indices."""
    try:
        values = list(indices)
    except TypeError as exc:
        raise ValueError('Atom indices must be an integer sequence.') from exc
    if any(isinstance(i, (bool, np.bool_)) or not isinstance(i, Integral) for i in values):
        raise ValueError('Atom indices must be integers.')
    if any(i < 0 or i >= structure.num_atoms for i in values):
        raise IndexError('Atom index is outside the structure.')
    if len(set(values)) != len(values):
        raise ValueError('Reference atom indices must be distinct.')
    return np.array(values, dtype=int)


def _scalar(value, name):
    """Validate a finite real scalar without accepting booleans or strings."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not np.isfinite(value):
        raise ValueError(f'{name} must be a finite real scalar.')
    return float(value)


def _unit(vector, name):
    length = np.linalg.norm(vector)
    if not np.isfinite(length) or length <= 1e-12:
        raise ValueError(f'{name} requires a nonzero finite bond vector.')
    return vector / length


def _dihedral(positions, indices):
    i, j, k, l = indices
    axis = _unit(positions[k] - positions[j], 'Dihedral')
    first = positions[i] - positions[j]
    last = positions[l] - positions[k]
    first = first - np.dot(first, axis) * axis
    last = last - np.dot(last, axis) * axis
    first = _unit(first, 'Dihedral (noncollinear first plane)')
    last = _unit(last, 'Dihedral (noncollinear second plane)')
    return float(np.rad2deg(np.arctan2(np.dot(np.cross(axis, first), last), np.dot(first, last))))


def signed_dihedral(structure, i, j, k, l):
    """Measure the raw Cartesian signed torsion in [-180, 180] degrees.

    The convention matches ASE modulo 360: positive rotation of l about the
    j-to-k axis increases the torsion. Coincident bonds or collinear planes
    raise ValueError. No minimum-image correction or cell wrapping is applied.
    """
    indices = _indices(structure, [i, j, k, l])
    return _dihedral(structure.cart_coords, indices)


def edit_internal_coordinate(structure, operation, indices, value, moving_indices=None, in_place=True):
    """Validate and perform one editor internal-coordinate operation.

    Only called by the additive Structure editor setters. Positions and storage
    conversion are completely prepared before mutating the requested target.
    """
    if not isinstance(in_place, (bool, np.bool_)):
        raise ValueError('in_place must be a boolean.')
    ids = _indices(structure, indices)
    value = _scalar(value, 'distance' if operation == 'distance' else 'angle')
    if operation == 'distance' and value <= 0:
        raise ValueError('distance must be positive.')
    if operation == 'angle' and not 0 <= value <= 180:
        raise ValueError('angle must be between 0 and 180 degrees.')
    moving = _indices(structure, [ids[-1]] if moving_indices is None else moving_indices)
    if ids[-1] not in moving or np.any(np.isin(moving, ids[:-1])):
        raise ValueError('moving_indices must include the terminal atom and exclude reference atoms.')
    positions = structure.cart_coords
    if positions.shape != (structure.num_atoms, 3) or not np.all(np.isfinite(positions)):
        raise ValueError('Coordinates must be finite Cartesian three-vectors.')
    rotation = None
    if operation == 'distance':
        i, j = ids
        difference = positions[j] - positions[i]
        direction = _unit(difference, 'Distance')
        positions[moving] += direction * (value - np.linalg.norm(difference))
    else:
        if operation == 'angle':
            i, j, k = ids
            first = _unit(positions[i] - positions[j], 'Angle')
            last = _unit(positions[k] - positions[j], 'Angle')
            current = np.rad2deg(np.arccos(np.clip(np.dot(first, last), -1, 1)))
            axis = np.cross(first, last)
            if np.linalg.norm(axis) <= 1e-12:
                # A collinear angle has no unique plane; choose the Cartesian
                # basis least aligned with the first arm, deterministically.
                axis = np.cross(first, np.eye(3)[np.argmin(np.abs(first))])
            change = value - current
            pivot = positions[j].copy()
        else:
            _, j, k, _ = ids
            current = _dihedral(positions, ids)
            axis = positions[k] - positions[j]
            change = ((value % 360) - current + 180) % 360 - 180
            pivot = positions[k].copy()
        rotation = structure._rotation_matrix(axis, change)
        positions[moving] = (positions[moving] - pivot) @ rotation.T + pivot
    stored = positions if structure._cartesian else positions @ np.linalg.inv(structure.lattice_vectors)
    if not np.all(np.isfinite(stored)):
        raise ValueError('Edited coordinates must remain finite.')
    # A user property may have a recognized vector/tensor shape but an
    # unsupported dtype. Finish every property transform on an independent
    # copy before committing either positions or properties to the receiver.
    prepared = None
    if rotation is not None:
        prepared = structure._editor_copy()
        prepared._rotate_site_vectors(moving, rotation.T)
    target = structure._edit_target(in_place) if prepared is None or in_place else prepared
    target.atomic_coords = stored
    if prepared is not None:
        target._site_properties = prepared._site_properties
    target._log_history('set_' + operation, {
        'indices': ids.tolist(),
        'distance' if operation == 'distance' else 'angle': value,
        'moving_indices': moving.tolist(),
        'in_place': bool(in_place),
    })
    return None if in_place else target
