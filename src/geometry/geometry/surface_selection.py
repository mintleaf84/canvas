"""Read-only surface atom selection with explicit finite-range neighbor images.

Coordination uses scaled covalent radii, not bond order. Bulk correspondence
uses species-resolved radial neighbor signatures (0.05 A shell tolerance),
keeping angularly distinct bulk environments separate.
Ambiguous compatible signatures are rejected, including differing bulk CNs.
"""
from itertools import product
from numbers import Integral, Real

import numpy as np

from canvas.geometry.data.elements import COVALENT_RADII
from canvas.geometry.geometry.periodic_geometry import minimum_image


SELECTION_OPTIONS = {'surface_selection', 'surface_side', 'surface_layers',
                     'layer_tolerance', 'surface_z_tol', 'reference_bulk',
                     'neighbor_scale', 'undercoord_threshold'}


def _number(value, name, positive=False):
    if (not isinstance(value, Real) or isinstance(value, (bool, np.bool_))
            or not np.isfinite(value) or value < 0 or (positive and value == 0)):
        raise ValueError(f'{name} must be a finite {"positive" if positive else "nonnegative"} number.')
    return float(value)


def _geometry(structure, name):
    positions = np.asarray(structure.cart_coords, dtype=float)
    lattice = np.asarray(structure.lattice_vectors, dtype=float)
    if (positions.shape != (structure.num_atoms, 3) or not len(positions)
            or not np.isfinite(positions).all() or lattice.shape != (3, 3)
            or not np.isfinite(lattice).all() or np.linalg.cond(lattice) > 1e8):
        raise ValueError(f'{name} requires finite nonempty coordinates and a well-conditioned cell.')
    return positions, lattice


def _neighbors(structure, dimensions, scale):
    positions, lattice = _geometry(structure, 'Neighbor geometry')
    try:
        radii = np.array([COVALENT_RADII[s] for s in structure.atomic_species])
    except KeyError as error:
        raise ValueError(f'No covalent radius for {error.args[0]}.') from error
    basis = lattice[:dimensions]
    inverse = np.linalg.pinv(basis)
    maximum = 2 * radii.max() * scale
    reach = maximum * np.linalg.norm(inverse, axis=0)
    work = len(positions)**2 * np.prod(2 * np.ceil(reach) + 3)
    if not np.isfinite(work) or work > 2_000_000:
        raise ValueError('Surface coordination exceeds the 2000000 pair-image work bound.')
    signatures, pair_signatures = [], []
    for i, position in enumerate(positions):
        neighbors, vectors = [], []
        for j, other in enumerate(positions):
            delta = other - position
            fractional = delta @ inverse
            lower = np.ceil(-fractional - reach).astype(int)
            upper = np.floor(-fractional + reach).astype(int)
            for shift in product(*(range(lo, hi + 1) for lo, hi in zip(lower, upper))):
                if i == j and not any(shift):
                    continue
                distance = np.linalg.norm(delta + np.asarray(shift) @ basis)
                if 1e-10 < distance <= scale * (radii[i] + radii[j]) + 1e-10:
                    neighbors.append((structure.atomic_species[j], float(distance)))
                    vectors.append((structure.atomic_species[j], delta + np.asarray(shift) @ basis))
        signatures.append(sorted(neighbors))
        pair_signatures.append(sorted((tuple(sorted((left[0], right[0]))),
                                       float(np.linalg.norm(left[1] - right[1])))
                                      for first, left in enumerate(vectors)
                                      for right in vectors[first + 1:]))
    return signatures, radii, pair_signatures


def _compatible(observed, reference):
    """Whether every observed species/radial shell can map to a bulk neighbor."""
    pending = list(reference)
    for species, distance in observed:
        match = next((i for i, (symbol, radius) in enumerate(pending)
                      if symbol == species and abs(radius - distance) <= 0.05), None)
        if match is None:
            return False
        pending.pop(match)
    return True


def _exposed(positions, lattice, heights, radii, tolerance, scale):
    """Local normal-facing envelope, rejecting the opposite face and buried atoms.

    A covalent-radius disk detects normal occlusion and support beneath the
    same local column. When staggered layers leave no atom in that column,
    the nearest bonded nonplanar shell distinguishes the outward face. Heights
    of adjacent taller terraces never impose a midpoint on the local column.
    This is not a solvent-accessible surface or pore/cavity classifier.
    """
    normal = np.cross(lattice[0], lattice[1])
    normal /= np.linalg.norm(normal)
    exposed = np.zeros(len(positions), dtype=bool)
    for i, point in enumerate(positions):
        delta = minimum_image(positions - point, lattice[:2])
        delta -= (delta @ normal)[:, None] * normal
        lateral = np.linalg.norm(delta, axis=1)
        vertical = heights - heights[i]
        column = lateral <= (radii[i] + radii) / 2 + 1e-10
        blocked = column & (vertical > tolerance + 1e-10)
        if np.any(blocked):
            continue
        if np.any(column & (vertical < -tolerance - 1e-10)):
            exposed[i] = True
            continue
        # Close-packed planes may be laterally staggered beyond the column
        # disk; only their nearest bonded shell determines sidedness here.
        distance = np.hypot(lateral, vertical)
        neighbors = ((distance <= scale * (radii[i] + radii) + 1e-10)
                     & (np.abs(vertical) > tolerance + 1e-10))
        if not np.any(neighbors):
            exposed[i] = True
            continue
        shell = neighbors & (distance <= distance[neighbors].min() + tolerance + 1e-10)
        exposed[i] = float(np.sum(vertical[shell])) <= tolerance + 1e-10
    return exposed


def identify_surface_sites(structure, surface_selection='height', surface_side='top',
                           surface_layers=None, layer_tolerance=0.2, surface_z_tol=0.5,
                           reference_bulk=None, neighbor_scale=1.2, undercoord_threshold=0.1):
    if surface_selection not in ('height', 'undercoordination'):
        raise ValueError('surface_selection must be height or undercoordination.')
    if surface_side not in ('top', 'bottom'):
        raise ValueError('surface_side must be top or bottom.')
    layer_tolerance = _number(layer_tolerance, 'layer_tolerance')
    surface_z_tol = _number(surface_z_tol, 'surface_z_tol')
    neighbor_scale = _number(neighbor_scale, 'neighbor_scale', positive=True)
    undercoord_threshold = _number(undercoord_threshold, 'undercoord_threshold')
    if undercoord_threshold > 1:
        raise ValueError('undercoord_threshold must be between zero and one.')
    if surface_layers is not None:
        if (not isinstance(surface_layers, (list, tuple, np.ndarray))
                or (isinstance(surface_layers, np.ndarray) and surface_layers.ndim != 1)
                or any(not isinstance(i, Integral) or isinstance(i, (bool, np.bool_)) or i < 1
                       for i in surface_layers)):
            raise ValueError('surface_layers requires a sequence of positive one-based layer numbers.')
    positions, lattice = _geometry(structure, 'Slab')
    normal = np.cross(lattice[0], lattice[1])
    normal /= np.linalg.norm(normal)
    projected = positions @ normal
    heights = projected if surface_side == 'top' else -projected
    layers = np.zeros(len(positions), dtype=int)
    layer, start = 0, None
    for index in np.argsort(-heights, kind='stable'):
        if start is None or start - heights[index] > layer_tolerance + 1e-10:
            layer += 1
            start = heights[index]
        layers[index] = layer
    counts = reference_counts = deficits = None
    if surface_selection == 'height':
        exposed = heights >= heights.max() - surface_z_tol - 1e-10
        selected = exposed.copy()
    else:
        if reference_bulk is None:
            raise ValueError('reference_bulk is required for undercoordination selection.')
        observed, radii, _ = _neighbors(structure, 2, neighbor_scale)
        references, _, pair_signatures = _neighbors(reference_bulk, 3, neighbor_scale)
        environments = {}
        for symbol, signature, pairs in zip(reference_bulk.atomic_species, references, pair_signatures):
            candidates = environments.setdefault(symbol, [])
            if not any(len(signature) == len(old) and _compatible(signature, old)
                       and len(pairs) == len(old_pairs) and _compatible(pairs, old_pairs)
                       for old, old_pairs in candidates):
                candidates.append((signature, pairs))
        counts, reference_counts, deficits = [], [], []
        for index, (symbol, signature) in enumerate(zip(structure.atomic_species, observed)):
            compatible = [ref for ref, _ in environments.get(symbol, []) if _compatible(signature, ref)]
            if len(compatible) != 1:
                reason = 'ambiguous' if len(compatible) > 1 else 'unmatched'
                raise ValueError(f'{reason} bulk environment for slab atom {index} ({symbol}); supply an unambiguous matching reference.')
            reference_count = len(compatible[0])
            if reference_count == 0:
                raise ValueError('Bulk reference has zero coordination; a bonded reference is required.')
            counts.append(len(signature))
            reference_counts.append(reference_count)
            deficits.append((reference_count - len(signature)) / reference_count)
        exposed = _exposed(positions, lattice, heights, radii, layer_tolerance, neighbor_scale)
        selected = exposed & (np.asarray(deficits) > undercoord_threshold + 1e-12)
    if surface_layers is not None:
        selected &= np.isin(layers, surface_layers)
    return dict(selected_indices=np.flatnonzero(selected).tolist(), layer_indices=layers.tolist(),
                projected_heights=projected.tolist(), coordination_numbers=counts,
                reference_coordination_numbers=reference_counts, coordination_deficits=deficits,
                exposed_indices=np.flatnonzero(exposed).tolist(), surface_selection=surface_selection,
                surface_side=surface_side, neighbor_rule='scaled_covalent_radii', neighbor_scale=neighbor_scale)
