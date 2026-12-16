"""Distance-graph components with exact periodic nearest-image distances.

Edges use a scalar cutoff or scaled covalent radii. Components keep original
coordinates and cells; a fragment crossing a cell boundary is not unwrapped.
This identifies site connectivity, not bond order or periodic network topology.
"""

import numpy as np

from canvas.geometry.geometry.internal_coordinates import _indices, _scalar
from canvas.geometry.geometry.periodic_geometry import minimum_image
from canvas.geometry.data.elements import COVALENT_RADII


def _graph(structure, cutoff, scale):
    scale = _scalar(scale, 'scale')
    if scale <= 0:
        raise ValueError('scale must be positive.')
    if cutoff is not None:
        cutoff = _scalar(cutoff, 'cutoff')
        if cutoff <= 0:
            raise ValueError('cutoff must be positive.')
    positions = structure.cart_coords
    if structure.num_atoms == 0:
        positions = positions.reshape(0, 3)
    if positions.shape != (structure.num_atoms, 3) or not np.all(np.isfinite(positions)):
        raise ValueError('Coordinates must be finite Cartesian three-vectors.')
    radii = None
    if cutoff is None:
        try:
            radii = np.array([COVALENT_RADII[element] for element in structure.atomic_species])
        except KeyError as exc:
            raise ValueError(f'No covalent radius for {exc.args[0]}; supply cutoff.') from exc
    graph = [set() for _ in range(structure.num_atoms)]
    for i in range(structure.num_atoms - 1):
        differences = positions[i + 1:] - positions[i]
        if structure.is_crystal:
            periodic = np.asarray(getattr(structure, 'pbc', [True]*3), dtype=bool)
            if periodic.any():
                differences = minimum_image(differences, structure.lattice_vectors[periodic])
        limits = cutoff if radii is None else scale * (radii[i] + radii[i + 1:])
        neighbors = np.flatnonzero(np.linalg.norm(differences, axis=1) <= limits) + i + 1
        graph[i].update(neighbors.tolist())
        for j in neighbors:
            graph[j].add(i)
    return graph


def _component(graph, index):
    visited = {index}
    pending = [index]
    while pending:
        for neighbor in graph[pending.pop()]:
            if neighbor not in visited:
                visited.add(neighbor)
                pending.append(neighbor)
    return sorted(visited)


def connected_indices(structure, index, cutoff=None, scale=1.2):
    """Return the sorted zero-based sites in the distance component of index.

    A nonsingular crystal cell uses exact MIC; a zero-volume molecule uses raw
    Cartesian distances. cutoff overrides radii, and scale is positive.
    """
    index = int(_indices(structure, [index])[0])
    return _component(_graph(structure, cutoff, scale), index)


def separate_fragments(structure, cutoff=None, scale=1.2):
    """Return independent Structures for distance-graph components in site order.

    Preserve coordinate storage, cell, indexed properties and selection. Each
    fragment history records source_indices in the original input structure.
    Boundary-spanning fragments retain their supplied periodic coordinates.
    """
    graph = _graph(structure, cutoff, scale)
    remaining = set(range(structure.num_atoms))
    fragments = []
    while remaining:
        indices = _component(graph, min(remaining))
        remaining.difference_update(indices)
        result = structure._editor_copy()
        result.atomic_species = [structure.atomic_species[i] for i in indices]
        result.atomic_coords = structure.atomic_coords[indices].copy()
        result._site_properties = {key: values[indices].copy() for key, values in structure.site_properties.items()}
        result._selected_atoms = structure.selected_atoms[indices].copy()
        result._log_history('separate_fragments', {
            'source_indices': indices,
            'cutoff': None if cutoff is None else float(cutoff),
            'scale': float(scale),
        })
        fragments.append(result)
    return fragments
