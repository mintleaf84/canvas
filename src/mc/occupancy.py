"""Convert lattice occupancies to physical atoms before potential evaluation."""

import numpy as np

from canvas.core.structure import Structure


def physical_atoms(structure):
    """Remove vacancy placeholders while preserving physical per-atom state."""
    return _physical_atoms(structure, "Vac")


def _physical_atoms(structure, vacancy_element):
    """Remove sites carrying the vacancy token configured for an MC engine."""
    indices = np.flatnonzero(np.asarray(structure.elements) != vacancy_element)
    if len(indices) == structure.num_atoms:
        return structure
    result = Structure(
        structure.lattice.copy(),
        structure.frac_coords[indices].copy(),
        [structure.elements[i] for i in indices],
        selective_mask=structure.selective_mask[indices].copy(),
        pbc=structure.pbc,
        info=structure.info,
    )
    for name, values in structure.site_properties.items():
        result.add_site_property(name, values[indices].copy())
    if getattr(structure, "velocities", None) is not None:
        result.velocities = np.asarray(structure.velocities)[indices].copy()
    return result
