"""Scientific implementation for geometry: site_properties; no HTTP or workspace state."""

from __future__ import annotations

import numpy as np


def site_properties(parts):
    """Function: Concatenate indexed site properties without losing constraints.

    Args:
        parts (list): Pairs of (Structure, source atom indices).
    Returns:
        dict: Copied arrays; absent properties use dtype-appropriate zeros.
    Usage:
        site_properties([(structure, [0, 0])])
    """
    keys = set().union(*(structure.site_properties for structure, _ in parts))
    result = {}
    for key in keys:
        prototype = next(
            structure.site_properties[key]
            for structure, _ in parts
            if key in structure.site_properties
        )
        arrays = []
        for structure, indices in parts:
            values = structure.site_properties.get(key)
            if values is None:
                values = np.zeros(
                    (structure.num_atoms,) + prototype.shape[1:], dtype=prototype.dtype
                )
            if values.shape[1:] != prototype.shape[1:]:
                raise ValueError(f"Incompatible site property shape: {key}.")
            arrays.append(values[np.asarray(indices, dtype=int)])
        result[key] = np.concatenate(arrays, axis=0)
    return result
