"""Numerical field analysis independent of plotting libraries."""

import numpy as np


def calculate_stm_height_map(vol_data, isovalue, axis="z", search_from="top"):
    """Function: Interpolate the first constant-density crossing along a grid axis.

    This preserves the legacy STM model: charge density is sampled along lattice
    rows, and distance is measured by the length of that row, in angstroms. It is
    not a Cartesian surface-normal correction for skew cells. Samples strictly
    above the threshold determine the first occupied interval. No crossing gives
    zero; an occupied top endpoint gives the full row length. Outputs retain the
    original float32 height precision and inclusive in-plane coordinate endpoints.

    Args:
        vol_data: Field with charge_density, grid and row lattice attributes.
        isovalue: Threshold in the field's density units.
        axis: Lattice row to traverse: x, y or z (legacy fallback is x).
        search_from: 'top' for reverse traversal, otherwise bottom traversal.
    Returns:
        tuple: Two in-plane coordinate grids and a float32 height map, in angstroms.
    Usage:
        x, y, heights = calculate_stm_height_map(field, 0.001, 'z', 'top')
    """
    axes = {"z": (0, 1, 2), "y": (0, 2, 1)}.get(axis, (1, 2, 0))
    # Lattice/grid rows are XYZ; density storage is ZYX. The resulting last
    # axis must traverse the physical row used for spacing and endpoint tests.
    storage_axes = {"z": (2, 1, 0), "y": (2, 0, 1)}.get(axis, (1, 0, 2))
    data = vol_data.charge_density.transpose(storage_axes)
    u_len, v_len, w_len = (float(np.linalg.norm(vol_data.lattice[row])) for row in axes)
    nx, ny, nz = (vol_data.grid[row] for row in axes)
    spacing = w_len / nz
    occupied = data > isovalue
    has_crossing = np.any(occupied, axis=-1)
    if search_from == "top":
        index = nz - 1 - np.argmax(occupied[..., ::-1], axis=-1)
        high = np.take_along_axis(data, index[..., None], axis=-1)[..., 0]
        low = np.take_along_axis(
            data, np.minimum(index + 1, nz - 1)[..., None], axis=-1
        )[..., 0]
        fraction = np.divide(
            high - isovalue,
            high - low,
            out=np.zeros_like(high, dtype=np.result_type(data.dtype, np.float32)),
            where=high != low,
        )
        heights = (index + fraction) * spacing
        heights = np.where(index == nz - 1, w_len, heights)
    else:
        index = np.argmax(occupied, axis=-1)
        high = np.take_along_axis(data, index[..., None], axis=-1)[..., 0]
        low = np.take_along_axis(data, np.maximum(index - 1, 0)[..., None], axis=-1)[
            ..., 0
        ]
        fraction = np.divide(
            isovalue - low,
            high - low,
            out=np.zeros_like(high, dtype=np.result_type(data.dtype, np.float32)),
            where=high != low,
        )
        heights = np.where(
            high == low, index * spacing, (index - 1 + fraction) * spacing
        )
        heights = np.where(index == 0, 0.0, heights)
    heights = np.where(has_crossing, heights, 0.0).astype(np.float32)
    x, y = np.meshgrid(
        np.linspace(0, u_len, nx), np.linspace(0, v_len, ny), indexing="ij"
    )
    return x, y, heights
