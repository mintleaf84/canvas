"""Resample real periodic fields with symmetric Fourier frequency handling."""

import operator

import numpy as np


def resample_periodic(data, target_shape):
    """Function: Resample a real periodic field along each array axis.

    Split source Nyquist modes when refining an even grid and merge the
    conjugate modes at the target Nyquist frequency when reducing a grid.
    Frequencies above the target cutoff are discarded. The field mean is
    preserved; the sum of samples changes with the number of grid points.

    Args:
        data (numpy.ndarray): Real field sampled without duplicate endpoints.
        target_shape (tuple[int, ...]): Positive output size for every axis.

    Returns:
        numpy.ndarray: Real resampled field with float64 precision.

    Usage:
        >>> resample_periodic(np.ones((3, 3)), (6, 6)).shape
        (6, 6)
    """
    field = np.asarray(data)
    shape = tuple(operator.index(size) for size in target_shape)
    if len(shape) != field.ndim:
        raise ValueError("Target shape must specify every field axis.")
    if any(size < 1 for size in shape) or any(size < 1 for size in field.shape):
        raise ValueError("Source and target dimensions must be positive.")
    if np.iscomplexobj(field):
        raise ValueError("Periodic scalar fields must be real-valued.")

    field = field.astype(np.float64, copy=False)
    for axis, target_size in enumerate(shape):
        source_size = field.shape[axis]
        if source_size == target_size:
            continue
        spectrum = np.fft.fft(field, axis=axis)
        output_shape = list(field.shape)
        output_shape[axis] = target_size
        padded = np.zeros(output_shape, dtype=np.complex128)
        retained_size = min(source_size, target_size)
        positive_stop = retained_size // 2 + 1
        selection = [slice(None)] * field.ndim
        selection[axis] = slice(0, positive_stop)
        padded[tuple(selection)] = spectrum[tuple(selection)]

        negative_count = (retained_size - 1) // 2
        if negative_count:
            selection[axis] = slice(-negative_count, None)
            padded[tuple(selection)] = spectrum[tuple(selection)]

        if retained_size % 2 == 0:
            selection[axis] = retained_size // 2
            positive_nyquist = tuple(selection)
            selection[axis] = -retained_size // 2
            negative_nyquist = tuple(selection)
            if target_size < source_size:
                padded[positive_nyquist] += spectrum[negative_nyquist]
            else:
                padded[positive_nyquist] *= 0.5
                padded[negative_nyquist] = padded[positive_nyquist]

        field = np.fft.ifft(padded, axis=axis).real
        field *= target_size / source_size
    return field
