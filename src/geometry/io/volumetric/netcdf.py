"""Lazy NetCDF access; dimensions belong to the software schema, never guessed."""

from contextlib import contextmanager


@contextmanager
def open_netcdf(path):
    """Open a read-only NetCDF provider without changing its actual runtime identity.

    Args:
        path: Existing local file, accepted by open() and the selected provider.
    Yields:
        scipy.io.netcdf_file or netCDF4.Dataset: Actual provider, with variables in
        file declaration order and variable dimensions in declared axis order. CDF1/2
        uses raw SciPy values; NetCDF4 applies its default masks, packing and text
        decoding. Use np.array(variable[...]) for the portable unmasked array boundary.
        Numeric attributes preserve provider NumPy widths; attr() decodes byte strings.
    Raises:
        ValueError: CDF5 is unsupported by this classic-file entry point.
        ImportError: NetCDF4 requires optional netCDF4; classic input requires SciPy.
        OSError/ValueError: File/provider decoding errors propagate without masking.
    Usage:
        from canvas.geometry.io.volumetric.netcdf import open_netcdf
        with open_netcdf('si_DEN.nc') as file:
            density = file.variables['density'][...]
    Notes:
        The context closes its real file provider. netCDF4 variables cannot be read
        after close; SciPy uses mmap=False and its detached arrays remain accessible.
        Live provider APIs and mutation capabilities are provider specific. This
        function does not emulate a native descriptor or promise provider class equality.
        In netCDF4 1.7.4, an empty integer vector or an all-false Boolean vector
        can collapse unselected axis extents. Use an empty slice (for example,
        `variable[0:0, :]`) to retain those extents when selecting no rows.
    """
    with open(path, "rb") as stream:
        magic = stream.read(4)
    if magic == b"CDF\x05":
        raise ValueError("Classic volumetric decoder supports CDF1/2 only")
    if magic[:3] == b"CDF":
        from scipy.io import netcdf_file

        with netcdf_file(path, mmap=False) as f:
            yield f
    else:
        try:
            from netCDF4 import Dataset
        except ImportError as exc:
            raise ImportError(
                "NetCDF4 files require optional netCDF4; classic NetCDF uses scipy."
            ) from exc
        with Dataset(path, "r") as f:
            yield f


def attr(variable, key, default=None):
    """Return a decoded attribute across both NetCDF backends."""
    value = getattr(variable, key, default)
    return value.decode() if isinstance(value, bytes) else value
