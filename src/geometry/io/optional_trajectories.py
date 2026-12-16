"""Optional binary trajectory adapters; no dependency installation or text decoding."""

from pathlib import Path
from importlib.util import find_spec
import numpy as np
from .additional_readers import select
from .reliable_readers import BOHR

DEPENDENCIES = {"dcd": "MDAnalysis", "xtc": "MDAnalysis", "abinit-hist": "netCDF4"}
READ_FORMATS = tuple(DEPENDENCIES)


def available(format_name):
    """Function: Check optional dependency presence without importing its runtime.

    Args: format_name: Optional protocol. Returns: Boolean availability.
    Usage: available('dcd').
    """
    return find_spec(DEPENDENCIES[format_name]) is not None


def read(filename, format_name, structure_class, **options):
    """Function: Decode an optional binary trajectory and select complete frames.

    Args: filename: Binary path. format_name: dcd/xtc/abinit-hist.
        structure_class: Core constructor. **options: index, topology_path, elements.
    Returns: Selected structure/all structures; missing dependencies are explicit.
    Usage: read(path, 'dcd', Structure, topology_path='model.pdb').
    """
    if not available(format_name):
        raise ImportError(
            f"{format_name} requires optional {DEPENDENCIES[format_name]}; it is not installed."
        )
    index = options.pop("index", -1)
    if format_name == "abinit-hist":
        if options:
            raise ValueError(f"Unsupported HIST options: {sorted(options)}.")
        frames = read_hist(filename, structure_class)
    else:
        frames = read_md(filename, format_name, structure_class, **options)
    return select(frames, index)


def read_md(filename, format_name, structure_class, topology_path=None, elements=None):
    """Function: Read DCD/XTC with explicit colocated topology and validated elements.

    Args: filename: Binary path. format_name: dcd/xtc. structure_class: Constructor.
        topology_path: Required topology member resolved beside the source.
        elements: Optional explicit N-element override for nonchemical topology names.
    Returns: Fully read geometry frames; units angstrom and angstrom/fs.
    Usage: read_md(path, 'xtc', Structure, topology_path='model.pdb').
    """
    import MDAnalysis as mda
    from MDAnalysis.exceptions import NoDataError
    from periodictable import elements as periodic_elements

    if not topology_path:
        raise ValueError(
            "DCD/XTC require an explicit topology_path and chemical elements."
        )
    parent = Path(filename).resolve().parent
    topology = (parent / topology_path).resolve()
    if topology.parent != parent or not topology.is_file():
        raise ValueError(
            "Trajectory topology must be an existing member of the explicit source directory."
        )
    universe = mda.Universe(str(topology), str(filename), format=format_name.upper())
    try:
        if elements is None:
            try:
                elements = universe.atoms.elements.tolist()
            except NoDataError as exc:
                raise ValueError(
                    "Topology lacks chemical elements; supply explicit elements."
                ) from exc
        if len(elements) != len(universe.atoms):
            raise ValueError(
                "Explicit element count does not match trajectory topology."
            )
        for symbol in elements:
            periodic_elements.symbol(symbol)
        frames = []
        for ts in universe.trajectory:
            cell = ts.triclinic_dimensions
            cell = np.zeros((3, 3)) if cell is None else np.array(cell, float)
            coords = np.array(ts.positions, float)
            if not np.isfinite(coords).all() or not np.isfinite(cell).all():
                raise ValueError("Binary trajectory contains nonfinite geometry.")
            metadata = {
                "source_format": format_name,
                "frame": int(ts.frame),
                "time_fs": float(ts.time) * 1000.0,
            }
            properties = {}
            if ts.has_velocities:
                properties["velocities"] = np.array(ts.velocities, float) / 1000.0
                metadata["velocity_unit"] = "angstrom/fs"
            frames.append(
                structure_class(
                    cell,
                    elements,
                    coords,
                    coords_are_cartesian=True,
                    pbc=bool(np.any(cell)),
                    site_properties=properties,
                    io_metadata=metadata,
                )
            )
        if len(frames) != len(universe.trajectory):
            raise ValueError(
                "Incomplete binary trajectory; no partial frames are returned."
            )
        return frames
    finally:
        universe.trajectory.close()


def read_hist(filename, structure_class):
    """Function: Read standard ABINIT HIST NetCDF geometry, forces and energy units.

    Args: filename: HIST.nc path. structure_class: Core constructor.
    Returns: Periodic structures with raw stored history fields retained in metadata.
    Usage: read_hist(path, Structure).
    """
    from netCDF4 import Dataset
    from canvas.geometry.io.physical import Hartree
    from canvas.geometry.io.physical import chemical_symbols
    from .specialized_readers import build

    with Dataset(filename, "r") as dataset:
        required = ("rprimd", "xred", "typat", "znucl")
        if any(key not in dataset.variables for key in required):
            raise ValueError("HIST requires rprimd, xred, typat and znucl variables.")
        arrays = {}
        for key, var in dataset.variables.items():
            array = var[:]
            if np.ma.isMaskedArray(array) and np.ma.getmaskarray(array).any():
                raise ValueError(f"HIST contains missing/incomplete {key} values.")
            arrays[key] = np.asarray(array)
        cell, coords = arrays["rprimd"] * BOHR, arrays["xred"]
        types, charges = arrays["typat"], arrays["znucl"]
        if (
            types.ndim != 1
            or charges.ndim != 1
            or np.any(types != types.astype(int))
            or np.any(charges != charges.astype(int))
            or np.any(types < 1)
            or np.any(types > len(charges))
        ):
            raise ValueError("HIST alchemical or invalid atomic types are unsupported.")
        numbers = charges.astype(int)[types.astype(int) - 1]
        if np.any(numbers < 1) or np.any(numbers >= len(chemical_symbols)):
            raise ValueError("HIST requires real integer atomic numbers.")
        if "npsp" in dataset.dimensions and "ntypat" in dataset.dimensions:
            if len(dataset.dimensions["npsp"]) != len(dataset.dimensions["ntypat"]):
                raise ValueError("HIST alchemical mixing is unsupported.")
        if (
            cell.ndim != 3
            or cell.shape[1:] != (3, 3)
            or coords.shape != (len(cell), len(types), 3)
        ):
            raise ValueError("HIST cell/coordinate dimensions are inconsistent.")
        frames = []
        for i in range(len(cell)):
            props, metadata = {"type": types.astype(int)}, {
                "source_format": "abinit-hist",
                "frame": i,
            }
            if "fcart" in arrays:
                if arrays["fcart"].shape != coords.shape:
                    raise ValueError("HIST force dimensions are inconsistent.")
                props["forces"] = arrays["fcart"][i] * Hartree / BOHR
            if "etotal" in arrays:
                if arrays["etotal"].shape != (len(cell),):
                    raise ValueError("HIST energy dimensions are inconsistent.")
                metadata["energy"] = float(arrays["etotal"][i]) * Hartree
            # Preserve additional fields with their source names/units, without guessing meanings.
            metadata["hist_fields"] = {
                key: {
                    "values": value[i].tolist(),
                    "units": getattr(
                        dataset.variables[key], "units", "ABINIT native units"
                    ),
                }
                for key, value in arrays.items()
                if key not in required + ("fcart", "etotal")
                and value.ndim
                and value.shape[0] == len(cell)
            }
            frames.append(
                build(
                    structure_class,
                    cell[i],
                    [chemical_symbols[z] for z in numbers],
                    coords[i],
                    site_properties=props,
                    io_metadata=metadata,
                )
            )
        return frames
