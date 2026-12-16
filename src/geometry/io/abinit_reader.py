"""ABINIT single expanded dataset geometry with explicit units and spin vectors."""

from pathlib import Path
import re
import numpy as np
from .reliable_readers import BOHR, number, length_unit


def read_abinit(filename, structure_class):
    """Function: Read explicit ABINIT cell/coordinates and supported initial atom data.

    Args: filename: Expanded input with one dataset. structure_class: Constructor.
    Returns: Periodic geometry; repeated numbers, scalecart and vector spinat retained.
    Usage: read_abinit(path, Structure).
    """
    from canvas.geometry.io.physical import chemical_symbols
    from .specialized_readers import build

    tokens = (
        " ".join(
            re.split(r"[#!]", line)[0]
            for line in Path(filename).read_text().splitlines()
        )
        .lower()
        .split()
    )
    indexed = re.compile(
        r"(?:acell|rprim|scalecart|xred|xcart|xangst|typat|znucl|spinat)\d+"
    )
    if any(indexed.fullmatch(token) for token in tokens):
        raise ValueError(
            "ABINIT dataset-indexed geometry requires an explicitly expanded single dataset."
        )

    def values(key, count, default=None):
        """Function: Expand a fixed-length literal ABINIT numeric array.

        Args: key: Variable. count: Expected size. default: Optional default array.
        Returns: Array and immediate following optional length-unit token.
        Usage: values('acell', 3, [1,1,1]).
        """
        if key not in tokens:
            if default is None:
                raise ValueError(f"ABINIT requires explicit {key}.")
            return np.asarray(default, float), None
        if tokens.count(key) != 1:
            raise ValueError(f"Duplicate ABINIT variable: {key}.")
        result, i = [], tokens.index(key) + 1
        while len(result) < count:
            if i >= len(tokens):
                raise ValueError(f"Truncated ABINIT {key}.")
            token = tokens[i]
            i += 1
            repeat = re.fullmatch(r"(\d+)\*(.+)", token)
            if repeat:
                n, value = int(repeat[1]), number(repeat[2])
                if n <= 0 or len(result) + n > count:
                    raise ValueError(f"Invalid repeated ABINIT {key} values.")
                result.extend([value] * n)
            else:
                result.append(number(token))
        unit = (
            tokens[i]
            if i < len(tokens)
            and tokens[i]
            in ("angstrom", "angstroms", "angstr", "ang", "bohr", "bohrs", "au")
            else None
        )
        return np.array(result), unit

    def integer(key, default=None):
        """Function: Validate an integral ABINIT scalar.

        Args: key: Variable. default: Optional scalar. Returns: Integer.
        Usage: integer('natom').
        """
        value = values(key, 1, None if default is None else [default])[0][0]
        if int(value) != value:
            raise ValueError(f"ABINIT {key} must be integral.")
        return int(value)

    if (
        integer("ndtset", 1) != 1
        or "natrd" in tokens
        or integer("spgroup", 1) not in (0, 1)
    ):
        raise ValueError(
            "ABINIT subset requires one explicitly expanded dataset without symmetry-generated sites."
        )
    if "angdeg" in tokens:
        raise ValueError("ABINIT angdeg cell needs an explicitly expanded rprim.")
    count, ntypes = integer("natom"), integer("ntypat", 1)
    if count <= 0 or ntypes <= 0:
        raise ValueError("ABINIT atom/type counts must be positive.")
    lengths, unit = values("acell", 3, [1, 1, 1])
    factor = (
        BOHR
        if unit is None or unit in ("bohr", "bohrs", "au")
        else length_unit("angstrom")
    )
    primitive = values("rprim", 9, np.eye(3).ravel())[0].reshape(3, 3)
    scales = values("scalecart", 3, [1, 1, 1])[0]
    if np.any(lengths <= 0) or np.any(scales <= 0):
        raise ValueError("ABINIT cell length/scalecart values must be positive.")
    cell = primitive * lengths[:, None] * scales[None, :] * factor
    types = values("typat", count, [1] * count if ntypes == 1 else None)[0]
    charges = values("znucl", ntypes)[0]
    if (
        np.any(types != types.astype(int))
        or np.any(charges != charges.astype(int))
        or np.any(types < 1)
        or np.any(types > ntypes)
        or np.any(charges < 1)
        or np.any(charges >= len(chemical_symbols))
    ):
        raise ValueError(
            "ABINIT requires valid ordered integer atomic types/numbers; alchemical mixing rejects."
        )
    modes = [key for key in ("xred", "xcart", "xangst") if key in tokens]
    if len(modes) != 1:
        raise ValueError("ABINIT requires exactly one explicit coordinate variable.")
    mode = modes[0]
    coords, unit = values(mode, 3 * count)
    factor = 1.0 if mode != "xcart" else BOHR
    if unit is not None:
        if mode == "xred":
            raise ValueError("ABINIT fractional positions cannot carry a length unit.")
        factor = BOHR if unit in ("bohr", "bohrs", "au") else 1.0
    props = {"type": types.astype(int)}
    metadata = {"source_format": "abinit"}
    if "spinat" in tokens:
        moments = values("spinat", 3 * count)[0].reshape(count, 3)
        props["mag_moments"] = moments
        metadata["magnetic_moment_unit"] = "Bohr-magneton"
    spin = {
        key: integer(key, default)
        for key, default in (("nsppol", 1), ("nspinor", 1), ("nspden", 1))
    }
    metadata["abinit_spin"] = spin
    if "vel" in tokens:
        from .abacus_reader import ATOMIC_VELOCITY

        props["velocities"] = (
            values("vel", 3 * count)[0].reshape(count, 3) * ATOMIC_VELOCITY
        )
        metadata["velocity_unit"] = "angstrom/fs"
    return build(
        structure_class,
        cell,
        [chemical_symbols[int(charges[int(t) - 1])] for t in types],
        coords.reshape(count, 3) * factor,
        cartesian=mode != "xred",
        site_properties=props,
        io_metadata=metadata,
    )
