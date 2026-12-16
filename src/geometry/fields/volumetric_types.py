"""Scientific source values, typed channels and explicit real-space sampling."""

from dataclasses import dataclass
from typing import Any
import numpy as np

QUANTITIES = frozenset(
    (
        "electron_density",
        "charge_density",
        "density_difference",
        "magnetization_density",
        "potential_energy",
        "electrostatic_potential",
        "elf",
        "orbital",
        "ldos",
        "scalar_unknown",
    )
)


@dataclass
class GridGeometry:
    """Sample positions in angstroms; array order is z,y,x and step rows x,y,z."""

    shape_zyx: tuple[int, int, int]
    origin_angstrom: np.ndarray
    step_vectors_angstrom: np.ndarray
    pbc: tuple[bool, bool, bool]
    endpoint_inclusive: tuple[bool, bool, bool]

    def __post_init__(self):
        """Function: Validate dimensions and finite independent steps.
        Args: None. Returns: None. Usage: GridGeometry(shape, origin, steps, pbc, endpoints).
        Raises: ValueError for invalid dimensions, flags, or nonfinite or dependent steps.
        A pivoted log-determinant tests numerical independence without a minimum
        absolute step volume.
        """
        if len(self.shape_zyx) != 3 or any(
            isinstance(n, bool) or int(n) != n or n < 1 for n in self.shape_zyx
        ):
            raise ValueError("Grid dimensions must be three positive integers.")
        self.shape_zyx = tuple(int(n) for n in self.shape_zyx)
        self.origin_angstrom = np.array(self.origin_angstrom, dtype=float, copy=True)
        self.step_vectors_angstrom = np.array(
            self.step_vectors_angstrom, dtype=float, copy=True
        )
        if self.origin_angstrom.shape != (3,) or self.step_vectors_angstrom.shape != (
            3,
            3,
        ):
            raise ValueError("Invalid grid origin or step shape.")
        if (
            not np.isfinite(self.origin_angstrom).all()
            or not np.isfinite(self.step_vectors_angstrom).all()
        ):
            raise ValueError("Grid geometry must be finite.")
        sign, log_volume = np.linalg.slogdet(self.step_vectors_angstrom)
        if sign == 0 or not np.isfinite(log_volume):
            raise ValueError("Grid steps must be independent")
        for name in ("pbc", "endpoint_inclusive"):
            flags = getattr(self, name)
            if len(flags) != 3 or any(
                not isinstance(v, (bool, np.bool_)) for v in flags
            ):
                raise ValueError(f"{name} requires three boolean flags.")
            setattr(self, name, tuple(bool(v) for v in flags))

    @property
    def span_vectors(self):
        """Physical spans; singleton axes retain their source step."""
        counts = [
            max(1, n - int(end))
            for n, end in zip(self.shape_zyx[::-1], self.endpoint_inclusive)
        ]
        return np.asarray(counts)[:, None] * self.step_vectors_angstrom

    def position(self, i, j, k):
        """Function: Locate an x,y,z sample. Args: i,j,k: indices.
        Returns: Cartesian angstrom row. Usage: geometry.position(0,0,0).
        """
        return self.origin_angstrom + np.array([i, j, k]) @ self.step_vectors_angstrom


@dataclass
class FieldChannel:
    """One real finite scalar array with an explicit quantity and unit."""

    values: np.ndarray
    quantity: str
    unit: str
    metadata: dict

    def __post_init__(self):
        """Function: Validate scalar source data without reducing precision.
        Args: None. Returns: None. Usage: FieldChannel(values, quantity, unit, {}).
        """
        values = np.asarray(self.values)
        if (
            values.dtype.kind not in "fiu"
            or values.ndim != 3
            or not np.isfinite(values).all()
        ):
            raise ValueError(
                "Field values must be finite real three-dimensional numbers."
            )
        self.values = np.array(
            values,
            dtype=(
                values.dtype
                if values.dtype in (np.dtype("float32"), np.dtype("float64"))
                else float
            ),
            copy=True,
        )
        if (
            self.quantity not in QUANTITIES
            or not isinstance(self.unit, str)
            or not self.unit
        ):
            raise ValueError("Unknown quantity or missing unit.")
        units = {
            "electron_density": {"electron/angstrom^3", "electron/bohr^3"},
            "charge_density": {"e/angstrom^3", "e/bohr^3"},
            "density_difference": {
                "electron/angstrom^3",
                "electron/bohr^3",
                "e/angstrom^3",
                "e/bohr^3",
            },
            "magnetization_density": {"mu_B/angstrom^3", "mu_B/bohr^3"},
            "potential_energy": {"eV", "hartree", "Ry"},
            "electrostatic_potential": {"V"},
            "elf": {"dimensionless"},
        }
        if (
            self.unit != "unknown"
            and self.quantity in units
            and self.unit not in units[self.quantity]
        ):
            raise ValueError("Quantity and unit are incompatible.")
        self.metadata = dict(self.metadata)


@dataclass
class FieldDataset:
    """All channels sharing one sampling geometry, with optional atomic structure."""

    structure: Any
    geometry: GridGeometry
    channels: dict[str, FieldChannel]
    primary_channel: str
    provenance: dict
    source_format_data: dict

    def __post_init__(self):
        """Function: Check shared grid and primary channel.
        Args: None. Returns: None. Usage: FieldDataset(structure, grid, channels, primary, {}, {}).
        """
        if not self.channels or self.primary_channel not in self.channels:
            raise ValueError("A dataset requires a primary channel.")
        if any(
            not isinstance(k, str) or not k or c.values.shape != self.geometry.shape_zyx
            for k, c in self.channels.items()
        ):
            raise ValueError("Every field channel must match the grid shape.")

    def integral(self, channel=None):
        """Function: Integrate a density using source steps and endpoint weights.
        Args: channel: ID or primary. Returns: Integral. Usage: dataset.integral().
        """
        field = self.channels[channel or self.primary_channel]
        if field.quantity not in (
            "electron_density",
            "charge_density",
            "density_difference",
            "magnetization_density",
        ) or field.unit not in (
            "electron/angstrom^3",
            "e/angstrom^3",
            "mu_B/angstrom^3",
        ):
            raise ValueError(
                "A density with known canonical units is required for integration."
            )
        values = field.values.astype(float, copy=True)
        for axis, inclusive in enumerate(self.geometry.endpoint_inclusive[::-1]):
            if inclusive and values.shape[axis] > 1:
                selection = [slice(None)] * 3
                selection[axis] = [0, -1]
                values[tuple(selection)] *= 0.5
        return float(
            values.sum() * abs(np.linalg.det(self.geometry.step_vectors_angstrom))
        )
