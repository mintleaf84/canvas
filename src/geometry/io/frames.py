"""Small in-memory records for interchange with row cells and indexed data."""

from types import SimpleNamespace

import numpy as np

from .physical import atomic_masses, atomic_numbers


class Cell(np.ndarray):
    """A Cartesian row basis."""

    @property
    def array(self):
        return np.asarray(self)

    @property
    def handedness(self):
        return np.sign(np.linalg.det(self))

    def standard_form(self):
        """Return lower triangular cell and orthogonal Cartesian rotation."""
        q, r = np.linalg.qr(self.T)
        axes = q.T * np.sign(np.diag(r))[:, None]
        return self @ axes.T, axes


class Constraint:
    """A site selection with fixed Cartesian or fractional axes."""

    def __init__(self, index, mask=(True, True, True)):
        self.index = np.atleast_1d(index).astype(int)
        self.mask = np.array(mask, bool)

    def get_indices(self):
        return self.index

    def todict(self):
        return dict(
            name=type(self).__name__,
            kwargs=dict(a=self.index.tolist(), mask=self.mask.tolist()),
        )


class FixCartesian(Constraint):
    """Fixed Cartesian components."""


class FixScaled(Constraint):
    """Fixed fractional components."""


class Symbols(list):
    """Ordered chemical species."""

    def indices(self):
        return {s: np.flatnonzero(np.asarray(self) == s) for s in set(self)}


class Frame:
    """Store geometry, metadata and optional results without a calculator."""

    def __init__(self, symbols, positions, cell=None, pbc=False, info=None):
        self.symbols = Symbols(symbols)
        self.positions = np.array(positions, float).reshape(len(symbols), 3)
        self.arrays = {
            "numbers": np.array([atomic_numbers[s] for s in symbols]),
            "positions": self.positions,
        }
        self.set_cell(np.zeros((3, 3)) if cell is None else cell)
        self.set_pbc(pbc)
        self.constraints = []
        self.info = dict(info or {})
        self.calc = None
        self.origin = np.zeros(3)

    def __len__(self):
        return len(self.symbols)

    def set_cell(self, cell, scale_atoms=False):
        if scale_atoms:
            self.positions[:] = self.get_scaled_positions() @ cell
        self.cell = np.asarray(cell, float).reshape(3, 3).view(Cell)

    def set_pbc(self, pbc):
        self.pbc = np.broadcast_to(pbc, (3,)).astype(bool)

    def get_scaled_positions(self, wrap=True):
        coords = np.linalg.solve(self.cell.T, self.positions.T).T
        if wrap:
            coords[:, self.pbc] %= 1
        return coords

    def set_scaled_positions(self, values):
        self.positions[:] = values @ self.cell.array

    def get_volume(self):
        return abs(np.linalg.det(self.cell))

    def get_chemical_symbols(self):
        return list(self.symbols)

    def set_array(self, key, values):
        array = np.asarray(values)
        if len(array) != len(self):
            raise ValueError(f"Wrong site count for {key}")
        self.arrays[key] = array.copy()

    new_array = set_array

    def get_array(self, key):
        return self.arrays[key].copy()

    def has(self, key):
        return key in self.arrays

    def get_masses(self):
        return self.arrays.get("masses", atomic_masses[self.arrays["numbers"]])

    def set_masses(self, values):
        self.set_array("masses", values)

    def set_initial_charges(self, values):
        self.set_array("initial_charges", values)

    def get_initial_charges(self):
        return self.arrays.get("initial_charges", np.zeros(len(self)))

    def set_initial_magnetic_moments(self, values):
        self.set_array("initial_magmoms", values)

    def get_initial_magnetic_moments(self):
        return self.arrays.get("initial_magmoms", np.zeros(len(self)))

    def set_momenta(self, values, apply_constraint=False):
        self.set_array("momenta", values)

    def get_momenta(self):
        return self.arrays["momenta"].copy()

    def set_velocities(self, values):
        self.set_momenta(np.asarray(values) * self.get_masses()[:, None])

    def get_velocities(self):
        return self.get_momenta() / self.get_masses()[:, None]

    def set_constraint(self, values):
        self.constraints = list(values)

    def set_celldisp(self, origin):
        self.origin = np.array(origin, float)

    def get_celldisp(self):
        return self.origin.copy()

    def set_results(self, **results):
        self.calc = SimpleNamespace(results=results)
