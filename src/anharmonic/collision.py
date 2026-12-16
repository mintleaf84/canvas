"""Solve the symmetrized linearized three-phonon Boltzmann equation."""

import warnings
from inspect import signature

import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres

from canvas.anharmonic.integration import _multiplets


class CollisionOperator:
    """Store one row block per external q representative and temperature.

    The storage contains only the in-scattering terms. Main-diagonal total
    linewidths are added after averaging degenerate rows and columns.
    """

    def __init__(self, orbits, frequencies, cutoff, n_temp, budget):
        self.nq, self.nb = frequencies.shape
        self.size = self.nq * self.nb
        self.orbits = orbits
        self.rows = np.searchsorted(orbits.representatives, orbits.sources)
        self.groups = []
        for iq, values in enumerate(frequencies):
            for group in _multiplets(values):
                if np.all(values[group] > cutoff):
                    self.groups.append((iq, group))
        self.actions = []
        for action in np.unique(orbits.actions):
            points = np.flatnonzero(orbits.actions == action)
            mapping = orbits.maps[action]
            self.actions.append((points, mapping, np.argsort(mapping)))
        shape = (n_temp, len(orbits.representatives), self.nb, self.nq, self.nb)
        required = 8 * int(np.prod(shape))
        row_bytes = 8 * self.nb * self.size
        # Two ordered buffers for all temperatures and a temporary gather
        # when restoring columns. Bound the row copies in each GMRES product.
        scratch = (2 * n_temp + 1) * row_bytes
        if required + scratch > budget:
            raise MemoryError(
                f"Iterative BTE rows need {(required + scratch) / 1024**2:.1f} MiB. "
                "Increase "
                "scattering_memory_mb or reduce temperatures or qpoint_mesh."
            )
        self.storage_bytes = required + scratch
        self.row_batch = min(64, (budget - required) // row_bytes)
        self.blocks = np.zeros(shape)

    def store(self, iq, temperature, first, second, restore, reverse):
        """Restore ordered columns after little-group and exchange reduction."""
        # Each ordered column occurs once. Exchange switches the remaining
        # occupation factor from the second internal leg to the first one.
        row = np.searchsorted(self.orbits.representatives, iq)
        block = self.blocks[temperature, row]
        block[:] = first[restore].transpose(1, 0, 2)
        if np.any(reverse):
            block[:, reverse] = second[restore[reverse]].transpose(1, 0, 2)

    def _project(self, modes):
        """Apply degenerate-subspace averaging without modifying the caller."""
        if not self.groups:
            return modes
        projected = modes.copy()
        for point, bands in self.groups:
            projected[point, bands] = modes[point, bands].mean()
        return projected

    def multiply(self, it, diagonal, vector):
        """Evaluate Gamma*x + P*(C + C.T)*P*x/2 on a full-mesh vector."""
        x = self._project(vector.reshape(self.nq, self.nb))
        y = np.zeros_like(x)
        rows = self.blocks[it]
        if len(self.actions) == 1 and len(rows) == self.nq:
            matrix = rows.reshape(self.size, self.size)
            y[:] = (matrix @ x.ravel() + matrix.T @ x.ravel()).reshape(x.shape)
        else:
            for points, mapping, inverse in self.actions:
                # mapping rotates the original addresses to the representative
                # frame. The transpose action scatters them back.
                rotated = x[inverse].ravel()
                partial = np.zeros(self.size)
                for start in range(0, len(points), self.row_batch):
                    ids = points[start : start + self.row_batch]
                    matrix = rows[self.rows[ids]].reshape(-1, self.size)
                    y[ids] += (matrix @ rotated).reshape(-1, self.nb)
                    partial += matrix.T @ x[ids].ravel()
                    del matrix
                y += partial.reshape(self.nq, self.nb)[mapping]
        return diagonal.ravel() * vector + 0.5 * self._project(y).ravel()

    def solve(self, it, linewidths, driving, volume, tolerance, maxiter):
        """Solve for each Cartesian drive with a right diagonal preconditioner."""
        rhs = driving.reshape(self.size, 3)
        solution = np.zeros_like(rhs)
        count = np.zeros(3, dtype=int)
        residuals = np.zeros(3)
        if not np.isfinite(self.blocks[it]).all():
            raise FloatingPointError("Non-finite three-phonon collision elements.")
        if np.any((linewidths.ravel() == 0) & np.any(rhs != 0, axis=1)):
            raise RuntimeError(
                "A heat-carrying mode has zero linewidth. Check the mesh and "
                "scattering channels before solving the iterative BTE."
            )
        scale = np.where(linewidths.ravel() > 0, linewidths.ravel(), 1.0)
        operator = LinearOperator(
            (self.size, self.size),
            matvec=lambda x: self.multiply(it, linewidths, x / scale),
            dtype=float,
        )
        # SciPy 1.10 and 1.11 still use tol for relative GMRES tolerance.
        keyword = "rtol" if "rtol" in signature(gmres).parameters else "tol"
        for axis in range(3):
            norm = np.linalg.norm(rhs[:, axis])
            if not norm:
                continue
            target = rhs[:, axis] / norm

            def track(_):
                count[axis] += 1

            y, info = gmres(
                operator,
                target,
                atol=0.0,
                maxiter=maxiter,
                restart=min(60, self.size),
                callback=track,
                callback_type="legacy",
                **{keyword: tolerance},
            )
            residual = np.linalg.norm(operator @ y - target)
            if info or not np.isfinite(residual) or residual > tolerance:
                raise RuntimeError(
                    f"Iterative BTE failed on {'xyz'[axis]} after {count[axis]} "
                    f"iterations. Relative residual {residual:.3e}, requested "
                    f"{tolerance:.3e}. Check mesh and linewidths or increase "
                    "bte_max_iterations."
                )
            residuals[axis] = residual
            solution[:, axis] = norm * y / scale
        self.response = solution.reshape(driving.shape)
        tensor = rhs.T @ solution / (4 * np.pi * 1e12 * volume * self.nq)
        tensor = (tensor + tensor.T) / 2
        if np.linalg.eigvalsh(tensor).min() < -tolerance * np.linalg.norm(tensor):
            warnings.warn(
                "Iterative BTE produced a negative principal conductivity. "
                "Check mesh and energy conservation before interpreting it.",
                RuntimeWarning,
                stacklevel=2,
            )
        return tensor, count, residuals
