"""Linear tetrahedron integration and elastic mass-disorder scattering."""

import numpy as np

from canvas.phonon.tetrahedron import TetrahedronTopology


def _vertex_density(frequencies, vertices):
    """Integrate the first vertex's linear basis function against delta.

    Multiplying a uniform tetrahedral measure by barycentric coordinate 0
    gives one quarter of a Dirichlet(2,1,1,1) measure. Its projected density
    is the normalized cubic B-spline with the first knot repeated. The 1/4
    cancels the spline density's factor of four. Evaluate only nonzero
    sections, treating zero knot intervals as empty (right-continuous).
    """
    if vertices.ndim == 1:
        return _vertex_density(frequencies, vertices[None])[:, 0]
    knots = np.sort(np.concatenate((vertices[..., :1], vertices), axis=-1), axis=-1)
    lo, hi = knots[..., 0], knots[..., -1]
    points = frequencies.reshape((-1,) + (1,) * lo.ndim)
    indices = np.nonzero((points >= lo) & (points < hi))
    x = frequencies[indices[0], None]
    k = knots[indices[1:]]
    values = ((x >= k[:, :-1]) & (x < k[:, 1:])).astype(float)
    for degree in (1, 2, 3):
        # A nonempty half-open span has a positive denominator. Restrict
        # ratios to their support to avoid overflow on tiny inactive spans.
        left, right = k[:, :-degree], k[:, degree:]
        t = np.divide(
            x - left,
            right - left,
            out=np.zeros_like(left, dtype=float),
            where=(x >= left) & (x < right),
        )
        values = t[:, :-1] * values[:, :-1] + (1 - t[:, 1:]) * values[:, 1:]
    result = np.zeros((len(frequencies), *lo.shape))
    result[indices] = values[:, 0] / (k[:, -1] - k[:, 0])
    return result


def _multiplets(frequencies):
    """Group adjacent sorted branches within the 1e-4 THz band tolerance."""
    edges = np.flatnonzero(np.diff(frequencies) >= 1e-4) + 1
    start = 0
    for stop in (*edges, len(frequencies)):
        if stop - start > 1:
            yield slice(start, stop)
        start = stop


def _average_final(weights, bands, axis, cutoff):
    """Trace-average weights over final degenerate subspaces in place."""
    for row, values in enumerate(bands):
        for group in _multiplets(values):
            if np.all(values[group] > cutoff):
                selection = [slice(None)] * weights.ndim
                selection[0], selection[axis] = row, group
                block = weights[tuple(selection)]
                block[:] = block.mean(axis=axis - 1, keepdims=True)


class TetrahedronWeights:
    """Accumulate the 24 incident tetrahedra at each internal mesh address."""

    def __init__(self, lattice, mesh, addresses, cutoff):
        topology = TetrahedronTopology(lattice, mesh)
        self.mesh = np.asarray(mesh)
        self.cutoff = cutoff
        self.grid = addresses
        bits = (np.arange(8)[:, None] >> np.arange(3)) & 1
        corners = bits[topology.base_tetrahedra]
        self.offsets = np.concatenate(
            [np.roll(corners, -i, axis=1) - corners[:, i : i + 1] for i in range(4)]
        )
        self.signature = self._signature(self.offsets)

    @staticmethod
    def _signature(offsets):
        """Ignore the arbitrary order of tetrahedra and their corner labels."""
        return sorted(tuple(sorted(map(tuple, tetra))) for tetra in offsets)

    def preserves(self, action):
        """Only reuse spatial maps preserving the selected microzone diagonal."""
        mapped = self.offsets @ action
        integers = np.rint(mapped)
        return np.allclose(mapped, integers, atol=1e-9, rtol=0) and (
            self._signature(integers.astype(int)) == self.signature
        )

    def _neighbors(self, ids):
        """Return the other corners, leaving a shifted coset unchanged."""
        n = len(self.grid)
        offsets = self.grid[ids % n, None, None] + self.offsets
        mapped = np.ravel_multi_index(
            (offsets % self.mesh).transpose(3, 0, 1, 2), self.mesh
        )
        return mapped + (ids // n)[:, None, None] * n

    def triplets(self, w0, frequencies, ids, partners):
        """Return the emission and both absorption weights in inverse THz."""
        neighbors = self._neighbors(ids)
        # Every corner must conserve momentum, so the second leg takes
        # the opposite shift. Negative modes do not propagate as excitations.
        left = frequencies[neighbors].clip(min=0).transpose(0, 3, 1, 2)[:, :, None]
        right = (
            frequencies[partners[neighbors]].clip(min=0).transpose(0, 3, 1, 2)[:, None]
        )
        result = []
        for a, b in ((1, 1), (-1, 1), (1, -1)):
            density = _vertex_density(w0, a * left + b * right)
            weight = density.sum(axis=-1).swapaxes(0, 1) / 6
            _average_final(weight, frequencies[ids], 2, self.cutoff)
            _average_final(weight, frequencies[partners[ids]], 3, self.cutoff)
            result.append(weight)
        return result

    def elastic(self, w0, frequencies, ids):
        """Integrate a single internal leg for elastic isotope scattering."""
        vertices = frequencies[self._neighbors(ids)].clip(min=0).transpose(0, 3, 1, 2)
        # On shell, even a symmetry copy can land on either side of a knot
        # after diagonalization. Average the two limits at fixed THz shifts.
        density = _vertex_density(w0 - 1e-12, vertices)
        density += _vertex_density(w0 + 1e-12, vertices)
        weight = density.sum(axis=-1).swapaxes(0, 1) / 12
        _average_final(weight, frequencies[ids], 2, self.cutoff)
        return weight


def mass_variance(elements, supplied):
    """Return dimensionless site variances from input or natural abundances."""
    if supplied is not None:
        values = np.asarray(supplied, dtype=float).reshape(-1)
        if len(values) not in (1, len(elements)):
            raise ValueError("Supply one mass variance or one per primitive atom.")
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError("mass_variances must be finite and non-negative.")
        return np.broadcast_to(values, (len(elements),)).copy()

    import periodictable

    variances = {}
    for symbol in set(elements):
        species = periodictable.elements.symbol(symbol)
        isotopes = [(i.mass, i.abundance) for i in species if i.abundance and i.mass]
        if not isotopes:
            raise ValueError(f"No isotope data for {symbol}. Specify mass_variances.")
        masses, fractions = np.array(isotopes).T
        fractions /= fractions.sum()
        variances[symbol] = fractions @ (1 - masses / (fractions @ masses)) ** 2
    return np.array([variances[s] for s in elements])


def isotope_widths(engine, frequencies, vectors, variances, tetrahedra, batch_size):
    """Tamura HWHM in THz, with one polarization overlap per primitive site."""
    result = np.zeros_like(frequencies)
    valid = frequencies > engine.freq_cutoff
    if not variances.any():
        return result
    for q, w0 in enumerate(frequencies):
        if not valid[q].any():
            continue
        for start in range(0, len(frequencies), batch_size):
            ids = np.arange(start, min(start + batch_size, len(frequencies)))
            if tetrahedra is None:
                delta = engine._gaussian_delta(
                    w0[:, None] - frequencies[ids, None, :], engine.sigma
                )
            else:
                delta = tetrahedra.elastic(w0, frequencies, ids)
            polar = vectors[q].conj().swapaxes(1, 2) @ vectors[ids]
            strength = np.einsum("qaij,a->qij", abs(polar) ** 2, variances)
            result[q] += np.sum(strength * delta * valid[ids, None, :], axis=(0, 2))
        result[q] *= np.pi * w0**2 / (4 * len(frequencies))
        result[q, ~valid[q]] = 0.0
        for group in _multiplets(w0):
            if np.all(valid[q, group]):
                result[q, group] = result[q, group].mean()
    return result
