"""Directional elasticity in Cartesian coordinates for bulk crystals and sheets."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from canvas.soec.deformations import voigt_to_elastic_tensor


def _unit(vector, dim):
    """Normalize one or more finite, nonzero Cartesian directions."""
    vector = np.asarray(vector, dtype=float)
    if vector.shape[-1:] != (dim,) or not np.isfinite(vector).all():
        raise ValueError(f"Expected finite Cartesian directions of length {dim}")
    scale = np.max(np.abs(vector), axis=-1, keepdims=True)
    if np.any(scale == 0):
        raise ValueError("A direction cannot be zero")
    vector = vector / scale
    return vector / np.linalg.norm(vector, axis=-1, keepdims=True)


def _basis(n):
    """Build orthonormal row vectors spanning the space perpendicular to n."""
    if n.shape[-1] == 2:
        return np.stack((-n[..., 1], n[..., 0]), axis=-1)[..., None, :]
    seed = np.eye(3)[np.argmin(np.abs(n), axis=-1)]
    u = _unit(np.cross(n, seed), 3)
    return np.stack((u, np.cross(n, u)), axis=-2)


def _project(basis, matrix):
    """Restrict a quadratic form to an orthonormal transverse basis."""
    return basis @ matrix @ basis.swapaxes(-1, -2)


class DirectionalElasticity:
    """Analyze engineering stiffness in GPa (3D) or N/m (2D).

    Supply density in kg/m³ or kg/m² for phase speeds. Lattice vectors
    are rows in the same Cartesian frame as the stiffness.
    """

    def __init__(self, stiffness, *, density_si=None, lattice=None):
        matrix = np.asarray(stiffness, dtype=float)
        self.c = voigt_to_elastic_tensor(matrix)
        self.dim = len(self.c)
        values = np.linalg.eigvalsh(matrix)
        threshold = 1e-4 if self.dim == 3 else 3 * np.finfo(float).eps * values[-1]
        if values[0] <= threshold:
            raise ValueError("Directional analysis requires stable stiffness")
        inverse = np.linalg.inv(matrix)
        self.s = voigt_to_elastic_tensor((inverse + inverse.T) / 2, compliance=True)
        self.density_si = None if density_si is None else float(density_si)
        if density_si is not None and (
            not np.isfinite(self.density_si) or self.density_si <= 0
        ):
            raise ValueError("Mass density must be finite and positive")
        self.lattice = None if lattice is None else np.array(lattice, dtype=float)
        if lattice is not None and (
            self.lattice.shape != (3, 3) or not np.isfinite(self.lattice).all()
            or np.linalg.matrix_rank(self.lattice) < 3
        ):
            raise ValueError("Expected a nonsingular 3x3 row lattice")

    @classmethod
    def from_file(cls, filename, *, density_si=None, lattice=None):
        """Read a CANVAS SOEC tensor file or a plain square stiffness matrix."""
        path = Path(filename).expanduser()
        rows = np.loadtxt(path, ndmin=2)
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("# density_si ") and density_si is None:
                density_si = float(line.split()[2])
            if line.startswith("# lattice_angstrom ") and lattice is None:
                lattice = np.array(line.split()[2:], dtype=float).reshape(3, 3)
        width = rows.shape[1]
        if width not in (3, 6) or len(rows) not in (width, 2 * width):
            raise ValueError("Expected a 3x3 or 6x6 stiffness with optional compliance")
        return cls(rows[:width], density_si=density_si, lattice=lattice)

    @property
    def units(self):
        """Return scalar property names and their output units."""
        modulus = "GPa" if self.dim == 3 else "N/m"
        result = {
            "young": modulus,
            "compressibility": "1/GPa" if self.dim == 3 else "m/N",
        }
        for suffix in (("_min", "_max") if self.dim == 3 else ("",)):
            result["shear" + suffix] = modulus
            result["poisson" + suffix] = "1"
        if self.density_si is not None:
            result.update({f"v{i+1}": "m/s" for i in range(self.dim)})
        return result

    def crystal_direction(self, uvw):
        """Convert direct-lattice indices to a Cartesian unit direction."""
        if self.lattice is None:
            raise ValueError("A reference lattice is required for crystal indices")
        return _unit(_unit(uvw, self.dim) @ self.lattice[:self.dim, :self.dim],
                     self.dim)

    def section(self, plane="xy", points=361):
        """Return angles in degrees and unit directions in a Cartesian or hkl cut."""
        if not isinstance(points, int) or points < 3:
            raise ValueError("A section requires at least three samples")
        angles = np.linspace(0, 360, points)
        t = np.deg2rad(angles)
        if isinstance(plane, str) and plane in ("xy", "xz", "yz"):
            if self.dim == 2 and plane != "xy":
                raise ValueError("Only the xy section exists for a sheet")
            u, v = np.eye(self.dim)[["xyz".index(a) for a in plane]]
        else:
            if self.dim != 3 or self.lattice is None:
                raise ValueError("Miller sections require a 3D reference lattice")
            hkl = plane.replace(",", " ").split() if isinstance(plane, str) else plane
            hkl = np.asarray(hkl, dtype=float)
            if hkl.shape != (3,) or not np.all(hkl == np.round(hkl)):
                raise ValueError("Use three Miller indices, for example '1 1 0'")
            normal = _unit(np.linalg.solve(self.lattice, hkl), 3)
            axis = np.eye(3)[np.argmin(abs(normal))]
            u = _unit(axis - normal * (axis @ normal), 3)
            v = np.cross(normal, u)
        return angles, np.cos(t[:, None]) * u + np.sin(t[:, None]) * v

    def christoffel(self, direction):
        """Return speeds in ascending order, row polarizations and longitudinal weights.

        The eigenproblem is C_ijkl n_j n_l p_k = rho v² p_i. At a repeated
        eigenvalue only the eigenspace is unique. Sheets have no flexural mode.
        """
        if self.density_si is None:
            raise ValueError("Supply density_si to compute sound velocities")
        n = _unit(direction, self.dim)
        gamma = np.einsum("ijkl,...j,...l->...ik", self.c, n, n)
        values, vectors = np.linalg.eigh(gamma)
        if np.any(values <= 0):
            raise ValueError("Non-positive Christoffel eigenvalue")
        speed = np.sqrt(values * (1e9 if self.dim == 3 else 1) / self.density_si)
        pol = vectors.swapaxes(-1, -2)
        return speed, pol, np.einsum("...ij,...j->...i", pol, n) ** 2

    def evaluate(self, direction, transverse=None):
        """Evaluate directions of shape (..., dim), optionally at a specified m.

        For a fixed n, transverse extrema are exact eigenvalues of projected
        compliance forms. Each *_direction is a Cartesian transverse vector.
        """
        n = _unit(direction, self.dim)
        basis = _basis(n)
        if transverse is not None:
            m = _unit(transverse, self.dim)
            n, m = np.broadcast_arrays(n, m)
            if np.any(abs(np.sum(n * m, axis=-1)) > 1e-9):
                raise ValueError("Transverse and loading directions must be orthogonal")
            basis = m[..., None, :]
        axial = np.einsum("ijkl,...k,...l->...ij", self.s, n, n)
        young = 1 / np.einsum("...ij,...i,...j->...", axial, n, n)
        shear = np.einsum("ijkl,...j,...l->...ik", self.s, n, n)
        result = {
            "young": young,
            "compressibility": np.trace(axial, axis1=-2, axis2=-1),
        }
        for name, matrix in (("shear", shear), ("poisson", axial)):
            values, vectors = np.linalg.eigh(_project(basis, matrix))
            if name == "shear":
                values = 0.25 / values
            else:
                values = -young[..., None] * values
            directions = vectors.swapaxes(-1, -2) @ basis
            # Both transforms reverse the ascending eigenvalue order.
            suffixes = ("",) if values.shape[-1] == 1 else ("_max", "_min")
            for i, suffix in enumerate(suffixes):
                key = name + suffix
                result[key] = values[..., i]
                result[key + "_direction"] = directions[..., i, :]
        if self.density_si is not None:
            speed, pol, weight = self.christoffel(n)
            for i in range(self.dim):
                key = f"v{i+1}"
                result[key] = speed[..., i]
                result[key + "_polarization"] = pol[..., i, :]
                result[key + "_longitudinal"] = weight[..., i]
        return result

    def extrema(self, samples=2048):
        """Search both bounds using hemisphere sampling and tangent refinement.

        Return estimated global extrema, without a global optimality guarantee.
        Sampling is deterministic and antipodally symmetric in the observables.
        """
        if not isinstance(samples, int) or samples < 16:
            raise ValueError("Use at least 16 direction samples")
        index = np.arange(samples)
        if self.dim == 2:
            angle = np.pi * index / samples
            grid = np.column_stack((np.cos(angle), np.sin(angle)))
        else:
            z = (index + 0.5) / samples
            radius = np.sqrt(1 - z*z)
            angle = np.pi * (3 - np.sqrt(5)) * index
            grid = np.column_stack((radius*np.cos(angle), radius*np.sin(angle), z))
        grid = np.vstack((np.eye(self.dim), grid))
        data = self.evaluate(grid)
        targets = []
        for name in self.units:
            if name.endswith("_max"):
                continue
            targets.extend([(name, 1), (name.replace("_min", "_max"), -1)])
        # Start in distinct basins, avoiding four samples of the same peak.
        seeds = []
        for key, sign in targets:
            chosen = []
            for index in np.argsort(sign * data[key]):
                if all(abs(grid[index] @ grid[j]) < 0.98 for j in chosen):
                    chosen.append(index)
                    if len(chosen) == 4:
                        break
            seeds.append(chosen)
        n = grid[seeds]
        ring = np.arange(8) * np.pi / 4
        offsets = np.column_stack((np.cos(ring), np.sin(ring)))
        if self.dim == 2:
            offsets = np.array([[1.0], [-1.0]])
        step = 2 * np.pi / samples ** (1 / (self.dim - 1))
        while step > 1e-8:
            trial = n[..., None, :] + step * (offsets @ _basis(n))
            trial = _unit(np.concatenate((n[..., None, :], trial), axis=-2), self.dim)
            values = self.evaluate(trial)
            score = np.stack([sign * values[key][i]
                              for i, (key, sign) in enumerate(targets)])
            best = np.argmin(score, axis=-1)
            n = np.take_along_axis(trial, best[..., None, None], axis=2)[:, :, 0]
            step *= 0.5
        data = self.evaluate(n)
        bounds = {}
        for i, (key, sign) in enumerate(targets):
            j = np.argmin(sign * data[key][i])
            row = {"value": float(data[key][i, j]), "direction": n[i, j]}
            for suffix in ("direction", "polarization", "longitudinal"):
                if key + "_" + suffix in data:
                    label = "transverse" if suffix == "direction" else suffix
                    row[label] = data[key + "_" + suffix][i, j]
            name = key.removesuffix("_min").removesuffix("_max")
            bounds.setdefault(name, {})["min" if sign == 1 else "max"] = row
        return bounds

    def plot(self, prefix="CANVAS", *, plane=None):
        """Regenerate data and figures directly from stiffness without a solver."""
        from canvas.soec.plotter import SOECPlotter

        return self.export(prefix, plane=plane, plotter=SOECPlotter(None))

    def export(self, prefix="CANVAS", *, plane=None, plotter=None):
        """Save Cartesian samples and optional independent plots without refitting."""
        folder = Path(f"{prefix}_directional").expanduser()
        files = []
        planes = ["xy"] if self.dim == 2 else ["xy", "xz", "yz"]
        if plane is not None and not isinstance(plane, str):
            plane = " ".join(map(str, plane))
        if plane and plane not in planes:
            self.section(plane, points=3)
            planes.append(plane)
        folder.mkdir(parents=True, exist_ok=True)
        for cut in planes:
            angle, n = self.section(cut)
            label = cut if cut in ("xy", "xz", "yz") else "hkl_" + "_".join(
                str(int(float(x))) for x in cut.replace(",", " ").split()
            )
            data = self.evaluate(n)
            path = folder / f"{label}.dat"
            self._save(path, n, data, angle)
            files.append(path)
            if plotter is not None:
                files.extend(
                    plotter.plot_section(folder, label, angle, data, self.units)
                )
        if self.dim == 3:
            theta, phi = np.meshgrid(np.linspace(0, np.pi, 49),
                                     np.linspace(0, 2*np.pi, 97), indexing="ij")
            n = np.stack((np.sin(theta)*np.cos(phi), np.sin(theta)*np.sin(phi),
                          np.cos(theta)), axis=-1)
            data = self.evaluate(n)
            path = folder / "surface.dat"
            self._save(path, n, data)
            files.append(path)
            if plotter is not None:
                files.extend(plotter.plot_surfaces(folder, n, data, self.units))
        return files

    def _save(self, path, directions, data, angle=None):
        """Export all columns, including transverse axes and acoustic character."""
        fields = {"angle_deg": angle} if angle is not None else {}
        fields["n"] = directions
        fields.update(data)
        names, columns = [], []
        units = self.units
        for key, value in fields.items():
            if value.ndim == directions.ndim:
                for axis, component in zip("xyz", np.moveaxis(value, -1, 0)):
                    names.append(f"{key}_{axis}")
                    columns.append(component.ravel())
            else:
                names.append(key)
                columns.append(value.ravel())
        description = " ".join(f"{k}[{u}]" for k, u in units.items())
        np.savetxt(path, np.column_stack(columns), fmt="%.12g",
                   header=" ".join(names) + "\n" + description)
