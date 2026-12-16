"""Wang non-analytic phonon correction for three-dimensional bulk insulators."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from canvas.core.geometry import minimum_image


@dataclass(frozen=True)
class WangNAC:
    """Cartesian Born tensors, electronic dielectric tensor and eV Å factor."""

    factor: float
    dielectric: np.ndarray
    born: np.ndarray
    gamma_direction: np.ndarray

    @classmethod
    def from_file(cls, filename, gamma_direction=None):
        """Read the full VASPKIT Born file in primitive POSCAR atom order.

        The first row is the Coulomb conversion factor in eV Å. The next
        row is the electronic dielectric tensor, followed by one Born tensor
        per atom. All tensors use nine row-major Cartesian components.
        An optional Γ approach direction uses fractional reciprocal coordinates.
        """
        path = Path(filename)
        rows = []
        for line in path.read_text().splitlines():
            line = line.split("#", 1)[0].split("!", 1)[0].strip()
            if line:
                rows.append(line.split())
        if len(rows) < 3 or len(rows[0]) != 1 or any(len(row) != 9 for row in rows[1:]):
            raise ValueError(f"{path}: expected a factor, dielectric tensor and full Born tensors.")
        convert = lambda token: float(token.replace("D", "E").replace("d", "e"))
        factor = convert(rows[0][0])
        tensors = np.array([[convert(token) for token in row] for row in rows[1:]]).reshape(-1, 3, 3)
        dielectric, born = tensors[0], tensors[1:]
        direction = np.zeros(3) if gamma_direction is None else np.asarray(gamma_direction, dtype=float)
        if (not np.isfinite(factor) or factor <= 0 or not np.isfinite(tensors).all()
                or direction.shape != (3,) or not np.isfinite(direction).all()):
            raise ValueError(f"{path}: invalid factor, tensor or Gamma direction.")
        if (not np.allclose(dielectric, dielectric.T, rtol=0, atol=1e-8)
                or np.min(np.linalg.eigvalsh(dielectric)) <= 0):
            raise ValueError(f"{path}: electronic dielectric tensor must be symmetric positive definite.")
        # Enforce the acoustic charge-neutrality sum rule in the same way as VASPKIT.
        born = born - born.mean(axis=0)
        return cls(factor, dielectric, born, direction.copy())

    def effective_charges(self, q_cart, reciprocal):
        """Get Zᵀq̂ and the dielectric screening for the nearest reciprocal image."""
        fractional = np.linalg.solve(reciprocal.T, q_cart)
        if np.linalg.norm(fractional - np.rint(fractional)) < 1e-10:
            q_cart = self.gamma_direction @ reciprocal
        else:
            q_cart = minimum_image(q_cart, reciprocal)
        magnitude = np.linalg.norm(q_cart)
        if magnitude <= 1e-10:
            return None
        direction = q_cart / magnitude
        return direction @ self.born, float(direction @ self.dielectric @ direction)
