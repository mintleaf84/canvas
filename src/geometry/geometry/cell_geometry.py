"""Scientific implementation for geometry: cell_geometry; no HTTP or workspace state."""

from __future__ import annotations

import copy
import itertools
import math
from collections import deque
from typing import List

import numpy as np
import spglib

from canvas.geometry.structures.model import Structure


class CellGeometry:
    """Related scientific operations with independent feature ownership."""

    @staticmethod
    def apply_transformation(
        structure: "Structure", transformation_matrix: np.ndarray
    ) -> "Structure":
        """Replicate an integer lattice quotient while preserving indexed site data.

        Floating arrays with integer values remain accepted. Arbitrary real
        cuts and fractional primitive reductions are rejected explicitly; this
        operation never invokes primitive-cell discovery or merges atoms.

        Function:
            Replicate an integer lattice quotient while preserving indexed site data.
        Args:
            structure: Source structure with lattice rows in angstroms and indexed site
                data.
            transformation_matrix: Nonsingular integer 3-by-3 row-basis transformation;
                integer-valued floats are accepted.
        Returns:
            Independent structure preserving the indexed physical metadata.
        Usage:
            result = CellGeometry.apply_transformation(structure, np.eye(3))
        """
        target = CellGeometry._working_structure(structure, False)
        matrix = np.asarray(transformation_matrix, dtype=float)
        if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
            raise ValueError("Transformation matrix must be a finite 3-by-3 array.")
        if not np.allclose(matrix, np.rint(matrix), atol=1e-10, rtol=0):
            raise ValueError(
                "Periodic redefinition requires an integer lattice matrix;"
                " noncommensurate real matrices are unsupported."
            )
        matrix = np.rint(matrix).astype(np.int64)
        a, b, c = [[int(v) for v in row] for row in matrix]
        determinant = (
            a[0] * (b[1] * c[2] - b[2] * c[1])
            - a[1] * (b[0] * c[2] - b[2] * c[0])
            + a[2] * (b[0] * c[1] - b[1] * c[0])
        )
        if determinant == 0:
            raise ValueError("Transformation matrix must be nonsingular.")
        count = abs(determinant)
        periodic = np.asarray(getattr(target, 'pbc', [True]*3), dtype=bool)
        if not periodic.all():
            if np.any(matrix != np.diag(np.diag(matrix))) or np.any(np.diag(matrix) <= 0):
                raise ValueError('Partial-periodic cells support positive diagonal supercells; mixed-axis redefinition requires a fully periodic reference.')
            # Replicate open axes as finite translated copies without folding
            # coordinates through an artificial transverse periodic boundary.
            repeats = np.diag(matrix)
            shifts = np.asarray(list(itertools.product(*(range(int(n)) for n in repeats))))
            fractional = target.frac_coords.copy()
            fractional[:, periodic] %= 1.0
            positions = ((fractional[:, None, :] + shifts) / repeats).reshape(-1, 3)
            indices = np.repeat(np.arange(target.num_atoms), count)
            result = Structure(matrix @ target.lattice_vectors,
                               np.asarray(target.atomic_species)[indices].tolist(), positions,
                               site_properties={key: value[indices].copy() for key, value in target.site_properties.items()},
                               comment=target.comment, pbc=periodic)
            result._selected_atoms = target.selected_atoms[indices].copy()
            for name in ('history', 'dislocation_metadata', 'io_metadata'):
                if hasattr(target, name):
                    setattr(result, name, copy.deepcopy(getattr(target, name)))
            result.record_history('apply_transformation', {'transformation_matrix': matrix.tolist()})
            return result
        inverse = np.linalg.inv(matrix)
        # Enumerate the finite quotient Z^3 / (Z^3 M) exactly, rather than a large box.
        adjugate = np.rint(inverse * determinant).astype(np.int64)
        generators = [tuple(int(v) % count for v in row) for row in adjugate]
        queue = deque([(0, 0, 0)])
        seen = {(0, 0, 0)}
        representatives = []
        while queue:
            point = queue.popleft()
            representatives.append(point)
            for generator in generators:
                candidate = tuple((point[i] + generator[i]) % count for i in range(3))
                if candidate not in seen:
                    seen.add(candidate)
                    queue.append(candidate)
        if len(representatives) != count:
            raise ArithmeticError("Integer quotient enumeration failed.")
        shifts = np.asarray(representatives, dtype=float) / count
        if determinant < 0:
            shifts = (-shifts) % 1.0
        fractional = target.frac_coords % 1.0
        positions = ((fractional @ inverse)[:, None, :] + shifts[None, :, :]).reshape(
            -1, 3
        ) % 1.0
        indices = np.repeat(np.arange(target.num_atoms), count)
        species = np.asarray(target.atomic_species)[indices]
        # Match the historical coordinate-then-element ordering without merging sites.
        order = np.lexsort((positions[:, 2], positions[:, 1], positions[:, 0], species))
        indices, positions, species = indices[order], positions[order], species[order]
        result = Structure(
            matrix @ target.lattice_vectors,
            species.tolist(),
            positions,
            site_properties={
                key: value[indices].copy()
                for key, value in target.site_properties.items()
            },
            comment=target.comment,
        )
        result._selected_atoms = target.selected_atoms[indices].copy()
        result.history = copy.deepcopy(getattr(target, "history", []))
        for name in ('pbc', 'dislocation_metadata', 'io_metadata'):
            if hasattr(target, name):
                setattr(result, name, copy.deepcopy(getattr(target, name)))
        result.record_history(
            "apply_transformation", {"transformation_matrix": matrix.tolist()}
        )
        return result

    @staticmethod
    def _from_parameters_to_matrix(
        a: float, b: float, c: float, alpha: float, beta: float, gamma: float
    ) -> np.ndarray:
        """Construct a validated positive-volume row-vector lattice in angstroms.

        Function:
            Construct a validated positive-volume row-vector lattice in angstroms.
        Args:
            a: Positive first lattice-vector length in angstroms.
            b: Positive second lattice-vector length in angstroms.
            c: Positive third lattice-vector length in angstroms.
            alpha: Angle between the second and third lattice rows in degrees.
            beta: Angle between the first and third lattice rows in degrees.
            gamma: Angle between the first and second lattice rows in degrees.
        Returns:
            The validated result described above; invalid input raises before mutation.
        Usage:
            cell = CellGeometry._from_parameters_to_matrix(3, 4, 5, 90, 90, 90)
        """
        parameters = np.array([a, b, c, alpha, beta, gamma], dtype=float)
        if not np.all(np.isfinite(parameters)) or np.any(parameters[:3] <= 0):
            raise ValueError("Lattice lengths must be finite and positive.")
        if np.any(parameters[3:] <= 0) or np.any(parameters[3:] >= 180):
            raise ValueError(
                "Lattice angles must lie strictly between 0 and 180 degrees."
            )
        cos_a, cos_b, cos_g = np.cos(np.deg2rad(parameters[3:]))
        sin_g = np.sin(np.deg2rad(gamma))
        metric_factor = (
            1
            - cos_a * cos_a
            - cos_b * cos_b
            - cos_g * cos_g
            + 2 * cos_a * cos_b * cos_g
        )
        if metric_factor <= 0:
            raise ValueError("Lattice angles do not define a positive-volume metric.")
        return np.array(
            [
                [a, 0.0, 0.0],
                [b * cos_g, b * sin_g, 0.0],
                [
                    c * cos_b,
                    c * (cos_a - cos_b * cos_g) / sin_g,
                    c * np.sqrt(metric_factor) / sin_g,
                ],
            ]
        )

    @staticmethod
    def _get_transformation_matrix(
        miller_index: List[int], nlayers: int, find_orthogonal: bool = True
    ) -> np.ndarray:
        """Construct integer surface vectors without primitive-cell searches.

        Function:
            Construct integer surface vectors without primitive-cell searches.
        Args:
            miller_index: Three integer Miller indices, not all zero.
            nlayers: Positive number of oriented bulk-cell repetitions.
            find_orthogonal: Whether to request an orthogonal integer-index surface
                construction.
        Returns:
            The validated result described above; invalid input raises before mutation.
        Usage:
            matrix = CellGeometry._get_transformation_matrix([1, 1, 0], 2)
        """
        values = np.asarray(miller_index)
        if (
            values.shape != (3,)
            or values.dtype.kind not in "iu"
            or values.dtype.kind == "b"
        ):
            raise ValueError("Miller indices must be three integers.")
        if (
            isinstance(nlayers, (bool, np.bool_))
            or not isinstance(nlayers, (int, np.integer))
            or nlayers <= 0
        ):
            raise ValueError("nlayers must be a positive integer.")
        h, k, l = map(int, values)
        divisor = math.gcd(h, math.gcd(k, l))
        if divisor == 0:
            raise ValueError("Miller indices cannot all be zero.")
        h, k, l = h // divisor, k // divisor, l // divisor
        normal = np.array([h, k, l], dtype=np.int64)
        if find_orthogonal:
            first = np.array([1, 0, 0]) if h == k == 0 else np.array([k, -h, 0])
            first //= math.gcd(*map(int, first))
            second = np.cross(normal, first)
            second //= math.gcd(*map(int, second))
        else:
            if h == k == 0:
                first, second = np.array([1, 0, 0]), np.array([0, 1, 0])
            else:
                gcd_hk, x, y = CellGeometry._bezout(h, k)
                first = np.array([k // gcd_hk, -h // gcd_hk, 0])
                second = np.array([x * l, y * l, -gcd_hk])
        matrix = np.array([first, second, normal * nlayers], dtype=np.int64)
        if np.linalg.det(matrix) < 0:
            matrix[0] *= -1
        return matrix

    @staticmethod
    def _working_structure(structure, conventional=False):
        """Validate and copy a structure; optionally construct its conventional cell.

        Function:
            Validate and copy a structure; optionally construct its conventional cell.
        Args:
            structure: Source structure with lattice rows in angstroms and indexed site
                data.
            conventional: Whether to standardize to a conventional cell without
                idealizing positions.
        Returns:
            Independent structure preserving the indexed physical metadata.
        Usage:
            copy = CellGeometry._working_structure(structure)
        """
        cell = np.asarray(structure.lattice_vectors, dtype=float)
        coords = np.asarray(structure.atomic_coords, dtype=float)
        if (
            cell.shape != (3, 3)
            or not np.all(np.isfinite(cell))
            or np.linalg.matrix_rank(cell) != 3
        ):
            raise ValueError("A finite nonsingular 3D lattice is required.")
        if coords.size == 0:
            coords = coords.reshape(0, 3)
        if coords.shape != (structure.num_atoms, 3) or not np.all(np.isfinite(coords)):
            raise ValueError("Coordinates must contain one finite vector per atom.")
        target = structure.copy()
        target.atomic_coords = coords.copy()
        target.history = copy.deepcopy(getattr(structure, "history", []))
        for name, value in target.site_properties.items():
            if len(value) != target.num_atoms:
                raise ValueError(f"Site property {name} is not aligned with atoms.")
        if not conventional:
            return target
        if hasattr(target, 'dislocation_metadata') and not np.all(getattr(target, 'pbc', [True]*3)):
            raise ValueError('Conventional-cell symmetry requires fully periodic input; use use_conventional=False for open-cell supercells.')
        if not target.num_atoms:
            raise ValueError("Conventional-cell construction requires atoms.")
        # Decorated species prevent standardization from identifying unlike sites.
        signatures, representatives, types = {}, [], []
        for index, symbol in enumerate(target.atomic_species):
            signature = (
                symbol,
                bool(target.selected_atoms[index]),
                tuple(
                    (name, value.dtype.str, repr(np.asarray(value[index]).tolist()))
                    for name, value in sorted(target.site_properties.items())
                ),
            )
            if signature not in signatures:
                signatures[signature] = len(representatives) + 1
                representatives.append(index)
            types.append(signatures[signature])
        standardized = spglib.standardize_cell(
            (cell, target.frac_coords, types), to_primitive=False, no_idealize=True
        )
        if standardized is None:
            raise ValueError("Conventional-cell standardization failed.")
        lattice, positions, identifiers = standardized
        indices = np.array(
            [representatives[int(identifier) - 1] for identifier in identifiers]
        )
        result = Structure(
            lattice,
            [target.atomic_species[i] for i in indices],
            positions,
            site_properties={
                name: value[indices] for name, value in target.site_properties.items()
            },
            comment=target.comment,
        )
        result._selected_atoms = target.selected_atoms[indices].copy()
        result.history = target.history
        result.record_history(
            "conventional_cell", {"to_primitive": False, "no_idealize": True}
        )
        return result

    @staticmethod
    def _rotate_properties(structure, rotation):
        """Rotate recognized Cartesian vector and tensor site properties.

        Function:
            Rotate recognized Cartesian vector and tensor site properties.
        Args:
            structure: Source structure with lattice rows in angstroms and indexed site
                data.
            rotation: Row-vector Cartesian transformation matrix.
        Returns:
            None. The documented state update or regression assertions are applied.
        Usage:
            CellGeometry._rotate_properties(structure, np.eye(3))
        """
        for name, value in list(structure.site_properties.items()):
            if name in (
                "forces",
                "force",
                "velocities",
                "velocity",
                "mag_moments",
                "magmom",
                "magmoms",
            ) and value.shape == (structure.num_atoms, 3):
                factor = (
                    np.linalg.det(rotation)
                    if name in ("mag_moments", "magmom", "magmoms")
                    else 1.0
                )
                structure._site_properties[name] = factor * value @ rotation
            elif name in (
                "stress",
                "stresses",
                "virial",
                "virials",
            ) and value.shape == (structure.num_atoms, 3, 3):
                structure._site_properties[name] = np.einsum(
                    "ij,njk,kl->nil", rotation.T, value, rotation
                )

    @staticmethod
    def _bezout(first, second):
        """Return a positive gcd and signed Bezout coefficients for two integers.

        Function:
            Return a positive gcd and signed Bezout coefficients for two integers.
        Args:
            first: First integer or slab input for the operation described above.
            second: Second integer or slab input for the operation described above.
        Returns:
            The validated result described above; invalid input raises before mutation.
        Usage:
            divisor, x, y = CellGeometry._bezout(2, 3)
        """
        a, b, x0, x1, y0, y1 = abs(first), abs(second), 1, 0, 0, 1
        while b:
            quotient, remainder = divmod(a, b)
            a, b = b, remainder
            x0, x1 = x1, x0 - quotient * x1
            y0, y1 = y1, y0 - quotient * y1
        return a, x0 if first >= 0 else -x0, y0 if second >= 0 else -y0
