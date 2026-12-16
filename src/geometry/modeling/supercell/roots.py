"""Scientific implementation for modeling: supercell; no HTTP or workspace state."""

from __future__ import annotations

from typing import Any, Dict, List, Union

import numpy as np

from canvas.geometry.geometry.cell_geometry import CellGeometry
from canvas.geometry.geometry.model_geometry import ModelGeometry
from canvas.geometry.structures.model import Structure


class SupercellRoots(ModelGeometry):
    """Scientific roots responsibilities for supercell."""

    @staticmethod
    def enumerate_surface_roots(
        structure: "Structure", max_root: int = 25, tolerance: float = 1e-8
    ) -> List[Dict[str, Any]]:
        """Find positive integer surface similarities with canonical rotation.

        The first two full 3D lattice rows define the surface metric. Each
        returned integer matrix has determinant/root == area_multiple and
        preserves that metric up to isotropic scaling and proper rotation.
        Search roots 1..1000 with 0 < tolerance <= 1e-3, at most 100 basis
        reduction steps, and integer coefficients bounded by 1e6; exceeding
        these finite limits raises ValueError. Rotation is in degrees and is
        the smallest nonnegative angle of the equivalent integer similarities.
        """
        from canvas.geometry.geometry.surface_roots import enumerate_surface_roots

        return enumerate_surface_roots(structure, max_root, tolerance)


    @staticmethod
    def create_root_surface(
        structure: "Structure", root: int, tolerance: float = 1e-8
    ) -> "Structure":
        """Build an exact integer surface root and rigidly align a to its source.

        Preserve every component of c under the same rigid rotation as atoms,
        vectors and tensors. No cell strain is imposed. The bounded search is
        shared with enumerate_surface_roots; output is limited to 1e6 atoms.
        """
        candidates = Supercell.enumerate_surface_roots(structure, root, tolerance)
        candidate = next((entry for entry in candidates if entry['root'] == root), None)
        if candidate is None:
            raise ValueError(f'Root {root} is unavailable for the supplied surface metric within the documented finite search limits.')
        if candidate['num_atoms'] > 1_000_000:
            raise ValueError('Root surface construction exceeds the 1e6 atom limit.')
        result = CellGeometry.apply_transformation(structure, candidate['matrix'])
        normal = np.cross(structure.lattice_vectors[0], structure.lattice_vectors[1])
        normal /= np.linalg.norm(normal)
        angle = np.radians(candidate['rotation'])
        nx, ny, nz = normal
        cross = np.array([[0., -nz, ny], [nz, 0., -nx], [-ny, nx, 0.]])
        rotation = (np.cos(angle) * np.eye(3) + (1 - np.cos(angle)) * np.outer(normal, normal)
                    + np.sin(angle) * cross)
        coordinates = result.cart_coords
        result.lattice_vectors = result.lattice_vectors @ rotation
        result.cart_coords = coordinates @ rotation
        CellGeometry._rotate_properties(result, rotation)
        result._reciprocal_lattice = None
        result.record_history('create_root_surface', {
            'root': int(root), 'tolerance': float(tolerance),
            'transformation_matrix': candidate['matrix'], 'rotation': candidate['rotation'],
            'area_multiple': int(root),
        })
        return result

