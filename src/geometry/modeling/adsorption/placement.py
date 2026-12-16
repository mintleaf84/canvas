"""Scientific adsorption placement operations."""

from __future__ import annotations
from numbers import Real
from typing import Dict, Optional, Sequence
import numpy as np
from canvas.geometry.geometry.periodic_geometry import minimum_image
from canvas.geometry.geometry.site_properties import site_properties
from canvas.geometry.structures.model import Structure
from .geometry import Adsorption as AdsorptionGeometry, _own_image_clash, _rotated_guest
from .shared import _geometry, _orientations, _scalar


class Adsorption(AdsorptionGeometry):
    """Scientific adsorption placement operations."""

    @staticmethod
    def add_adsorbate(
        slab_structure: "Structure",
        adsorbate_structure: "Structure",
        height: float,
        position: Sequence[float],
        rotation_angles: Optional[Dict[str, float]] = None,
    ) -> "Structure":
        """Function: Place a rigid adsorbate above the local surface along the ab-plane
            normal.

        Args:
            slab_structure (Structure): Substrate slab whose first two lattice rows
                define the surface plane.
            adsorbate_structure (Structure): Rigid molecular geometry to place on the
                substrate.
            height (float): Adsorption distance in Angstroms above the reference surface
                along its normal.
            position (Sequence[float]): Fractional in-plane adsorption point [u, v].
            rotation_angles (Optional[Dict[str, float]]): Euler angles in degrees about
                the molecular anchor.

        Returns:
            Structure: New geometry with synchronized source site properties.

        Usage:
            result = Adsorption.add_adsorbate(slab_structure, adsorbate_structure,
                height, position, rotation_angles)
        """
        height = _scalar(height, 'height')
        _geometry(slab_structure, 'slab')
        _geometry(adsorbate_structure, 'adsorbate')
        raw_position = np.asarray(position, dtype=object)
        if (raw_position.shape != (2,)
                or any(not isinstance(x, Real) or isinstance(x, (bool, np.bool_)) for x in raw_position)
                or not np.isfinite(np.asarray(raw_position, dtype=float)).all()):
            raise ValueError('position requires two finite fractional coordinates.')
        lattice = slab_structure.lattice_vectors
        normal = np.cross(lattice[0], lattice[1])
        normal /= np.linalg.norm(normal)
        angles = {} if rotation_angles is None else rotation_angles
        if not isinstance(angles, dict) or set(angles) - {'x', 'y', 'z'}:
            raise ValueError('rotation_angles requires x, y, z angle keys.')
        euler = _orientations([[angles.get(name, 0.0) for name in ('x', 'y', 'z')]])[0]
        _, molecule_positions = Adsorption._transform_adsorbate(
            adsorbate_structure,
            np.zeros(3),
            0,
            euler,
        )
        if _own_image_clash(molecule_positions, lattice, 1e-8):
            raise ValueError('Adsorbate overlaps its nonzero periodic image.')
        point = np.asarray(position, dtype=float) @ lattice[:2]
        substrate = slab_structure.cart_coords
        projected = substrate @ normal
        lateral = minimum_image(substrate - point, lattice[:2])
        lateral -= (lateral @ normal)[:, None] * normal
        distances = np.linalg.norm(lateral, axis=1)
        local = distances <= 2.0
        top = (
            float(np.max(projected[local]))
            if np.any(local)
            else (float(projected[np.argmin(distances)]) if len(projected) else 0.0)
        )
        minimum = float(np.min(molecule_positions @ normal))
        molecule_positions += point + normal * (top + height - minimum)
        output = Structure(
            lattice,
            slab_structure.atomic_species + adsorbate_structure.atomic_species,
            np.vstack([substrate, molecule_positions]),
            coords_are_cartesian=True,
            pbc=getattr(slab_structure, "pbc", True),
            site_properties=site_properties(
                [
                    (slab_structure, np.arange(slab_structure.num_atoms)),
                    (_rotated_guest(adsorbate_structure, euler), np.arange(adsorbate_structure.num_atoms)),
                ]
            ),
        )
        output._selected_atoms = np.concatenate([slab_structure.selected_atoms, adsorbate_structure.selected_atoms])
        output.record_history(
            "add_adsorbate",
            {
                "height": height,
                "position": position,
                "rotation_angles": rotation_angles,
            },
        )
        return output
