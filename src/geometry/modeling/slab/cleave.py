"""Scientific slab cleave operations."""

from __future__ import annotations
from typing import List
import numpy as np
from canvas.geometry.geometry.cell_geometry import CellGeometry
from canvas.geometry.geometry.model_geometry import ModelGeometry
from canvas.geometry.structures.model import Structure


class Slab(ModelGeometry):
    """Scientific slab cleave operations."""

    @staticmethod
    def create_slab(
        structure: "Structure",
        miller_index: List[int],
        nlayer: int,
        vacuum: float,
        from_conventional: bool = True,
        orthogonalize: bool = True,
        shiftz: float = 0.0,
        center_slab: bool = False,
    ) -> "Structure":
        """Cleave a surface, set its exact normal vacuum gap, and rigidly align it.

        nlayer counts repetitions of the oriented bulk cell. shiftz is expressed
        in the full slab supercell fractional coordinate. Zero vacuum retains
        the full periodic bulk height. Positive vacuum uses the actual atomic
        extent; orthogonalize controls only the out-of-plane cell tilt.

        Function:
            Cleave a surface, set its exact normal vacuum gap, and rigidly align it.
        Args:
            structure: Source structure with lattice rows in angstroms and indexed site
                data.
            miller_index: Three integer Miller indices, not all zero.
            nlayer: Positive number of oriented bulk-cell repetitions.
            vacuum: Nonnegative requested surface-normal vacuum gap in angstroms.
            from_conventional: Whether to standardize a decorated conventional cell
                before cutting.
            orthogonalize: Whether the slab out-of-plane cell vector is made normal to
                its surface.
            shiftz: Termination shift in fractional units of the full slab supercell.
            center_slab: Whether to split the requested vacuum equally above and below
                the atomic block.
        Notes:
            With dimensionless s=fmod(shiftz,1), snap f_z+s to its nearest integer
            within 32*binary64_epsilon*max(1,abs(f_z)+abs(s)) before periodic wrapping;
            the original shift remains in history. Lengths and vacuum are in angstroms.
        Returns:
            Independent structure preserving the indexed physical metadata.
        Usage:
            result = Slab.create_slab(structure, [0, 0, 1], 3, 15.0)
        """
        if (
            isinstance(nlayer, (bool, np.bool_))
            or not isinstance(nlayer, (int, np.integer))
            or nlayer <= 0
        ):
            raise ValueError("nlayer must be a positive integer.")
        if not np.isfinite(vacuum) or vacuum < 0 or not np.isfinite(shiftz):
            raise ValueError(
                "vacuum must be finite and nonnegative; shiftz must be finite."
            )
        bulk = CellGeometry._working_structure(structure, from_conventional)
        matrix = CellGeometry._get_transformation_matrix(
            miller_index, nlayer, orthogonalize
        )
        if np.linalg.det(bulk.lattice_vectors) < 0:
            matrix[0] *= -1
        slab = CellGeometry.apply_transformation(bulk, matrix)
        if not slab.num_atoms:
            raise ValueError("Slab generation requires at least one atom.")
        fractional = slab.frac_coords.copy()
        # Reduce the periodic shift first so large finite integers do not erase
        # fractional plane separation or inflate the rounding allowance.
        reduced_shift = np.fmod(shiftz, 1.0)
        shifted = fractional[:, 2] + reduced_shift
        # Do not split one crystallographic plane across the cut because inverse-cell
        # arithmetic leaves opposite-sign roundoff at an integer. This binary64
        # allowance scales with the two added operands; it is not a plane tolerance.
        allowance = 32 * np.finfo(np.float64).eps * np.maximum(
            1.0, np.abs(fractional[:, 2]) + abs(reduced_shift)
        )
        nearest = np.rint(shifted)
        shifted = np.where(np.abs(shifted - nearest) <= allowance, nearest, shifted)
        fractional[:, 2] = shifted % 1.0
        positions = fractional @ slab.lattice_vectors
        cell = slab.lattice_vectors.copy()
        normal = np.cross(cell[0], cell[1])
        normal /= np.linalg.norm(normal)
        height = float(cell[2] @ normal)
        if height <= 0:
            raise ValueError("Surface construction requires positive oriented height.")
        if vacuum > 0:
            projection = positions @ normal
            thickness = np.ptp(projection)
            new_height = thickness + vacuum
            tangent = np.zeros(3) if orthogonalize else cell[2] - height * normal
            cell[2] = tangent + new_height * normal
            bottom = vacuum / 2 if center_slab else 0.0
            positions += (bottom - projection.min()) * normal
        # Explicit orthonormal frame: no strain or primitive-cell standardization.
        x_axis = cell[0] / np.linalg.norm(cell[0])
        y_axis = np.cross(normal, x_axis)
        rotation = np.column_stack((x_axis, y_axis, normal))
        slab.lattice_vectors = cell @ rotation
        slab.cart_coords = positions @ rotation
        CellGeometry._rotate_properties(slab, rotation)
        slab._reciprocal_lattice = None
        slab.wrap_positions()
        slab.sort_atoms(by=["z", "element"], in_place=True)
        slab.record_history(
            "create_slab",
            {
                "miller_index": list(miller_index),
                "nlayer": nlayer,
                "vacuum": vacuum,
                "from_conventional": from_conventional,
                "orthogonalize": orthogonalize,
                "shiftz": shiftz,
                "center_slab": center_slab,
            },
        )
        return slab


    @staticmethod
    def create_terminated_slab(
        structure: "Structure",
        miller_index: List[int],
        repeats: int,
        vacuum: float,
        termination: float = 0.0,
        from_conventional: bool = True,
        orthogonalize: bool = True,
    ) -> "Structure":
        """Build one stoichiometric slab at a periodic termination offset.

        Function:
            Shift the cleavage phase within one oriented bulk-cell repeat.
            Preserve atom counts and indexed properties while adding vacuum
            only after periodic wrapping. Existing slab APIs are unchanged.
        Args:
            structure: Source periodic structure; never mutated.
            miller_index: Three integer Miller indices, not all zero.
            repeats: Positive integer count of oriented bulk-cell repeats.
            vacuum: Nonnegative normal vacuum gap in angstroms.
            termination: Cleavage offset in units of one oriented repeat.
                Values wrap periodically; -0.5 and +0.5 are identical.
            from_conventional: Whether to standardize the decorated input.
            orthogonalize: Whether to remove the out-of-plane cell tilt.
        Returns:
            One independent slab with a small bottom clearance and most
            vacuum above the atomic block.
        Usage:
            slab = Slab.create_terminated_slab(
                structure, [0, 0, 1], 6, 15.0, termination=0.25
            )
        """
        CellGeometry._get_transformation_matrix(miller_index, repeats, orthogonalize)
        if isinstance(termination, (bool, np.bool_)) or not np.isfinite(termination):
            raise ValueError("termination must be a finite real offset.")
        phase = (float(termination) + 0.5) % 1.0 - 0.5
        slab = Slab.create_slab(
            structure,
            miller_index,
            repeats,
            vacuum,
            from_conventional=from_conventional,
            orthogonalize=orthogonalize,
            shiftz=-phase / repeats,
            center_slab=False,
        )
        # Keep the slab near the lower cell face without placing atoms on it.
        # Translation redistributes the existing vacuum; it does not change it.
        bottom_clearance = min(0.5, float(vacuum) * 0.1)
        if bottom_clearance > 0:
            positions = slab.cart_coords.copy()
            positions[:, 2] += bottom_clearance
            slab.cart_coords = positions
        slab.record_history(
            "create_terminated_slab",
            {
                "repeats": repeats,
                "termination": phase,
                "bottom_clearance": bottom_clearance,
            },
        )
        return slab


    @staticmethod
    def add_vacuum(
        structure: "Structure", axis: int, vacuum_size: float, center: bool = False
    ) -> "Structure":
        """Set the exact surface-normal vacuum gap without rescaling atom positions.

        Thickness is the extent of the supplied, contiguous atomic block along
        the normal to the other two lattice vectors. Split blocks must first
        be unwrapped or centered to choose the intended cut.

        Function:
            Set the exact surface-normal vacuum gap without rescaling atom positions.
        Args:
            structure: Source structure with lattice rows in angstroms and indexed site
                data.
            axis: Rotation direction or centering axes, as described above.
            vacuum_size: Requested positive surface-normal vacuum gap in angstroms.
            center: Optional pivot or centering flag, as described above.
        Returns:
            Independent structure preserving the indexed physical metadata.
        Usage:
            result = Slab.add_vacuum(structure, 2, 15.0)
        """
        target = CellGeometry._working_structure(structure, False)
        if (
            isinstance(axis, (bool, np.bool_))
            or not isinstance(axis, (int, np.integer))
            or not 0 <= axis < 3
        ):
            raise ValueError("axis must be 0, 1 or 2.")
        if not np.isfinite(vacuum_size) or vacuum_size <= 0:
            raise ValueError("vacuum_size must be finite and positive.")
        if not target.num_atoms:
            raise ValueError("Vacuum placement requires at least one atom.")
        other = [i for i in range(3) if i != axis]
        normal = np.cross(
            target.lattice_vectors[other[0]], target.lattice_vectors[other[1]]
        )
        normal /= np.linalg.norm(normal)
        height = float(target.lattice_vectors[axis] @ normal)
        if height < 0:
            normal, height = -normal, -height
        positions = target.cart_coords
        projection = positions @ normal
        thickness = np.ptp(projection)
        new_height = thickness + float(vacuum_size)
        # Keep the in-plane part of a tilted lattice vector unchanged.
        target.lattice_vectors[axis] += (new_height - height) * normal
        shift = (vacuum_size / 2 if center else 0.0) - projection.min()
        target.cart_coords = positions + shift * normal
        target._reciprocal_lattice = None
        target.wrap_positions()
        target.record_history(
            "add_vacuum", {"axis": axis, "vacuum_size": vacuum_size, "center": center}
        )
        return target
