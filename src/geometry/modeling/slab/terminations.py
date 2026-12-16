"""Scientific slab terminations operations."""

from __future__ import annotations
import itertools
from typing import Dict, List
import numpy as np
from scipy.optimize import linear_sum_assignment
from canvas.core.geometry import minimum_image
from canvas.geometry.geometry.cell_geometry import CellGeometry
from canvas.geometry.structures.model import Structure
from .cleave import Slab as SlabCleave


class Slab(SlabCleave):
    """Scientific slab terminations operations."""

    @staticmethod
    def create_unique_slabs(
        structure: "Structure",
        miller_index: List[int],
        nlayer: int,
        vacuum: float,
        from_conventional: bool = True,
        orthogonalize: bool = True,
        tol: float = 1e-3,
        deduplicate: bool = True,
    ) -> List[Dict]:
        """Enumerate termination cuts and compare full decorated three-dimensional
        slabs.

        deduplicate=True applies the shared minimum-generated-size xy-periodic
        filter, with a protected normal and verified site properties. False returns
        raw cuts. Matching uses 1e-5 relative lattice and .001 Angstrom site bounds;
        tol continues to control layer grouping/termination labels. Unresolved
        comparisons retain their candidates.

        Equivalence includes in-plane lattice isometries, periodic translations
        with the surface normal held fixed; species, positions and site properties map
        bijectively. tol is a fractional layer-grouping tolerance. Errors are
        propagated rather than silently skipping failed terminations.

        Function:
            Enumerate termination cuts and compare full decorated three-dimensional
            slabs.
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
            tol: Positive fractional tolerance for layer grouping and slab comparison.
        Returns:
            List of dictionaries containing structure, shift, label and num_atoms.
        Usage:
            slabs = Slab.create_unique_slabs(structure, [0, 0, 1], 3, 15.)
        """
        if not isinstance(deduplicate,(bool,np.bool_)):raise ValueError('deduplicate must be boolean.')
        CellGeometry._get_transformation_matrix(miller_index, nlayer, orthogonalize)
        if not np.isfinite(tol) or tol <= 0:
            raise ValueError("tol must be finite and positive.")
        bulk = CellGeometry._working_structure(structure, from_conventional)
        probe = Slab.create_slab(bulk, miller_index, 1, 0.0, False, orthogonalize)
        heights = np.sort(probe.frac_coords[:, 2] % 1.0)
        if not len(heights):
            return []
        groups = [[heights[0]]]
        for height in heights[1:]:
            if height - groups[-1][0] < tol:
                groups[-1].append(height)
            else:
                groups.append([height])
        if len(groups) > 1 and groups[0][0] + 1 - groups[-1][-1] < tol:
            groups[0] += [height - 1 for height in groups.pop()]
        results = []
        for group in groups:
            shift = -float(np.mean(group)) / nlayer
            slab = Slab.create_slab(
                bulk, miller_index, nlayer, vacuum, False, orthogonalize, shift
            )
            z = slab.cart_coords[:, 2]
            tolerance = tol * max(np.ptp(z), 1.0)
            bottom = sorted(
                set(np.asarray(slab.atomic_species)[abs(z - z.min()) <= tolerance])
            )
            top = sorted(
                set(np.asarray(slab.atomic_species)[abs(z - z.max()) <= tolerance])
            )
            label = f'Termination {len(results)+1} ({"+".join(bottom)}-{"+".join(top)})'
            results.append(
                {
                    "structure": slab,
                    "shift": shift,
                    "label": label,
                    "num_atoms": slab.num_atoms,
                }
            )
        if deduplicate:
            from canvas.geometry.geometry.generated_structure_matching import deduplicate_generated_structures
            groups=deduplicate_generated_structures([entry['structure'] for entry in results],periodic='xy')
            results=[results[i] for i in groups['unique_indices']]
        return results


    @staticmethod
    def _equivalent_slabs(first, second, tolerance):
        """Test species-preserving slab isometries with a full positional bijection.

        Function:
            Test species-preserving slab isometries with a full positional bijection.
        Args:
            first: First integer or slab input for the operation described above.
            second: Second integer or slab input for the operation described above.
            tolerance: Nonnegative Cartesian distance tolerance in angstroms.
        Returns:
            The validated result described above; invalid input raises before mutation.
        Usage:
            same = Slab._equivalent_slabs(first, second, 1e-3)
        """
        if first.num_atoms != second.num_atoms or sorted(
            first.atomic_species
        ) != sorted(second.atomic_species):
            return False
        if first.site_properties.keys() != second.site_properties.keys():
            return False
        cell = first.lattice_vectors
        if not np.allclose(
            cell @ cell.T,
            second.lattice_vectors @ second.lattice_vectors.T,
            atol=tolerance,
            rtol=0,
        ):
            return False
        metric = cell[:2] @ cell[:2].T
        minimum = np.linalg.eigvalsh(metric).min()
        bounds = np.ceil(np.sqrt(np.diag(metric) / minimum)).astype(int)
        rows = []
        for length, bound in zip(np.diag(metric), bounds):
            rows.append(
                [
                    np.array(v)
                    for v in itertools.product(
                        range(-int(bound), int(bound) + 1), repeat=2
                    )
                    if abs(np.array(v) @ metric @ np.array(v) - length) <= tolerance
                ]
            )
        z_first, z_second = first.cart_coords[:, 2], second.cart_coords[:, 2]
        z_first, z_second = z_first - z_first.mean(), z_second - z_second.mean()
        species_first = np.asarray(first.atomic_species)
        species_second = np.asarray(second.atomic_species)
        # Normal coordinates are never periodic or inverted by the proper
        # in-plane isometries below. Reject incompatible layer populations once.
        for symbol in set(first.atomic_species):
            if not np.allclose(
                np.sort(z_first[species_first == symbol]),
                np.sort(z_second[species_second == symbol]),
                atol=tolerance, rtol=0,
            ):
                return False
        frac_first, frac_second = first.frac_coords[:, :2], second.frac_coords[:, :2]
        for row0, row1 in itertools.product(*rows):
            matrix = np.array([row0, row1])
            determinant = round(np.linalg.det(matrix))
            if determinant != 1 or not np.allclose(
                matrix @ metric @ matrix.T, metric, atol=tolerance, rtol=0
            ):
                continue
            mapped = frac_first @ matrix
            for anchor, symbol in enumerate(second.atomic_species):
                if (symbol != first.atomic_species[0]
                        or abs(z_second[anchor] - z_first[0]) > tolerance):
                    continue
                difference = (mapped + frac_second[anchor] - mapped[0])[
                    :, None, :
                ] - frac_second[None, :, :]
                lateral_distance = np.linalg.norm(minimum_image(
                    (difference @ cell[:2]).reshape(-1, 3), cell, [True, True, False]
                ), axis=1)
                dz = (determinant * z_first)[:, None] - z_second[None, :]
                costs = np.sqrt(lateral_distance.reshape(dz.shape) ** 2 + dz * dz)
                compatible = (
                    np.asarray(first.atomic_species)[:, None]
                    == np.asarray(second.atomic_species)[None, :]
                )
                # A slab equivalence must preserve its physical decoration as well.
                rotation = np.eye(3)
                rotation[:2, :2] = np.linalg.solve(cell[:2, :2], matrix @ cell[:2, :2])
                rotation[2, 2] = determinant
                for name, value in first.site_properties.items():
                    transformed = value
                    if name in (
                        "forces",
                        "velocities",
                        "mag_moments",
                    ) and value.shape == (first.num_atoms, 3):
                        transformed = value @ rotation
                    other = second.site_properties[name]
                    if value.dtype.kind in "biufc":
                        equal = np.isclose(
                            transformed[:, None], other[None, :], atol=1e-10, rtol=1e-10
                        )
                    else:
                        equal = transformed[:, None] == other[None, :]
                    compatible &= np.all(
                        equal.reshape(first.num_atoms, second.num_atoms, -1), axis=2
                    )
                costs[~compatible] = 1e100
                left, right = linear_sum_assignment(costs)
                if np.all(costs[left, right] <= tolerance):
                    return True
        return False
