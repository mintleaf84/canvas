"""Scientific adsorption geometry operations."""

from __future__ import annotations
import copy
import itertools
from typing import Dict, List, Optional, Tuple
import numpy as np
import spglib
from scipy.spatial.transform import Rotation as R
try:
    from scipy.spatial import Delaunay, QhullError
except ImportError:
    Delaunay = None
from canvas.geometry.geometry.model_geometry import ModelGeometry
from canvas.geometry.geometry.cell_geometry import CellGeometry
from canvas.geometry.geometry.lattice_matching import _reduce
from canvas.geometry.structures.model import Structure


def _own_image_clash(positions, lattice, cutoff):
    """Exclude only nonzero 2D translations, never the molecule's own bonds."""
    if cutoff == 0:
        return False
    basis, _ = _reduce(np.asarray(lattice[:2]), np.eye(2, dtype=int))
    centered = positions - positions.mean(axis=0)
    reach = 2 * np.max(np.linalg.norm(centered, axis=1)) + cutoff
    limits = np.ceil(reach * np.linalg.norm(np.linalg.pinv(basis), axis=0))
    if (not np.isfinite(limits).all() or np.max(limits) > 10000
            or (2*int(limits[0])+1)*(2*int(limits[1])+1)*len(positions)**2 > 2_000_000):
        raise ValueError('Adsorbate periodic-image check exceeds the 2000000 pair-image work bound.')
    differences = positions[:, None] - positions[None]
    for i, j in itertools.product(range(-int(limits[0]), int(limits[0])+1),
                                  range(-int(limits[1]), int(limits[1])+1)):
        if not (i or j):
            continue
        translation = np.array([i, j]) @ basis
        if np.linalg.norm(translation) <= reach:
            if np.any(np.linalg.norm(differences + translation, axis=-1) < cutoff):
                return True
    return False



def _rotated_guest(guest, angles):
    result = guest.copy()
    CellGeometry._rotate_properties(result, R.from_euler('xyz', angles, degrees=True).as_matrix().T)
    return result



class Adsorption(ModelGeometry):
    """Scientific adsorption geometry operations."""

    @staticmethod
    def _transform_adsorbate(
        adsorbate: Structure,
        target_site: np.ndarray,
        anchor_index: int,
        rotation_angles: List[float],
    ) -> Tuple[List[str], np.ndarray]:
        """Function: Rotate a molecule about its chosen anchor and translate that anchor
            to a site.

        Args:
            adsorbate (Structure): Element symbol, built-in molecule name, or
                explicit molecular Structure.
            target_site (np.ndarray): Cartesian adsorption anchor position in Angstroms.
            anchor_index (int): Molecular anchor convention: zero selects the centroid;
                positive indices are one-based atoms.
            rotation_angles (List[float]): Euler angles in degrees about the molecular
                anchor.

        Returns:
            tuple: Element symbols and transformed Cartesian molecular coordinates.

        Usage:
            result = Adsorption._transform_adsorbate(adsorbate, target_site,
                anchor_index, rotation_angles)
        """
        coords = copy.deepcopy(adsorbate.cart_coords)
        species = copy.deepcopy(adsorbate.atomic_species)

        if anchor_index == 0:
            anchor_pos = np.mean(coords, axis=0)
        elif anchor_index > 0:
            idx = anchor_index - 1
            if idx < len(coords):
                anchor_pos = coords[idx]
            else:
                raise ValueError("Anchor index out of range.")
        else:
            anchor_pos = np.mean(coords, axis=0)

        coords = coords - anchor_pos
        if any(a != 0 for a in rotation_angles):
            rot = R.from_euler("xyz", rotation_angles, degrees=True)
            coords = rot.apply(coords)
        coords = coords + target_site

        return species, coords


    @classmethod
    def _get_surface_coordinates(
        cls, structure: Structure, z_tol: float
    ) -> Tuple[np.ndarray, float]:
        """Function: Extract the original-frame topmost atoms, including small or flat
            primitive cells.

        Args:
            structure (Structure): Input periodic crystal with row lattice vectors in
                Angstroms and indexed site properties.
            z_tol (float): Depth in Angstroms below the highest surface atom to include.

        Returns:
            tuple: Surface Cartesian positions and original-frame maximum z.

        Usage:
            result = Adsorption._get_surface_coordinates(structure, z_tol)
        """
        if structure.num_atoms == 0:
            return np.empty((0, 3)), 0.0
        positions = structure.cart_coords
        maximum = float(np.max(positions[:, 2]))
        mask = positions[:, 2] >= maximum - z_tol - 1e-10
        return positions[mask], maximum


    @classmethod
    def _generate_geometric_sites_supercell(
        cls,
        surface_pos: np.ndarray,
        cell_xy: np.ndarray,
        n_extend: int = 3,
        edge_ratio_max: float = 2.0,
    ) -> Dict[str, np.ndarray]:
        """Function: Generate atop, bridge, and triangle-circumcenter sites from
            periodic Delaunay images.

        Args:
            surface_pos (np.ndarray): Cartesian coordinates of the selected surface
                atoms.
            cell_xy (np.ndarray): Independent 2x2 row lattice matrix spanning the
                projected periodic surface.
            n_extend (int): Number of periodic surface images used for Delaunay
                candidate construction.
            edge_ratio_max (float): Maximum accepted ratio of longest to shortest
                Delaunay-triangle edge.

        Returns:
            dict: Periodic ontop, bridge, and hollow candidate arrays.

        Usage:
            result = Adsorption._generate_geometric_sites_supercell(surface_pos,
                cell_xy, n_extend, edge_ratio_max)
        """
        if Delaunay is None:
            raise ImportError(
                "scipy.spatial.Delaunay is required for finding adsorption sites."
            )

        inv_cell = np.linalg.inv(cell_xy)
        reduced_cell, _ = _reduce(cell_xy, np.eye(2, dtype=int))
        reduced_inverse = np.linalg.inv(reduced_cell)
        surf_frac = (surface_pos[:, :2] @ reduced_inverse) % 1.0

        ext_fracs = []
        for i in range(-n_extend, n_extend + 1):
            for j in range(-n_extend, n_extend + 1):
                ext_fracs.append(surf_frac + [i, j])

        ext_fracs_arr = np.vstack(ext_fracs)
        ext_cart = ext_fracs_arr @ reduced_cell

        try:
            tri = Delaunay(ext_cart)
        except QhullError as error:
            raise ValueError('Periodic surface triangulation failed.') from error

        ontop = surface_pos[:, :2]
        bridge, hollow = [], []

        for simp in tri.simplices:
            p_pts = tri.points[simp]
            offsets = p_pts[1:] - p_pts[0]
            try:
                center = np.linalg.solve(2*offsets, np.sum(offsets**2, axis=1)) + p_pts[0]
            except np.linalg.LinAlgError:
                continue
            fractional_center = center @ reduced_inverse
            # Only interior periodic circumcircles have complete image support.
            # Finite-patch hull triangles must not produce wrapped ghost sites.
            if np.any(fractional_center < -1e-10) or np.any(fractional_center > 1+1e-10):
                continue
            edges = [np.linalg.norm(p_pts[i] - p_pts[(i + 1) % 3]) for i in range(3)]
            if max(edges) > edge_ratio_max * min(edges):
                continue

            for i in range(3):
                bridge.append(0.5 * (p_pts[i] + p_pts[(i + 1) % 3]))

            hollow.append(center)

        def fold(points_list: List) -> np.ndarray:
            """Function:
                Wrap and initially deduplicate Delaunay site candidates in the surface
                cell.

            Args:
                points_list: Projected Cartesian Delaunay candidate positions.

            Returns:
                numpy.ndarray: Wrapped Cartesian in-plane site positions.

            Usage:
                result = fold(points_list)
            """
            if len(points_list) == 0:
                return np.empty((0, 2))
            pts_arr = np.array(points_list)
            fracs = (pts_arr @ inv_cell) % 1.0
            # Frame rotations can put an exact boundary infinitesimally below zero.
            fracs[np.isclose(fracs, 1.0, rtol=0.0, atol=1e-12)] = 0.0
            fracs_rounded = np.round(fracs, 12)
            _, idx = np.unique(fracs_rounded, axis=0, return_index=True)
            return fracs[idx] @ cell_xy

        return {"ontop": fold(ontop), "bridge": fold(bridge), "hollow": fold(hollow)}


    @classmethod
    def _wrap_and_dedup(
        cls, points: np.ndarray, cell_xy: np.ndarray, tol: float = 0.10
    ) -> np.ndarray:
        """Function: Remove duplicate in-plane sites using exact periodic Cartesian
            distances.

        Args:
            points (np.ndarray): In-plane Cartesian candidate points.
            cell_xy (np.ndarray): Independent 2x2 row lattice matrix spanning the
                projected periodic surface.
            tol (float): Cartesian periodic equivalence tolerance in Angstroms.

        Returns:
            numpy.ndarray: Cartesian in-plane points after periodic deduplication.

        Usage:
            result = Adsorption._wrap_and_dedup(points, cell_xy, tol)
        """
        if len(points) == 0:
            return np.empty((0, 2))

        unique = []
        used = np.zeros(len(points), dtype=bool)
        center = np.array([0.5, 0.5]) @ cell_xy
        order = np.argsort(np.linalg.norm(points - center, axis=1))

        for idx in order:
            if used[idx]:
                continue
            unique.append(points[idx])
            used[idx] = True
            for j in range(len(points)):
                if not used[j]:
                    if cls._pbc_distance_2d(points[idx], points[j], cell_xy) < tol:
                        used[j] = True

        if len(unique) == 0:
            return np.empty((0, 2))
        return np.array(unique)


    @classmethod
    def _get_surface_space_group(
        cls,
        surf_pos: np.ndarray,
        surf_numbers: np.ndarray,
        cell_xy: np.ndarray,
        symprec: float,
        vacuum: float = 20.0,
    ) -> Optional[Dict[str, np.ndarray]]:
        """Function: Find decorated symmetry operations of the projected surface layer.

        Args:
            surf_pos (np.ndarray): Cartesian positions of the decorated surface layer.
            surf_numbers (np.ndarray): Integer atomic numbers corresponding to the
                surface positions.
            cell_xy (np.ndarray): Independent 2x2 row lattice matrix spanning the
                projected periodic surface.
            symprec (float): Cartesian tolerance in Angstroms for decorated symmetry
                operations.
            vacuum (float): Vacuum padding in Angstroms along nonperiodic bounding
                directions.

        Returns:
            dict | None: Fractional surface operations, or no symmetry data.

        Usage:
            result = Adsorption._get_surface_space_group(surf_pos, surf_numbers,
                cell_xy, symprec, vacuum)
        """
        if spglib is None:
            return None
        cell_3d = np.eye(3)
        cell_3d[:2, :2] = cell_xy
        cell_3d[2, 2] = vacuum

        pos_3d = np.zeros((len(surf_pos), 3))
        pos_3d[:, :2] = surf_pos[:, :2]
        pos_3d[:, 2] = vacuum / 2.0

        frac_3d = pos_3d @ np.linalg.inv(cell_3d)

        dataset = spglib.get_symmetry_dataset(
            (cell_3d, frac_3d, surf_numbers), symprec=symprec
        )
        if dataset is None:
            return None

        rots, trans = [], []
        for r_mat, t_vec in zip(dataset.rotations, dataset.translations):
            if (
                abs(abs(r_mat[2, 2]) - 1.0) < symprec
                and abs(r_mat[2, 0]) < symprec
                and abs(r_mat[2, 1]) < symprec
                and abs(t_vec[2]) < symprec
            ):
                rots.append(r_mat[:2, :2])
                trans.append(t_vec[:2])

        return {"rotations": np.array(rots), "translations": np.array(trans)}


    @classmethod
    def _symmetry_reduce_surface_group(
        cls,
        points: np.ndarray,
        sym_ops: Dict[str, np.ndarray],
        cell_xy: np.ndarray,
        tol: float,
    ) -> np.ndarray:
        """Function: Select inequivalent site representatives under the supplied surface
            operations.

        Args:
            points (np.ndarray): In-plane Cartesian candidate points.
            sym_ops (Dict[str, np.ndarray]): Fractional surface rotations and
                translations.
            cell_xy (np.ndarray): Independent 2x2 row lattice matrix spanning the
                projected periodic surface.
            tol (float): Cartesian periodic equivalence tolerance in Angstroms.

        Returns:
            numpy.ndarray: Inequivalent Cartesian in-plane representatives.

        Usage:
            result = Adsorption._symmetry_reduce_surface_group(points, sym_ops,
                cell_xy, tol)
        """
        if len(points) == 0:
            return points

        rots, trans = sym_ops["rotations"], sym_ops["translations"]
        inv_cell = np.linalg.inv(cell_xy)
        center = np.array([0.5, 0.5]) @ cell_xy

        used = np.zeros(len(points), dtype=bool)
        reduced = []

        for i, p_arr in enumerate(points):
            if used[i]:
                continue
            used[i] = True
            cluster = [i]
            p_frac = p_arr @ inv_cell

            for r_mat, t_vec in zip(rots, trans):
                p_img_frac = (r_mat @ p_frac + t_vec) % 1.0
                p_img = p_img_frac @ cell_xy
                for j, q_arr in enumerate(points):
                    if not used[j]:
                        if cls._pbc_distance_2d(p_img, q_arr, cell_xy) < tol:
                            used[j] = True
                            cluster.append(j)

            best_idx = min(
                cluster, key=lambda k: float(np.linalg.norm(points[k] - center))
            )
            reduced.append(points[best_idx])

        return np.array(reduced)


    @classmethod
    def _classify_sites(
        cls,
        points: np.ndarray,
        surface_pos: np.ndarray,
        zmax: float,
        cell_xy: np.ndarray,
        height: float,
        coord_tol: float,
    ) -> Dict[str, List[np.ndarray]]:
        """Function: Classify sites using nearest periodic coordination and attach
            physical adsorption heights.

        Args:
            points (np.ndarray): In-plane Cartesian candidate points.
            surface_pos (np.ndarray): Cartesian coordinates of the selected surface
                atoms.
            zmax (float): Original-reference Cartesian top-surface height in Angstroms.
            cell_xy (np.ndarray): Independent 2x2 row lattice matrix spanning the
                projected periodic surface.
            height (float): Adsorption distance in Angstroms above the reference surface
                along its normal.
            coord_tol (float): Distance-shell tolerance in Angstroms used to count
                nearest periodic coordination.

        Returns:
            dict: Physical adsorption coordinates grouped as ontop, bridge, or hollow.

        Usage:
            result = Adsorption._classify_sites(points, surface_pos, zmax, cell_xy,
                height, coord_tol)
        """
        classified = {"ontop": [], "bridge": [], "hollow": []}
        for p_arr in points:
            minimum = min(
                cls._pbc_distance_2d(p_arr, site[:2], cell_xy) for site in surface_pos
            )
            reach = (minimum + coord_tol) * np.linalg.norm(
                np.linalg.inv(cell_xy), axis=0
            )
            coord = 0
            inverse = np.linalg.inv(cell_xy)
            for site in surface_pos:
                difference = (p_arr - site[:2]) @ inverse
                lower = np.floor(difference - reach).astype(int)
                upper = np.ceil(difference + reach).astype(int)
                for first, second in itertools.product(
                    range(lower[0], upper[0] + 1), range(lower[1], upper[1] + 1)
                ):
                    distance = np.linalg.norm((difference - [first, second]) @ cell_xy)
                    coord += abs(distance - minimum) < coord_tol

            site_3d = np.array([p_arr[0], p_arr[1], zmax + height])

            if coord == 1:
                classified["ontop"].append(site_3d)
            elif coord == 2:
                classified["bridge"].append(site_3d)
            else:
                classified["hollow"].append(site_3d)

        return classified
