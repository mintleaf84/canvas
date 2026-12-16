"""Construct periodic Voronoi and lattice Wigner-Seitz polyhedra.

# PRESERVED CODE NOTICE - DO NOT DELETE: ATOMKIT Structure Voronoi Computation Subsystem

Row lattices and Cartesian coordinates are in angstroms. Periodic neighbor
coverage is bounded by a certified lattice Wigner-Seitz circumsphere, rather
than a fixed translation grid. Primitive selection uses explicit rational basis
transforms, never spglib primitive-cell search. Mesh vertices in Voronoi reports
are absolute; lattice Wigner-Seitz vertices remain center-relative for API
compatibility. The latter reports explicitly identify both coordinate frames.

Atomic packing fraction uses nonoverlapping, site-centered spheres with radii
half the nearest periodic neighbor distance; no chemical-radius model is implied.
Voronoi volume fractions are reported separately. Bond segments include complete
periodic neighbors of selected home sites, even when polyhedra are clipped.
"""

from __future__ import annotations

import copy
import itertools
from collections import Counter
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, HalfspaceIntersection, QhullError, cKDTree

from canvas.geometry.structures.protocols import StructureProtocol
from canvas.geometry.analysis.structure_reciprocal import ReciprocalLattice, _selected_lattice, _validated_lattice


if TYPE_CHECKING:
    import plotly.graph_objects as go

def _geometry_arrays(structure):
    """Function: Validate row lattice, Cartesian positions, and chemical labels.

    Args:
        structure: Structure protocol exposing Cartesian geometry.
    Returns:
        tuple: Independent lattice and position arrays and string species labels.
    Usage:
        lattice, positions, species = _geometry_arrays(structure)
    """
    lattice = _validated_lattice(structure.lattice_vectors)
    positions = np.array(structure.cart_coords, dtype=float, copy=True)
    if (
        positions.ndim != 2
        or positions.shape[1] != 3
        or not len(positions)
        or not np.all(np.isfinite(positions))
    ):
        raise ValueError(
            "Cartesian coordinates must be a finite nonempty N by 3 array."
        )
    species = None
    for name in ("atomic_species", "species", "elements"):
        labels = getattr(structure, name, None)
        if labels is not None and len(labels):
            species = list(map(str, labels))
            break
    if species is None:
        species = ["X"] * len(positions)
    if len(species) != len(positions):
        raise ValueError("Species and coordinate counts must agree.")
    return lattice, positions, species


def _freeze_state(value):
    """Function: Convert nested numerical state into an exact comparison key.

    Args:
        value: Array, mapping, sequence, scalar, or None.
    Returns:
        tuple or scalar: Content-preserving immutable representation.
    Usage:
        key = _freeze_state(structure.site_properties)
    """
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            return (value.shape, _freeze_state(value.tolist()))
        return (value.dtype.str, value.shape, value.tobytes())
    if isinstance(value, dict):
        return tuple((key, _freeze_state(item)) for key, item in sorted(value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_state(item) for item in value)
    return value


def _state_key(structure, options):
    """Function: Fingerprint mutable geometry, selection, and analysis options.

    Args:
        structure: Mutable structure protocol.
        options: Tuple of parameters controlling geometry and filtering.
    Returns:
        tuple: Content key used only for in-memory result caching.
    Usage:
        key = _state_key(structure, (tolerance,))
    """
    lattice, positions, species = _geometry_arrays(structure)
    return (
        lattice.tobytes(),
        positions.tobytes(),
        tuple(species),
        _freeze_state(options),
        _freeze_state(getattr(structure, "selected_atoms", None)),
        _freeze_state(getattr(structure, "site_properties", None)),
    )


def _nonnegative(value, name):
    """Function: Validate a finite nonnegative distance or threshold.

    Args:
        value: Scalar to validate.
        name: Parameter name for the error message.
    Returns:
        float: Validated numerical value.
    Usage:
        tolerance = _nonnegative(tolerance, "tolerance")
    """
    if not np.isscalar(value) or not np.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative.")
    return float(value)


def _ordered_face(vertices, indices, normal):
    """Function: Order convex face vertices around the outward unit normal.

    Args:
        vertices: Cartesian polyhedron vertices.
        indices: Indices belonging to one planar facet.
        normal: Outward unit normal of the facet.
    Returns:
        list: Counterclockwise vertex indices when viewed from outside.
    Usage:
        face = _ordered_face(vertices, indices, normal)
    """
    indices = np.asarray(indices, dtype=int)
    relative = vertices[indices] - vertices[indices].mean(axis=0)
    axis = relative[0] / np.linalg.norm(relative[0])
    second = np.cross(normal, axis)
    angles = np.arctan2(relative @ second, relative @ axis)
    return indices[np.argsort(angles)].tolist()


def _solid_mesh(vertices, triangles, edges, volume):
    """Return Cartesian triangles, physical polygon loops, volume and area.

    Group triangles connected across edges that are absent from the physical
    boundary-edge set. The output keeps the original zero-based vertex indices.
    """
    boundary = {tuple(edge) for edge in edges}
    diagonals = {}
    adjacent = [[] for _ in triangles]
    for i, (a, b, c) in enumerate(triangles):
        for endpoints in ((a, b), (b, c), (c, a)):
            edge = tuple(sorted(endpoints))
            if edge not in boundary:
                if edge in diagonals:
                    j = diagonals.pop(edge)
                    adjacent[i].append(j)
                    adjacent[j].append(i)
                else:
                    diagonals[edge] = i

    xyz = vertices[np.asarray(triangles)]
    normals = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
    center = vertices.mean(axis=0)
    remaining = set(range(len(triangles)))
    polygons = []
    for i in range(len(triangles)):
        if i not in remaining:
            continue
        remaining.remove(i)
        pending = [i]
        indices = set()
        while pending:
            current = pending.pop()
            indices.update(triangles[current])
            for neighbor in adjacent[current]:
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    pending.append(neighbor)
        normal = normals[i] / np.linalg.norm(normals[i])
        if normal @ (xyz[i, 0] - center) < 0:
            normal = -normal
        polygons.append(_ordered_face(vertices, sorted(indices), normal))
    return {
        "vertices": vertices.tolist(),
        "faces": triangles,
        "edges": edges,
        "polygon_faces": polygons,
        "volume": float(volume),
        "surface_area": float(np.linalg.norm(normals, axis=1).sum() / 2),
    }


def _periodic_cells(lattice, positions, tolerance=1e-6):
    """Function: Build every atomic Voronoi cell with certified image coverage.

    Args:
        lattice: Nonsingular Cartesian row basis.
        positions: Noncoincident atomic Cartesian coordinates, possibly unwrapped.
        tolerance: Relative facet residual tolerance, capped at 1e-9 of the reduced
            basis scale to avoid reclassifying distinct physical planes.
    Returns:
        tuple: Length scale and per-site vertices, facets, volume, and nearest
            distance in normalized units. If R bounds the lattice cell, all
            atomic cells lie within R. Images farther than 2R cannot cut them.
            A reduced-basis image cloud and a spatial tree cover this exact bound.
    Usage:
        scale, cells = _periodic_cells(lattice, positions)
    """
    from canvas.geometry.analysis.structure_kpath import _lll_basis
    facet_tolerance = max(128 * np.finfo(float).eps, min(tolerance, 1e-9))
    reduced = _lll_basis(lattice)
    scale = float(np.max(np.linalg.norm(reduced, axis=1)))
    basis = reduced / scale
    inverse = np.linalg.inv(basis)
    fractions = (positions / scale @ inverse) % 1.0
    fractions[np.abs(fractions - 1) < 1e-12] = 0
    centers = fractions @ basis
    lattice_cell = ReciprocalLattice._calculate_brillouin_zone(basis)
    radius = float(np.max(np.linalg.norm(lattice_cell["vertices"], axis=1)))
    reach = 2 * radius * (1 + 1e-10)
    bounds = reach * np.linalg.norm(inverse, axis=0)
    limits = np.ceil(bounds + 1).astype(int)
    cloud, origins = [], []
    for shift in itertools.product(*(range(-n, n + 1) for n in limits)):
        shifted = fractions + shift
        mask = np.all((shifted >= -bounds) & (shifted <= 1 + bounds), axis=1)
        if np.any(mask):
            cloud.append(shifted[mask] @ basis)
            origins.extend(np.flatnonzero(mask).tolist())
    cloud = np.vstack(cloud)
    origins = np.asarray(origins)
    tree = cKDTree(cloud)
    cells = []
    for index, center in enumerate(centers):
        hits = np.asarray(tree.query_ball_point(center, reach), dtype=int)
        vectors = cloud[hits] - center
        distances = np.linalg.norm(vectors, axis=1)
        coincident = distances <= 128 * np.finfo(float).eps
        if np.any(coincident & (origins[hits] != index)):
            raise ValueError(
                "Periodic coincident atomic sites have no unique Voronoi partition."
            )
        keep = ~coincident
        vectors, distances, hits = vectors[keep], distances[keep], hits[keep]
        normals = vectors / distances[:, None]
        halfspaces = np.column_stack((normals, -0.5 * distances))
        vertices = HalfspaceIntersection(halfspaces, np.zeros(3)).intersections
        hull = ConvexHull(vertices)
        facets = []
        for normal, distance, vector, hit in zip(normals, distances, vectors, hits):
            residual = vertices @ normal - 0.5 * distance
            indices = np.flatnonzero(
                np.abs(residual) <= facet_tolerance * max(1.0, radius)
            )
            if len(indices) < 3:
                continue
            face = _ordered_face(vertices, indices, normal)
            area = StructureVoronoiAnalysis._compute_3d_polygon_area_vectorized(
                vertices[face]
            )
            if area <= 128 * np.finfo(float).eps:
                continue
            facets.append(
                {
                    "face": face,
                    "area": area,
                    "normal": normal,
                    "distance": 0.5 * float(distance),
                    "vector": vector,
                    "neighbor_index": int(origins[hit]),
                }
            )
        if not facets:
            raise RuntimeError("No finite Voronoi facets were constructed.")
        cells.append(
            {
                "vertices": vertices,
                "facets": facets,
                "volume": float(hull.volume),
                "nearest_distance": float(np.min(distances)),
            }
        )
    expected = abs(float(np.linalg.det(basis)))
    if not np.isclose(
        sum(cell["volume"] for cell in cells), expected, rtol=2e-7, atol=2e-9 * expected
    ):
        raise RuntimeError(
            "Periodic Voronoi cell volumes do not conserve lattice volume."
        )
    return scale, cells


def _structural_type(voronoi_index, facets):
    """Function: Assign conservative local topology labels, distinguishing FCC/HCP.

    Args:
        voronoi_index: Counts of triangular through hexagonal faces.
        facets: Retained facets with neighbor vectors in normalized units.
    Returns:
        str: Local motif label. FCC/HCP require twelve equal-distance neighbors
            and the corresponding common-neighbor graph, not just face counts.
    Usage:
        label = _structural_type(voronoi_index, facets)
    """
    index = tuple(voronoi_index)
    if index == (0, 12, 0, 0):
        vectors = np.array([facet["vector"] for facet in facets])
        lengths = np.linalg.norm(vectors, axis=1)
        if len(vectors) != 12 or np.ptp(lengths) > 1e-5 * np.mean(lengths):
            return "Close-packed-like"
        nearest = float(np.mean(lengths))
        graph = np.isclose(
            np.linalg.norm(vectors[:, None] - vectors[None, :], axis=2),
            nearest,
            rtol=1e-5,
            atol=1e-8 * nearest,
        )
        signatures = Counter()
        for adjacent in graph:
            common = np.flatnonzero(adjacent)
            induced = graph[np.ix_(common, common)]
            signatures[(len(common), tuple(sorted(induced.sum(axis=0))))] += 1
        if signatures == {(4, (1, 1, 1, 1)): 12}:
            return "FCC-like"
        if signatures == {(4, (1, 1, 1, 1)): 6, (4, (0, 1, 1, 2)): 6}:
            return "HCP-like"
        return "Close-packed-like"
    return {
        (0, 6, 0, 0): "Octahedral",
        (0, 0, 12, 0): "Icosahedral",
        (0, 6, 0, 8): "BCC-like",
    }.get(index, "Unclassified")


class StructureWignerSeitz:
    """Compute the lattice Wigner-Seitz cell centered at an original atomic site."""

    def __init__(
        self,
        structure: StructureProtocol,
        center_atom_idx: int = 0,
        use_primitive: bool = False,
        symprec: float = 1e-5,
        tolerance: float = 1e-6,
    ):
        """Function:
            Attach a live lattice-cell analysis to an original atomic center.

        Args:
            structure: Source structure with Cartesian coordinates and row lattice.
            center_atom_idx: Original zero-based atomic center; invalid indices raise
                ValueError.
            use_primitive: Construct a primitive lattice using explicit centering
                transforms when True.
            symprec: Positive symmetry tolerance in angstroms for conventional
                standardization.
            tolerance: Nonnegative Cartesian boundary allowance in angstroms for
                atoms_inside.

        Returns:
            None. Geometry is evaluated lazily and refreshed when source data change.

        Usage:
            analysis = StructureWignerSeitz(structure, center_atom_idx=0)
        """
        self._structure = structure
        self.center_atom_idx = center_atom_idx
        self.use_primitive = use_primitive
        self.symprec = symprec
        self._tolerance = tolerance

    @classmethod
    def get_wigner_seitz(
        cls,
        structure: StructureProtocol,
        center_atom_idx: int = 0,
        use_primitive: bool = False,
        symprec: float = 1e-5,
        **kwargs,
    ) -> Dict[str, Any]:
        """Function:
            Construct and serialize a lattice Wigner-Seitz analysis.

        Args:
            structure: Source periodic structure.
            center_atom_idx: Original zero-based center index.
            use_primitive: Use an explicitly constructed primitive lattice when True.
            symprec: Positive Cartesian symmetry tolerance in angstroms.
            kwargs: Additional constructor parameters, including tolerance.

        Returns:
            dict: Independent JSON-compatible geometry, atom lists, volume, and
                coordinate frame labels.

        Usage:
            data = StructureWignerSeitz.get_wigner_seitz(structure)
        """
        return cls(
            structure=structure,
            center_atom_idx=center_atom_idx,
            use_primitive=use_primitive,
            symprec=symprec,
            **kwargs,
        ).get_visualization_data()

    @property
    def _cell_data(self) -> Dict[str, Any]:
        """Function:
            Refresh cached lattice geometry when source contents or options change.

        Args:
            None.

        Returns:
            dict: Internal center-relative vertices, hull planes, and absolute atoms;
                callers must copy before exposing it.

        Usage:
            volume = self._cell_data["volume"]
        """
        key = _state_key(
            self._structure,
            (self.center_atom_idx, self.use_primitive, self.symprec, self._tolerance),
        )
        if getattr(self, "_ws_cache", (None,))[0] != key:
            self._ws_cache = (key, self._build_cell_data())
        return self._ws_cache[1]

    def _build_cell_data(self):
        """Function:
            Certify the lattice cell and enumerate every periodic atom image inside it.

        Args:
            None.

        Returns:
            dict: Center-relative geometry, absolute atom images, and the original
                atomic center. Fractional vertex bounds guarantee image coverage.

        Usage:
            data = self._build_cell_data()
        """
        lattice, positions, species = _geometry_arrays(self._structure)
        index = self.center_atom_idx
        if (
            isinstance(index, (bool, np.bool_))
            or not isinstance(index, (int, np.integer))
            or not 0 <= index < len(positions)
        ):
            raise ValueError("center_atom_idx must identify an existing atomic site.")
        tolerance = _nonnegative(self._tolerance, "tolerance")
        if not np.isfinite(self.symprec) or self.symprec <= 0:
            raise ValueError("symprec must be finite and positive.")
        if self.use_primitive:
            lattice = _selected_lattice(self._structure, "primitive", self.symprec)
        geometry = ReciprocalLattice._calculate_brillouin_zone(lattice)
        vertices = np.asarray(geometry["vertices"])
        scale = np.max(np.linalg.norm(vertices, axis=1))
        hull = ConvexHull(vertices / scale)
        equations = hull.equations.copy()
        equations[:, 3] *= scale
        center = positions[index]
        inverse = np.linalg.inv(lattice)
        fractional_vertices = vertices @ inverse
        margin = tolerance * np.linalg.norm(inverse, axis=0)
        minimum, maximum = (
            fractional_vertices.min(axis=0),
            fractional_vertices.max(axis=0),
        )
        unique_positions, unique_species = [], []
        seen = set()
        for position, element in zip(positions, species):
            fractional = ((position - center) @ inverse) % 1.0
            lower = np.ceil(minimum - fractional - margin - 1e-12).astype(int)
            upper = np.floor(maximum - fractional + margin + 1e-12).astype(int)
            for shift in itertools.product(
                *(range(a, b + 1) for a, b in zip(lower, upper))
            ):
                relative = (fractional + shift) @ lattice
                if np.all(equations[:, :3] @ relative + equations[:, 3] <= tolerance):
                    key = (element, *np.round(relative / scale, 12))
                    if key not in seen:
                        seen.add(key)
                        unique_positions.append((relative + center).tolist())
                        unique_species.append(element)
        return {
            "center_position": center.tolist(),
            "center_atom_idx": int(index),
            "vertices": vertices.tolist(),
            "faces": geometry["faces"],
            "atoms_inside": {"positions": unique_positions, "species": unique_species},
            "volume": float(hull.volume * scale**3),
            "hull_equations": equations.tolist(),
            "vertices_frame": "center_relative",
            "atoms_frame": "cartesian",
        }

    def is_strictly_inside(
        self, point: Union[List[float], np.ndarray], strict_tolerance: float = 1e-4
    ) -> bool:
        """Function:
            Test a world-coordinate point against every outward cell plane.

        Args:
            point: Finite Cartesian triple in angstroms.
            strict_tolerance: Nonnegative inward distance from every plane in angstroms;
                boundary points are excluded.

        Returns:
            bool: True only when the point lies strictly inside all plane inequalities.

        Usage:
            inside = analysis.is_strictly_inside([0.1, 0.2, 0.3])
        """
        tolerance = _nonnegative(strict_tolerance, "strict_tolerance")
        coordinates = np.asarray(point, dtype=float)
        if coordinates.shape != (3,) or not np.all(np.isfinite(coordinates)):
            raise ValueError("point must be a finite Cartesian triple.")
        data = self._cell_data
        relative = coordinates - data["center_position"]
        equations = np.asarray(data["hull_equations"])
        return bool(np.all(equations[:, :3] @ relative + equations[:, 3] < -tolerance))

    @property
    def cell_vertices(self) -> List[List[float]]:
        """Function:
            Copy the lattice-cell vertices relative to the selected center.

        Args:
            None.

        Returns:
            list[list[float]]: Relative Cartesian vertices in angstroms.

        Usage:
            relative_vertices = analysis.cell_vertices
        """
        return copy.deepcopy(self._cell_data["vertices"])

    @property
    def cell_faces(self) -> List[List[int]]:
        """Function:
            Copy outward ordered polygon faces of the lattice cell.

        Args:
            None.

        Returns:
            list[list[int]]: Local indices into cell_vertices.

        Usage:
            faces = analysis.cell_faces
        """
        return copy.deepcopy(self._cell_data["faces"])

    @property
    def atoms_inside(self) -> Dict[str, Any]:
        """Function:
            Copy chemical labels and absolute coordinates of included periodic images.

        Args:
            None.

        Returns:
            dict: positions in Cartesian angstroms and matching species labels. Boundary
                images may appear on opposite faces.

        Usage:
            atoms = analysis.atoms_inside
        """
        return copy.deepcopy(self._cell_data["atoms_inside"])

    @property
    def volume(self) -> float:
        """Function:
            Measure the lattice Wigner-Seitz volume.

        Args:
            None.

        Returns:
            float: Positive volume in cubic angstroms.

        Usage:
            volume = analysis.volume
        """
        return self._cell_data["volume"]

    def get_visualization_data(self) -> Dict[str, Any]:
        """Function:
            Serialize lattice geometry without exposing mutable internal caches.

        Args:
            None.

        Returns:
            dict: Deep copy with center-relative vertices and absolute atomic positions.

        Usage:
            data = analysis.get_visualization_data()
        """
        return copy.deepcopy(self._cell_data)

    def __call__(self) -> Dict[str, Any]:
        """Function:
            Return an independent lattice Wigner-Seitz visualization report.

        Args:
            None.

        Returns:
            dict: Same schema as get_visualization_data().

        Usage:
            data = analysis()
        """
        return self.get_visualization_data()


class StructureVoronoiAnalysis:
    """Analyze unweighted three-dimensional periodic atomic Voronoi cells."""

    def __init__(
        self,
        structure: StructureProtocol,
        area_cutoff_fraction: float = 0.01,
        clip_to_box: bool = True,
        atom_indices: Optional[List[int]] = None,
        tolerance: float = 1e-6,
    ):
        """Function:
            Configure a live, unweighted three-dimensional periodic site analysis.

        Args:
            structure: Source geometry with Cartesian coordinates and row lattice.
            area_cutoff_fraction: Retain facets whose fraction of total raw area is at
                least this value in [0, 1].
            clip_to_box: Clip every intersecting periodic polyhedron to fractional [0,
                1]^3 when True; bonds retain complete neighbor segments.
            atom_indices: Optional original integer site indices; duplicates are
                removed, invalid entries rejected. None uses a nonempty selection or all
                sites.
            tolerance: Nonnegative relative facet residual allowance, capped at 1e-9 of
                the reduced basis scale for numerical plane classification.

        Returns:
            None. Results are computed lazily and refreshed on geometry, selection, or
                option changes.

        Usage:
            analysis = StructureVoronoiAnalysis(structure, atom_indices=[0])
        """
        self._structure = structure
        self.area_cutoff_fraction = area_cutoff_fraction
        self.clip_to_box = clip_to_box
        self.atom_indices = atom_indices
        self._tolerance = tolerance

    @classmethod
    def analyze_structure(
        cls,
        structure: StructureProtocol,
        area_cutoff_fraction: float = 0.01,
        clip_to_box: bool = True,
        atom_indices: Optional[List[int]] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """Function:
            Compute a standalone periodic Voronoi report through the factory API.

        Args:
            structure: Source periodic geometry.
            area_cutoff_fraction: Relative facet-area threshold between zero and one.
            clip_to_box: Clip periodic polyhedra to the input cell when True.
            atom_indices: Optional original site indices; None follows selection.
            kwargs: Additional constructor options, including relative tolerance.

        Returns:
            dict: Independent summary, polyhedra, periodic bonds, and bond measurements.

        Usage:
            report = StructureVoronoiAnalysis.analyze_structure(structure)
        """
        return cls(
            structure=structure,
            area_cutoff_fraction=area_cutoff_fraction,
            clip_to_box=clip_to_box,
            atom_indices=atom_indices,
            **kwargs,
        ).get_analysis_report()

    @staticmethod
    def _compute_3d_polygon_area_vectorized(vertices: np.ndarray) -> float:
        """Function:
            Compute oriented-vector area of an ordered simple planar polygon.

        Args:
            vertices: Finite N by 3 Cartesian vertices in boundary order. Convex and
                concave simple polygons are supported; nonplanar input raises
                ValueError.

        Returns:
            float: Nonnegative area in squared coordinate units; fewer than three
                vertices give zero.

        Usage:
            area =
                StructureVoronoiAnalysis._compute_3d_polygon_area_vectorized(vertices)
        """
        vertices = np.asarray(vertices, dtype=float)
        if (
            vertices.ndim != 2
            or vertices.shape[1] != 3
            or not np.all(np.isfinite(vertices))
        ):
            raise ValueError("Polygon vertices must have finite shape (N, 3).")
        if len(vertices) < 3:
            return 0.0
        relative = vertices - vertices.mean(axis=0)
        area_vector = np.sum(np.cross(relative, np.roll(relative, -1, axis=0)), axis=0)
        area = float(0.5 * np.linalg.norm(area_vector))
        if area:
            normal = area_vector / (2 * area)
            length = np.max(np.linalg.norm(relative, axis=1))
            if np.max(np.abs(relative @ normal)) > 1e-9 * length:
                raise ValueError("Polygon vertices must be coplanar and ordered.")
        return area

    @staticmethod
    def _extract_clean_polyhedron_edges_vectorized(
        hull: ConvexHull, angle_threshold_deg: float = 1.0
    ) -> List[List[int]]:
        """Function:
            Remove coplanar triangulation diagonals while preserving physical edges.

        Args:
            hull: Three-dimensional scipy.spatial.ConvexHull.
            angle_threshold_deg: Nonnegative upper bound on the coplanarity threshold.
                Internally capped at 1e-10 radians to retain shallow physical edges.

        Returns:
            list[list[int]]: Unique undirected vertex pairs in hull.points indexing.

        Usage:
            edges =
            analysis = StructureVoronoiAnalysis
            edges = analysis._extract_clean_polyhedron_edges_vectorized(hull)
        """
        threshold = _nonnegative(angle_threshold_deg, "angle_threshold_deg")
        # Preserve shallow physical edges; this is a coplanarity tolerance only.
        numerical_angle = min(np.deg2rad(threshold), 1e-10)
        adjacent = {}
        for face_index, simplex in enumerate(hull.simplices):
            for index in range(3):
                edge = tuple(
                    sorted((int(simplex[index]), int(simplex[(index + 1) % 3])))
                )
                adjacent.setdefault(edge, []).append(face_index)
        edges = []
        for edge, faces in adjacent.items():
            if (
                len(faces) != 2
                or np.linalg.norm(
                    hull.equations[faces[0], :3] - hull.equations[faces[1], :3]
                )
                > numerical_angle
            ):
                edges.append(list(edge))
        return sorted(edges)

    @staticmethod
    def _indexed_hull(hull, vertices):
        """Copy only actual hull vertices and remap triangles and physical edges."""
        ids = {int(site): i for i, site in enumerate(hull.vertices)}
        faces = [[ids[int(site)] for site in face] for face in hull.simplices]
        edges = [
            sorted(ids[site] for site in edge)
            for edge in StructureVoronoiAnalysis._extract_clean_polyhedron_edges_vectorized(hull)
        ]
        return vertices[hull.vertices], faces, sorted(edges)

    @staticmethod
    def coordination_hull(neighbor_positions):
        """Return the convex coordination hull in Cartesian Å, or None if planar.

        The mesh includes triangle and polygon indices, volume in Å³, and
        surface area in Å². Interior neighboring sites are excluded from its vertices.
        """
        points = np.asarray(neighbor_positions, dtype=float)
        if len(points) < 4:
            return None
        try:
            hull = ConvexHull(points - points.mean(axis=0))
        except QhullError:
            return None
        vertices, faces, edges = StructureVoronoiAnalysis._indexed_hull(hull, points)
        return _solid_mesh(vertices, faces, edges, hull.volume)

    @staticmethod
    def _clip_polyhedron_to_unit_cell(
        abs_verts: np.ndarray, shifted_center: np.ndarray, lattice: np.ndarray
    ) -> Optional[Tuple[np.ndarray, List[List[int]], List[List[int]], float]]:
        """Function:
            Intersect a convex polyhedron with the fractional input-cell box.

        Args:
            abs_verts: Finite absolute Cartesian vertices of a convex polyhedron.
            shifted_center: Finite Cartesian reference point for numerical scaling; it
                need not lie inside the clipped intersection.
            lattice: Finite nonsingular row basis defining the clipping box.

        Returns:
            tuple or None: Absolute vertices, triangular faces, physical edges, and
                volume. None denotes an empty or numerically zero-volume intersection. A
                Chebyshev-center linear program supplies a strictly feasible interior.

        Usage:
            result = StructureVoronoiAnalysis._clip_polyhedron_to_unit_cell(vertices,
                center, lattice)
        """
        lattice = _validated_lattice(lattice)
        vertices = np.asarray(abs_verts, dtype=float)
        center = np.asarray(shifted_center, dtype=float)
        if (
            vertices.ndim != 2
            or vertices.shape[1] != 3
            or not np.all(np.isfinite(vertices))
        ):
            raise ValueError("Polyhedron vertices must have finite shape (N, 3).")
        if center.shape != (3,) or not np.all(np.isfinite(center)):
            raise ValueError("shifted_center must be a finite Cartesian triple.")
        if len(vertices) < 4:
            return None
        scale = float(np.max(np.linalg.norm(vertices - center, axis=1)))
        if scale == 0:
            return None
        normalized = (vertices - center) / scale
        hull = ConvexHull(normalized)
        inverse = np.linalg.inv(lattice)
        center_fractional = center @ inverse
        planes = [*hull.equations]
        for axis in range(3):
            normal = scale * inverse[:, axis]
            planes.extend(
                (
                    np.r_[-normal, -center_fractional[axis]],
                    np.r_[normal, center_fractional[axis] - 1],
                )
            )
        halfspaces = np.asarray(planes)
        halfspaces /= np.linalg.norm(halfspaces[:, :3], axis=1)[:, None]
        solution = linprog(
            [0, 0, 0, -1],
            A_ub=np.column_stack((halfspaces[:, :3], np.ones(len(halfspaces)))),
            b_ub=-halfspaces[:, 3],
            bounds=[(None, None)] * 3 + [(0, None)],
            method="highs",
            options={
                "primal_feasibility_tolerance": 1e-9,
                "dual_feasibility_tolerance": 1e-9,
            },
        )
        if solution.status == 2:
            return None
        if not solution.success:
            raise RuntimeError(
                f"Voronoi clipping interior search failed: {solution.message}"
            )
        if solution.x[3] <= 128 * np.finfo(float).eps:
            return None
        interior = solution.x[:3]
        if np.any(halfspaces[:, :3] @ interior + halfspaces[:, 3] >= 0):
            raise RuntimeError(
                "Clipping failed to obtain a strictly feasible interior."
            )
        clipped = HalfspaceIntersection(halfspaces, interior).intersections
        clipped_hull = ConvexHull(clipped)
        vertices, faces, edges = StructureVoronoiAnalysis._indexed_hull(
            clipped_hull, clipped * scale + center
        )
        return vertices, faces, edges, float(clipped_hull.volume * scale**3)

    @property
    def _full_tessellation_data(self) -> Dict[str, Any]:
        """Function:
            Refresh the cached periodic report using exact source-content keys.

        Args:
            None.

        Returns:
            dict: Private report data; public accessors return independent copies.

        Usage:
            summary = self._full_tessellation_data["summary"]
        """
        key = _state_key(
            self._structure,
            (
                self.area_cutoff_fraction,
                self.clip_to_box,
                self.atom_indices,
                self._tolerance,
            ),
        )
        if getattr(self, "_analysis_cache", (None,))[0] != key:
            self._analysis_cache = (key, self._build_tessellation())
        return self._analysis_cache[1]

    def _build_tessellation(self):
        """Function:
            Build certified atomic cells, periodic clips, and local descriptors.

        Args:
            None.

        Returns:
            dict: Selected polyhedra and coordination data, with physical packing and
                Voronoi volume fractions reported separately. Volume conservation is
                checked before returning.

        Usage:
            data = self._build_tessellation()
        """
        lattice, positions, species = _geometry_arrays(self._structure)
        tolerance = _nonnegative(self._tolerance, "tolerance")
        cutoff = _nonnegative(self.area_cutoff_fraction, "area_cutoff_fraction")
        if cutoff > 1:
            raise ValueError("area_cutoff_fraction must lie between zero and one.")
        count = len(positions)
        if self.atom_indices is None:
            mask = np.asarray(
                getattr(self._structure, "selected_atoms", np.zeros(count)), dtype=bool
            )
            if mask.shape != (count,):
                raise ValueError("selected_atoms must be a one-dimensional site mask.")
            targets = (
                np.flatnonzero(mask).tolist() if np.any(mask) else list(range(count))
            )
        else:
            targets = []
            for index in self.atom_indices:
                if (
                    isinstance(index, (bool, np.bool_))
                    or not isinstance(index, (int, np.integer))
                    or not 0 <= index < count
                ):
                    raise ValueError(
                        "atom_indices must contain valid integer site indices."
                    )
                if index not in targets:
                    targets.append(int(index))
        scale, cells = _periodic_cells(lattice, positions, tolerance)
        inverse = np.linalg.inv(lattice)
        home_positions = ((positions @ inverse) % 1.0) @ lattice
        volume = abs(float(np.linalg.det(lattice)))
        polyhedra, bonds, details = [], [], []
        seen_bonds = set()
        coordination = []
        for index in targets:
            cell = cells[index]
            vertices = cell["vertices"] * scale
            raw_facets = cell["facets"]
            surface = sum(facet["area"] for facet in raw_facets)
            facets = [
                facet for facet in raw_facets if facet["area"] / surface >= cutoff
            ]
            coordination.append(len(facets))
            extended = Counter(str(len(facet["face"])) for facet in facets)
            voronoi_index = [extended.get(str(n), 0) for n in range(3, 7)]
            center = home_positions[index]
            for facet in facets:
                neighbor = center + scale * facet["vector"]
                pair = sorted((center.tolist(), neighbor.tolist()))
                key = tuple(np.round(np.asarray(pair).ravel() / scale, 12))
                if key not in seen_bonds:
                    seen_bonds.add(key)
                    bonds.append(pair)
                    details.append(
                        {
                            "positions": pair,
                            "shared_facet_area": facet["area"] * scale**2,
                            "bond_length": float(np.linalg.norm(neighbor - center)),
                        }
                    )
            intrinsic_volume = cell["volume"] * scale**3
            total_area = surface * scale**2
            template = {
                "atom_index": index,
                "element": species[index],
                "coordination_number": len(facets),
                "voronoi_index": voronoi_index,
                "extended_voronoi_index": dict(extended),
                "structural_type": _structural_type(voronoi_index, facets),
                "intrinsic_volume": intrinsic_volume,
                "total_surface_area": total_area,
                "sphericity": float(
                    np.pi ** (1 / 3) * (6 * cell["volume"]) ** (2 / 3) / surface
                ),
                "r_in": min(facet["distance"] for facet in raw_facets) * scale,
                "r_out": float(np.max(np.linalg.norm(vertices, axis=1))),
                "neighbor_elements": [
                    species[facet["neighbor_index"]] for facet in facets
                ],
                "neighbor_atom_indices": [facet["neighbor_index"] for facet in facets],
                "facet_normals": [facet["normal"].tolist() for facet in facets],
            }
            if self.clip_to_box:
                fractional = (vertices + center) @ inverse
                lower = np.ceil(-fractional.max(axis=0) - 1e-10).astype(int)
                upper = np.floor(1 - fractional.min(axis=0) + 1e-10).astype(int)
                shifts = itertools.product(
                    *(range(a, b + 1) for a, b in zip(lower, upper))
                )
            else:
                shifts = [(0, 0, 0)]
            for shift in shifts:
                shifted_center = center + np.asarray(shift) @ lattice
                absolute = vertices + shifted_center
                if self.clip_to_box:
                    result = self._clip_polyhedron_to_unit_cell(
                        absolute, shifted_center, lattice
                    )
                    if result is None:
                        continue
                    mesh_vertices, faces, edges, clipped_volume = result
                else:
                    hull = ConvexHull(absolute / scale)
                    mesh_vertices, faces = absolute, hull.simplices.tolist()
                    edges = self._extract_clean_polyhedron_edges_vectorized(hull)
                    clipped_volume = intrinsic_volume
                record = copy.deepcopy(template)
                record.update(
                    {
                        "shift": list(map(int, shift)),
                        "clipped_volume": clipped_volume,
                        "neighbor_cart_positions": [
                            (shifted_center + scale * facet["vector"]).tolist()
                            for facet in facets
                        ],
                        "mesh": _solid_mesh(mesh_vertices, faces, edges, clipped_volume),
                    }
                )
                polyhedra.append(record)
        selected_volume = sum(cells[index]["volume"] for index in targets) * scale**3
        if self.clip_to_box and not np.isclose(
            sum(polyhedron["clipped_volume"] for polyhedron in polyhedra),
            selected_volume,
            rtol=2e-7,
            atol=2e-9 * volume,
        ):
            raise RuntimeError(
                "Clipped periodic cells do not conserve selected volume."
            )
        radii = np.array([cell["nearest_distance"] / 2 for cell in cells])
        packing = float(4 * np.pi / 3 * np.sum(radii**3) / (volume / scale**3))
        distribution = Counter(coordination)
        return {
            "summary": {
                "total_atoms": count,
                "selected_atoms_count": len(targets),
                "total_rendered_cells": len(polyhedra),
                "min_coordination": min(coordination, default=0),
                "max_coordination": max(coordination, default=0),
                "mean_coordination": float(np.mean(coordination))
                if coordination
                else 0.0,
                "coordination_distribution": {
                    str(k): v for k, v in sorted(distribution.items())
                },
                "atomic_packing_fraction": packing,
                "voronoi_volume_fraction": selected_volume / volume,
                "packing_radius_model": "half_nearest_periodic_neighbor_distance",
            },
            "polyhedra": polyhedra,
            "coordination_bonds": bonds,
            "bond_details": details,
        }

    @property
    def summary(self) -> Dict[str, Any]:
        """Function:
            Copy global and selected-site periodic geometry metrics.

        Args:
            None.

        Returns:
            dict: Coordination statistics, selected Voronoi volume fraction, and
                whole-structure packing fraction for spheres of half nearest-neighbor
                distance. The radius model is explicitly named.

        Usage:
            metrics = analysis.summary
        """
        return copy.deepcopy(self._full_tessellation_data["summary"])

    @property
    def polyhedra(self) -> List[Dict[str, Any]]:
        """Function:
            Copy selected Voronoi polyhedra and their periodic visualization meshes.

        Args:
            None.

        Returns:
            list[dict]: Absolute meshes, original atom indices, periodic shifts,
                filtered neighbor data, and unfiltered geometric radii, area, and
                volume.

        Usage:
            polyhedra = analysis.polyhedra
        """
        return copy.deepcopy(self._full_tessellation_data["polyhedra"])

    @property
    def coordination_bonds(self) -> List[List[List[float]]]:
        """Function:
            Copy complete retained periodic neighbor segments of selected home sites.

        Args:
            None.

        Returns:
            list: Absolute Cartesian endpoint pairs in angstroms, including neighbors
                outside the clipping box. Undirected identical segments appear once.

        Usage:
            segments = analysis.coordination_bonds
        """
        return copy.deepcopy(self._full_tessellation_data["coordination_bonds"])

    def get_analysis_report(self) -> Dict[str, Any]:
        """Function:
            Return an independent JSON-compatible periodic analysis report.

        Args:
            None.

        Returns:
            dict: status, action, summary, polyhedra, coordination_bonds, and
                bond_details. Geometric failures raise instead of returning false
                success.

        Usage:
            report = analysis.get_analysis_report()
        """
        data = copy.deepcopy(self._full_tessellation_data)
        return {"status": "success", "action": "voronoi_analysis", **data}

    def __call__(self) -> Dict[str, Any]:
        """Function:
            Return the same independent report as get_analysis_report().

        Args:
            None.

        Returns:
            dict: Full periodic Voronoi analysis report.

        Usage:
            report = analysis()
        """
        return self.get_analysis_report()


def _add_lattice_box_trace(fig: go.Figure, structure: Any) -> None:
    """Function:
        Draw the twelve input-cell edges as a Cartesian wireframe.

    Args:
        fig: Plotly figure receiving the trace.
        structure: Object exposing lattice_vectors, or None to skip drawing.

    Returns:
        None. Append a line trace to fig.

    Usage:
        _add_lattice_box_trace(fig, structure)
    """
    from tools.atomkit.voronoi_plotter import _add_lattice_box_trace

    return _add_lattice_box_trace(fig=fig, structure=structure)


def _add_atom_markers_trace(fig: go.Figure, structure: Any) -> None:
    """Function:
        Draw periodically wrapped chemical sites and boundary images.

    Args:
        fig: Plotly figure receiving atom markers.
        structure: Geometry exposing row lattice, Cartesian sites, and chemical labels.

    Returns:
        None. Append element-colored atom traces without opening a browser.

    Usage:
        _add_atom_markers_trace(fig, structure)
    """
    from tools.atomkit.voronoi_plotter import _add_atom_markers_trace

    return _add_atom_markers_trace(fig=fig, structure=structure)
