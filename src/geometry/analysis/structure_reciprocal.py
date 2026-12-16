"""Compute reciprocal coordinates and certified first Brillouin zones.

Lattice vectors are rows. Reciprocal vectors include 2*pi and have inverse
angstrom units. Primitive cells use explicit crystallographic basis transforms;
no spglib primitive-cell search or reduction routine is called.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Tuple

import numpy as np

if TYPE_CHECKING:
    from canvas.geometry.structures.model import Structure


def _validated_lattice(lattice):
    """Function: Validate a finite, nonsingular three-dimensional row basis.

    Args:
        lattice: Array-like row lattice in consistent Cartesian units.
    Returns:
        ndarray: Independent floating-point copy of the supplied basis.
    Usage:
        basis = _validated_lattice(structure.lattice_vectors)
    """
    basis = np.array(lattice, dtype=float, copy=True)
    if basis.shape != (3, 3) or not np.all(np.isfinite(basis)):
        raise ValueError("The lattice must be a finite 3 by 3 row matrix.")
    lengths = np.linalg.norm(basis, axis=1)
    if np.any(lengths == 0) or abs(np.linalg.det(basis / lengths[:, None])) < (
        32 * np.finfo(float).eps
    ):
        raise ValueError("The lattice must be nonsingular.")
    return basis


def _kpath_class():
    """Function: Load the existing crystallographic geometry implementation.

    Args:
        None.
    Returns:
        type: KPath class, supporting package and direct imports.
    Usage:
        context = _kpath_class()(structure, dimension=3)
    """
    from canvas.geometry.analysis.structure_kpath import KPath
    return KPath


def _structure_copy(structure):
    """Function: Convert a structure protocol into an independent core structure.

    Args:
        structure: Object exposing Cartesian coordinates and row lattice vectors.
    Returns:
        Structure: Copy retaining chemical species and indexed properties.
    Usage:
        source = _structure_copy(structure)
    """
    from canvas.geometry.structures.model import Structure
    species = None
    for name in ("atomic_species", "species", "elements"):
        value = getattr(structure, name, None)
        if value is not None and len(value):
            species = list(value)
            break
    if species is None:
        raise ValueError("Chemical species are required for cell standardization.")
    return Structure(
        lattice=_validated_lattice(structure.lattice_vectors),
        species=species,
        coords=np.array(structure.cart_coords, dtype=float, copy=True),
        coords_are_cartesian=True,
        site_properties=getattr(structure, "site_properties", None),
    )


def _selected_lattice(structure, cell_type, symprec=1e-5):
    """Function: Select a cell basis in the original Cartesian frame.

    Args:
        structure: Source geometry with chemical species.
        cell_type: One of current, conventional, or primitive.
        symprec: Positive Cartesian symmetry tolerance in angstroms.
    Returns:
        ndarray: Real-space row basis. Primitive construction uses explicit
            rational centering transforms on a standardized conventional cell.
    Usage:
        primitive = _selected_lattice(structure, "primitive")
    """
    mode = str(cell_type).lower()
    if mode == "current":
        return _validated_lattice(structure.lattice_vectors)
    if mode not in {"primitive", "conventional"}:
        raise ValueError(f"Invalid cell_type '{cell_type}'.")
    if not np.isfinite(symprec) or symprec <= 0:
        raise ValueError("symprec must be finite and positive.")
    path_class = _kpath_class()
    context = path_class.__new__(path_class)
    context._initial_structure = _structure_copy(structure)
    context._structure_class = type(context._initial_structure)
    context.symprec = symprec
    conventional, symbol, _ = context._standardize_conventional()
    context.conventional_structure = conventional
    if mode == "primitive":
        context._get_primitive_from_conventional(symbol)
        selected = context.primitive_structure
    else:
        selected = conventional
    return _validated_lattice(selected.lattice_vectors @ context._cartesian_rotation)


class ReciprocalLattice:
    """Represent a live reciprocal basis and paths in the input cell's frame."""

    def __init__(self, structure: "Structure"):
        """Function: Attach a reciprocal view to a mutable real-space structure.

        Args:
            structure: Source structure with row lattice vectors.
        Returns:
            None.
        Usage:
            reciprocal = ReciprocalLattice(structure)
        """
        self._structure = structure

    @property
    def vectors(self) -> np.ndarray:
        """Function: Evaluate the current reciprocal row vectors including 2*pi.

        Args:
            None.
        Returns:
            ndarray: Independent 3 by 3 basis in inverse angstroms.
        Usage:
            reciprocal_basis = structure.reciprocal.vectors
        """
        lattice = _validated_lattice(self._structure.lattice_vectors)
        return 2 * np.pi * np.linalg.inv(lattice).T

    @property
    def volume(self) -> float:
        """Function: Measure the reciprocal primitive parallelepiped volume.

        Args:
            None.
        Returns:
            float: Positive volume in inverse cubic angstroms.
        Usage:
            reciprocal_volume = structure.reciprocal.volume
        """
        return abs(np.linalg.det(self.vectors))

    def parameters(self) -> Dict[str, float]:
        """Function: Calculate reciprocal lengths and inter-vector angles.

        Args:
            None.
        Returns:
            dict: a_star, b_star, c_star and angles in degrees.
        Usage:
            parameters = structure.reciprocal.parameters()
        """
        vectors = self.vectors
        lengths = np.linalg.norm(vectors, axis=1)
        parameters = dict(zip(("a_star", "b_star", "c_star"), map(float, lengths)))
        for key, (first, second) in zip(
            ("alpha_star", "beta_star", "gamma_star"), ((1, 2), (0, 2), (0, 1))
        ):
            cosine = (
                vectors[first] @ vectors[second] / (lengths[first] * lengths[second])
            )
            parameters[key] = float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))
        return parameters

    @staticmethod
    def _coordinates(values):
        """Function: Validate one reciprocal coordinate or a batch of triples.

        Args:
            values: Finite array-like object of shape (3,) or (N, 3).
        Returns:
            ndarray: Floating-point coordinates with the original dimensionality.
        Usage:
            values = ReciprocalLattice._coordinates([[0, 0, 0]])
        """
        coordinates = np.asarray(values, dtype=float)
        if (
            coordinates.ndim not in (1, 2)
            or coordinates.shape[-1] != 3
            or not np.all(np.isfinite(coordinates))
        ):
            raise ValueError("Coordinates must have finite shape (3,) or (N, 3).")
        return coordinates

    def cart_to_frac(self, cart_coords: np.ndarray) -> np.ndarray:
        """Function: Convert inverse-angstrom Cartesian coordinates to fractions.

        Args:
            cart_coords: One Cartesian triple or an N by 3 array.
        Returns:
            ndarray: Fractional coordinates preserving input dimensionality.
        Usage:
            fractional = structure.reciprocal.cart_to_frac([0, 0, 0])
        """
        coordinates = self._coordinates(cart_coords)
        lattice = _validated_lattice(self._structure.lattice_vectors)
        return np.dot(coordinates, lattice.T / (2 * np.pi))

    def frac_to_cart(self, frac_coords: np.ndarray) -> np.ndarray:
        """Function: Convert reciprocal fractions to Cartesian coordinates.

        Args:
            frac_coords: One fractional triple or an N by 3 array.
        Returns:
            ndarray: Cartesian inverse-angstrom coordinates with the same shape.
        Usage:
            cartesian = structure.reciprocal.frac_to_cart([0.5, 0, 0])
        """
        return np.dot(self._coordinates(frac_coords), self.vectors)

    def get_high_symmetry_kpoints(self) -> Dict[str, np.ndarray]:
        """Function: Express crystallographic special points in the current basis.

        Args:
            None.
        Returns:
            dict: Labels and reciprocal fractions in the input cell, obtained from
                the existing three-dimensional KPath convention. Supercell values
                are not folded, preserving each special point's Cartesian vector.
        Usage:
            points = structure.reciprocal.get_high_symmetry_kpoints()
        """
        source = _structure_copy(self._structure)
        context = _kpath_class()(source, dimension=3)
        primitive_basis = (
            2 * np.pi * np.linalg.inv(context.primitive_structure.lattice_vectors).T
        )
        transform = (
            primitive_basis
            @ context._cartesian_rotation
            @ source.lattice_vectors.T
            / (2 * np.pi)
        )
        return {
            label: np.asarray(position, dtype=float) @ transform
            for label, position in context.points.items()
        }

    def get_kpoint_path(
        self, path_spec: List[List[str]], n_points: int
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, List[int]]]:
        """Function: Sample labeled segments without bridging disconnected paths.

        Args:
            path_spec: Sequence of start/end label pairs.
            n_points: Integer sample count per segment, including both endpoints;
                must be at least two. Connected endpoints are shared once.
        Returns:
            tuple: Fractional points, cumulative Cartesian arclength excluding
                discontinuities, and all endpoint indices for each label.
        Usage:
            points, distances, labels = reciprocal.get_kpoint_path(
                [["GAMMA", "X"], ["X", "M"]], 20)
        """
        if (
            isinstance(n_points, (bool, np.bool_))
            or not isinstance(n_points, (int, np.integer))
            or n_points < 2
        ):
            raise ValueError("n_points must be an integer of at least two.")
        if not path_spec:
            return np.empty((0, 3)), np.empty(0), {}
        nodes = self.get_high_symmetry_kpoints()
        points, distances, labels = [], [], {}
        length = 0.0
        for segment in path_spec:
            if len(segment) != 2:
                raise ValueError("Every path segment must contain two labels.")
            start_label, end_label = segment
            start = self._coordinates(nodes[start_label])
            end = self._coordinates(nodes[end_label])
            connected = bool(points) and np.array_equal(start, points[-1])
            start_index = len(points) - 1 if connected else len(points)
            samples = np.linspace(start, end, n_points)
            step = float(np.linalg.norm(self.frac_to_cart(end - start))) / (
                n_points - 1
            )
            for index in range(int(connected), n_points):
                points.append(samples[index])
                distances.append(length + index * step)
            length += (n_points - 1) * step
            for label, index in (
                (start_label, start_index),
                (end_label, len(points) - 1),
            ):
                entries = labels.setdefault(label, [])
                if index not in entries:
                    entries.append(index)
        return np.asarray(points), np.asarray(distances), labels

    def get_brillouin_zone_geometry(self, cell_type: str = "current") -> Dict:
        """Function: Construct a certified first Brillouin zone for a selected cell.

        Args:
            cell_type: Current, conventional, or explicitly constructed primitive.
        Returns:
            dict: Only origin-cell vertices and outward ordered polygon faces.
        Usage:
            geometry = structure.reciprocal.get_brillouin_zone_geometry()
        """
        lattice = _selected_lattice(self._structure, cell_type)
        return self._calculate_brillouin_zone(2 * np.pi * np.linalg.inv(lattice).T)

    def get_brillouin_zone_vertices_and_faces(
        self, cell_type: str = "current"
    ) -> Tuple[np.ndarray, List[List[int]]]:
        """Function: Return first-zone geometry as a vertex/face pair.

        Args:
            cell_type: Current, conventional, or primitive cell basis.
        Returns:
            tuple: Cartesian vertex array and ordered polygon index lists.
        Usage:
            vertices, faces = reciprocal.get_brillouin_zone_vertices_and_faces()
        """
        geometry = self.get_brillouin_zone_geometry(cell_type)
        return np.asarray(geometry["vertices"]), geometry["faces"]

    def get_brillouin_zone_for_visualization(
        self, cell_type: str = "current"
    ) -> Dict[str, Any]:
        """Function: Bundle first-zone geometry with its reciprocal basis axes.

        Args:
            cell_type: Current, conventional, or primitive cell basis.
        Returns:
            dict: Vertices, polygon faces, axes, and axis_labels in one frame.
        Usage:
            data = reciprocal.get_brillouin_zone_for_visualization("primitive")
        """
        lattice = _selected_lattice(self._structure, cell_type)
        axes = 2 * np.pi * np.linalg.inv(lattice).T
        geometry = self._calculate_brillouin_zone(axes)
        return {
            "vertices": np.asarray(geometry["vertices"]),
            "faces": geometry["faces"],
            "axes": axes,
            "axis_labels": ["a*", "b*", "c*"],
        }

    @staticmethod
    def _calculate_brillouin_zone(reciprocal_vectors: np.ndarray) -> Dict:
        """Function: Intersect lattice bisectors with a closest-vector certificate.

        Args:
            reciprocal_vectors: Finite nonsingular reciprocal row basis.
        Returns:
            dict: Bounded origin-cell vertices and outward ordered polygon faces.
                Integer basis reduction preserves the supplied Cartesian frame.
        Usage:
            geometry = ReciprocalLattice._calculate_brillouin_zone(np.eye(3))
        """
        basis = _validated_lattice(reciprocal_vectors)
        vertices, faces = _kpath_class()._compute_wigner_seitz_cell(basis)
        return {"vertices": vertices, "faces": faces}
