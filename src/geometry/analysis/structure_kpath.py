"""Construct crystallographic band paths and reciprocal-space geometry.

Real-space lattice vectors are rows in angstroms. Reciprocal row vectors include
2*pi, and k_cart = k_frac @ reciprocal_lattice. Primitive cells are constructed
explicitly with rational basis transformations; spglib is used only to identify
symmetry and standardize conventional cells. No spglib primitive-cell search or
basis-reduction routine is called.
"""

from __future__ import annotations

import argparse
import io
import itertools
import json
import math
import os  # noqa: F401 - retain the existing module attribute
import warnings  # noqa: F401 - retain the existing module attribute
import zipfile
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import numpy as np
from .structure_symmetry import _symmetry_dataset

# Use TYPE_CHECKING to avoid runtime circular imports
if TYPE_CHECKING:
    from canvas.geometry.structures.model import Structure


def _structure_arrays(structure):
    """Function: Extract and validate row lattice and fractional positions.

    Args:
        structure (Structure | dict): Structure or fractional-coordinate payload.
    Returns:
        tuple: Finite lattice, chemical symbols, and fractional coordinates.
    Usage:
        lattice, species, positions = _structure_arrays(structure)
    """

    def field(names):
        """Function: Select the first non-None field without array truth tests.

        Args:
            names (tuple[str]): Ordered aliases to inspect.
        Returns:
            Any: First available field, with callables evaluated.
        Usage:
            lattice = field(("lattice_vectors", "lattice"))
        """
        for name in names:
            value = (
                structure.get(name)
                if isinstance(structure, dict)
                else getattr(structure, name, None)
            )
            if value is not None:
                return value() if callable(value) else value
        return None

    lattice = np.asarray(field(("lattice_vectors", "lattice")), dtype=float)
    positions = np.asarray(
        field(("fractional_positions", "frac_coords", "coords")), dtype=float
    )
    species = field(("atomic_species", "species"))
    if lattice.shape != (3, 3) or not np.all(np.isfinite(lattice)):
        raise ValueError("The lattice must be a finite 3 by 3 row matrix.")
    if abs(np.linalg.det(lattice)) <= np.finfo(float).eps * max(
        np.linalg.norm(lattice, axis=1).prod(), np.finfo(float).tiny
    ):
        raise ValueError("The lattice must be nonsingular.")
    if (
        positions.ndim != 2
        or positions.shape[1] != 3
        or not len(positions)
        or not np.all(np.isfinite(positions))
    ):
        raise ValueError("Fractional coordinates must be a finite N by 3 array.")
    if species is not None and len(species) != len(positions):
        raise ValueError("Species and coordinate counts must agree.")
    return lattice, species, positions


def _vacuum_gaps(structure):
    """Function: Estimate empty slabs along each fractional-coordinate axis.

    Args:
        structure (Structure | dict): Periodic geometry to inspect.
    Returns:
        ndarray: Largest periodic gaps in angstroms, normal to cell faces.
    Usage:
        vacuum_axis = int(np.argmax(_vacuum_gaps(structure)))
    """
    lattice, _, positions = _structure_arrays(structure)
    positions = np.sort(positions % 1.0, axis=0)
    gaps = np.diff(np.vstack((positions, positions[:1] + 1.0)), axis=0)
    heights = 1.0 / np.linalg.norm(np.linalg.inv(lattice).T, axis=1)
    return np.max(gaps, axis=0) * heights


def detect_structure_dimension(structure: Any, vacuum_threshold: float = 4.5) -> int:
    """Function: Estimate periodic dimensionality from empty-slab thicknesses.

    Args:
        structure (Structure | dict): Geometry with fractional coordinates.
        vacuum_threshold (float): Positive empty-slab threshold in angstroms.
    Returns:
        int: Number of axes without a gap exceeding the threshold, from 0 to 3.
            This geometric heuristic cannot distinguish a sparse bulk crystal
            from an isolated object; supply dimension explicitly in that case.
    Usage:
        dimension = detect_structure_dimension(structure)
    """
    if not np.isfinite(vacuum_threshold) or vacuum_threshold <= 0:
        raise ValueError("vacuum_threshold must be finite and positive.")
    return int(np.count_nonzero(_vacuum_gaps(structure) <= vacuum_threshold))


def _lll_basis(lattice):
    """Function: Reduce a row lattice by integer LLL operations.

    Args:
        lattice (array-like): Independent real row vectors.
    Returns:
        ndarray: Unimodularly equivalent basis in the original Cartesian frame.
    Usage:
        reduced = _lll_basis(reciprocal_lattice)
    """
    return _lll_basis_with_labels(lattice)[0]


def _lll_basis_with_labels(lattice):
    """Reduce numerical rows unchanged, carrying optional exact int64 row operations.

    Args: lattice: Independent real row vectors in any consistent Cartesian units.
    Returns: Reduced ndarray and U tuple with reduced rows approximately U @ lattice.
        U is None on provenance overflow; numerical reduction/failures are unchanged.
    Usage: basis, transform = _lll_basis_with_labels(reciprocal_lattice).
    """
    basis = np.array(lattice, dtype=float, copy=True)
    scale = np.max(np.linalg.norm(basis, axis=1))
    basis /= scale
    dimension = len(basis)
    transform = tuple(tuple(int(i == j) for j in range(dimension)) for i in range(dimension))
    index = 1
    for _ in range(10000):
        orthogonal = basis.copy()
        coefficients = np.zeros((dimension, dimension))
        norms = np.zeros(dimension)
        for row in range(dimension):
            for previous in range(row):
                coefficients[row, previous] = (
                    basis[row] @ orthogonal[previous] / norms[previous]
                )
                orthogonal[row] -= coefficients[row, previous] * orthogonal[previous]
            norms[row] = orthogonal[row] @ orthogonal[row]
        for previous in range(index - 1, -1, -1):
            coefficient = coefficients[index, previous]
            multiple = (
                0 if abs(coefficient) <= 0.5 + 1e-12 else int(np.rint(coefficient))
            )
            if multiple:
                basis[index] -= multiple * basis[previous]
                transform = _bz_row_reduce(transform, index, previous, multiple)
                break
        else:
            if norms[index] >= (0.75 - coefficients[index, index - 1] ** 2) * norms[
                index - 1
            ] - 1e-13 * max(norms[index], norms[index - 1]):
                index += 1
                if index == dimension:
                    return basis * scale, transform
            else:
                basis[[index - 1, index]] = basis[[index, index - 1]]
                if transform is not None:
                    changed = list(transform)
                    changed[index - 1], changed[index] = changed[index], changed[index - 1]
                    transform = tuple(changed)
                index = max(1, index - 1)
    raise RuntimeError("Integer basis reduction did not converge.")


def _niggli_basis(lattice):
    """Function: Apply the Krivy-Gruber A1-A8 Niggli metric conditions.

    Args:
        lattice (array-like): Nonsingular 3D row lattice in any units.
    Returns:
        ndarray: Equivalent Niggli basis with the Cartesian orientation retained.
            Only integer row operations are used; spglib is never called.
    Usage:
        reduced_reciprocal = _niggli_basis(reciprocal_lattice)
    """
    basis = _lll_basis(lattice)
    scale = np.linalg.norm(basis, axis=1).max()
    basis /= scale
    if np.linalg.det(basis) < 0:
        basis *= -1
    tolerance = 1e-11
    for _ in range(10000):
        metric = basis @ basis.T
        a, b, c = np.diag(metric)
        xi, eta, zeta = 2 * metric[1, 2], 2 * metric[0, 2], 2 * metric[0, 1]
        if a > b + tolerance or (
            abs(a - b) <= tolerance and abs(xi) > abs(eta) + tolerance
        ):
            basis = -basis[[1, 0, 2]]
            continue
        if b > c + tolerance or (
            abs(b - c) <= tolerance and abs(eta) > abs(zeta) + tolerance
        ):
            basis = -basis[[0, 2, 1]]
            continue
        off_diagonal = np.array([xi, eta, zeta])
        signs = np.where(abs(off_diagonal) <= tolerance / 2, 0, np.sign(off_diagonal))
        acute = np.prod(signs) == 1
        for diagonal in itertools.product((-1, 1), repeat=3):
            if np.prod(diagonal) < 0:
                continue
            i, j, k = diagonal
            changed = off_diagonal * [j * k, i * k, i * j]
            if (acute and np.all(changed >= -tolerance)) or (
                not acute and np.all(changed <= tolerance)
            ):
                basis *= np.array(diagonal)[:, None]
                xi, eta, zeta = changed
                break
        if (
            abs(xi) > b + tolerance
            or (abs(xi - b) <= tolerance and 2 * eta < zeta - tolerance)
            or (abs(xi + b) <= tolerance and zeta < -tolerance)
        ):
            basis[2] -= np.sign(xi) * basis[1]
        elif (
            abs(eta) > a + tolerance
            or (abs(eta - a) <= tolerance and 2 * xi < zeta - tolerance)
            or (abs(eta + a) <= tolerance and zeta < -tolerance)
        ):
            basis[2] -= np.sign(eta) * basis[0]
        elif (
            abs(zeta) > a + tolerance
            or (abs(zeta - a) <= tolerance and 2 * xi < eta - tolerance)
            or (abs(zeta + a) <= tolerance and eta < -tolerance)
        ):
            basis[1] -= np.sign(zeta) * basis[0]
        elif a + b + xi + eta + zeta < -tolerance or (
            abs(a + b + xi + eta + zeta) <= tolerance
            and 2 * (a + eta) + zeta > tolerance
        ):
            basis[2] += basis[0] + basis[1]
        else:
            return basis * scale
    raise RuntimeError("Niggli metric reduction did not converge.")


def _closest_translation(point, basis):
    """Function: Solve the closest lattice-vector problem by QR sphere search.

    Args:
        point (array-like): Cartesian target vector.
        basis (ndarray): Independent row lattice vectors.
    Returns:
        ndarray: Closest integer-coefficient Cartesian lattice translation.
    Usage:
        translation = _closest_translation(displacement, lattice)
    """
    return _closest_translation_with_coefficients(point, basis)[0]


def _closest_translation_with_coefficients(point, basis):
    """Run the unchanged floating CVP search and retain its chosen integer coefficients.

    Args: point: Cartesian target; basis: Independent row ndarray in the same units.
    Returns: Existing Cartesian translation and optional signed-int64 coefficient tuple.
        Numerical coefficient arrays, QR, enumeration and strict best updates are unchanged.
    Usage: translation, coefficients = _closest_translation_with_coefficients(point, basis).
    """
    orthogonal, triangular = np.linalg.qr(np.asarray(basis).T)
    target = orthogonal.T @ point
    dimension = len(basis)
    coefficients = np.zeros(dimension, dtype=int)
    for index in range(dimension - 1, -1, -1):
        coefficients[index] = int(
            np.rint(
                (
                    target[index]
                    - triangular[index, index + 1 :] @ coefficients[index + 1 :]
                )
                / triangular[index, index]
            )
        )
    best_coefficients = coefficients.copy()
    best_distance = float(np.sum((target - triangular @ coefficients) ** 2))

    def search(index, partial):
        """Function: Enumerate integer coefficients inside the current sphere.

        Args:
            index (int): Current triangular-system row.
            partial (float): Squared residual from previously assigned rows.
        Returns:
            None: Update the best coefficient vector in the enclosing scope.
        Usage:
            search(dimension - 1, 0.0)
        """
        nonlocal best_coefficients, best_distance
        if index < 0:
            if partial < best_distance:
                best_distance = partial
                best_coefficients = coefficients.copy()
            return
        residual = (
            target[index] - triangular[index, index + 1 :] @ coefficients[index + 1 :]
        )
        center = residual / triangular[index, index]
        radius = math.sqrt(max(0.0, best_distance - partial)) / abs(
            triangular[index, index]
        )
        lower = math.ceil(center - radius - 1e-10)
        upper = math.floor(center + radius + 1e-10)
        for value in sorted(range(lower, upper + 1), key=lambda x: abs(x - center)):
            coefficients[index] = value
            error = residual - triangular[index, index] * value
            distance = partial + error * error
            if distance <= best_distance + 1e-12:
                search(index - 1, distance)

    search(dimension - 1, 0.0)
    chosen = tuple(_bz_integer(int(value)) for value in best_coefficients)
    return best_coefficients @ basis, None if None in chosen else chosen


def _bz_integer(value):
    """Return an exact signed-int64 coefficient, or None without a scientific exception.

    Args: value: Chosen integer or integral binary64 coefficient, never a Cartesian normal.
    Returns: Python int in [-2**63, 2**63), or None for nonfinite/nonintegral/out-of-range input.
    Usage: coefficient = _bz_integer(chosen_multiple).
    """
    if not isinstance(value, int) and (not math.isfinite(value) or value != math.trunc(value)):
        return None
    return int(value) if -(2**63) <= value < 2**63 else None


def _bz_row_reduce(transform, row, previous, multiple):
    """Shadow U[row] -= multiple*U[previous] with checked exact integer operations.

    Args: transform: Integer row tuple or None; row/previous: Internal zero-based row indices;
        multiple: The multiplier chosen by the floating LLL owner.
    Returns: New U or None on unavailable/out-of-int64 provenance; never mutates its input.
    Usage: transform = _bz_row_reduce(transform, 1, 0, 10).
    """
    multiple = _bz_integer(multiple)
    if transform is None or multiple is None:
        return None
    changed = tuple(_bz_integer(a - multiple * b)
                    for a, b in zip(transform[row], transform[previous]))
    if None in changed:
        return None
    result = list(transform)
    result[row] = changed
    return tuple(result)


def _bz_original(transform, coefficients):
    """Return original-input-basis signed facet label h=cU, with checked partial sums.

    Args: transform: Exact LLL row transform or None; coefficients: Chosen CVP tuple or None.
    Returns: Int64 triple or None on unavailable/overflow; coefficients are not vertex indices.
    Usage: label = _bz_original(transform, coefficients).
    """
    if transform is None or coefficients is None:
        return None
    result = []
    for column in range(len(transform)):
        total = 0
        for row, coefficient in zip(transform, coefficients):
            total = _bz_integer(total + coefficient * row[column])
            if total is None:
                return None
        result.append(total)
    return tuple(result)


def _bz_negate(label):
    """Negate an exact signed facet label; return None on int64 minimum overflow.

    Args: label: Private integer triple or None. Returns: New tuple or None, no mutation.
    Usage: opposite_label = _bz_negate(label).
    """
    if label is None:
        return None
    result = tuple(_bz_integer(-value) for value in label)
    return None if None in result else result


def _canonicalize_wigner_seitz(vertices, faces, labels):
    """Permute WS output losslessly using complete actual-facet integer incidence.

    Args: vertices: Owned Cartesian triples in input units; faces: Outward zero-based cycles;
        labels: Signed original-basis h=cU tuples, one per emitted actual facet, or None.
    Returns: (vertices, faces, available). Vertices sort by complete sorted incident labels;
        faces sort by signed h and cycles rotate to their minimum index without reversal.
        Unavailable/ambiguous provenance returns the entire original objects unchanged.
    Usage: vertices, faces, available = _canonicalize_wigner_seitz(vertices, faces, labels).
    """
    if (len(faces) != len(labels) or not vertices or any(h is None for h in labels)
            or any(not any(h) for h in labels) or len(set(labels)) != len(labels)):
        return vertices, faces, False
    incidence = [[] for _ in vertices]
    for face, label in zip(faces, labels):
        if len(face) < 3 or len(set(face)) != len(face):
            return vertices, faces, False
        for index in face:
            if index < 0 or index >= len(vertices):
                return vertices, faces, False
            incidence[index].append(label)
    keys = [tuple(sorted(incident)) for incident in incidence]
    if any(not key for key in keys) or len(set(keys)) != len(keys):
        return vertices, faces, False
    order = sorted(range(len(vertices)), key=lambda index: keys[index])
    inverse = [0] * len(order)
    for new, old in enumerate(order):
        inverse[old] = new
    cycles = []
    for face in faces:
        cycle = [inverse[index] for index in face]
        start = cycle.index(min(cycle))
        cycles.append(cycle[start:] + cycle[:start])
    face_order = sorted(range(len(faces)), key=lambda index: labels[index])
    return [vertices[index] for index in order], [cycles[index] for index in face_order], True


def _equal_property(left, right):
    """Function: Compare indexed decorations, including matching NaN values.

    Args:
        left (array-like): First site's property value.
        right (array-like): Second site's property value.
    Returns:
        bool: Whether both property values are identical.
    Usage:
        same_moment = _equal_property(moment_i, moment_j)
    """
    try:
        return np.array_equal(left, right, equal_nan=True)
    except TypeError:
        return np.array_equal(left, right)


def _sample_path(segments):
    """Function: Interpolate segments while preserving disconnected starts.

    Args:
        segments (list[dict]): Evaluated fractional endpoints and point counts.
    Returns:
        tuple: Fractional points, index-to-label map, and indices after which the
        path is disconnected. Only genuinely shared endpoints are deduplicated.
    Usage:
        points, labels, breaks = _sample_path(segment_data)
    """
    chunks, labels, breaks = [], {}, []
    count = 0
    previous = None
    for segment in segments:
        start, end = segment["start_frac"], segment["end_frac"]
        points = np.linspace(start, end, segment["num_pts"])
        connected = previous is not None and np.allclose(
            previous, start, atol=1e-12, rtol=0
        )
        if connected:
            labels[count - 1] = segment["start_label"]
            points = points[1:]
        else:
            if count:
                breaks.append(count - 1)
            labels[count] = segment["start_label"]
        chunks.append(points)
        count += len(points)
        labels[count - 1] = segment["end_label"]
        previous = end
    result = np.vstack(chunks) if chunks else np.empty((0, 3))
    return result, labels, breaks


def _structure_payload(structure):
    """Function: Serialize geometry and indexed properties without coordinate ambiguity.

    Args:
        structure (Structure): Geometry to encode in fractional coordinates.
    Returns:
        dict: Row lattice, symbols, fractional positions, and site properties.
    Usage:
        payload = _structure_payload(kpath.primitive_structure)
    """
    return {
        "lattice_vectors": np.asarray(structure.lattice_vectors).tolist(),
        "atomic_species": list(structure.atomic_species),
        "fractional_positions": structure.frac_coords.tolist(),
        "site_properties": {
            key: np.asarray(values).tolist()
            for key, values in structure.site_properties.items()
        },
    }


def _structure_from_payload(payload):
    """Function: Reconstruct a Structure from a validated fractional payload.

    Args:
        payload (dict): Geometry with lattice, species, and fractional positions.
    Returns:
        Structure: Geometry with synchronized indexed properties.
    Usage:
        structure = _structure_from_payload(payload)
    """
    from canvas.geometry.structures.model import Structure
    lattice, species, positions = _structure_arrays(payload)
    if species is None:
        raise ValueError("Serialized structures must include atomic species.")
    return Structure(
        lattice,
        species,
        positions,
        coords_are_cartesian=False,
        site_properties=payload.get("site_properties", {}),
    )


class KPath:
    """Analyzes and stores the high-symmetry k-point path for a crystal structure,
    following the explicit SeeK-path methodology.

    This class is intended to be accessed via the `structure.kpath` property.
    It rigorously follows the procedure outlined by Hinuma et al.:
    1. Find the standardized conventional cell using spglib.
    2. Look up the standard transformation matrix 'P' for the given Bravais type.
    3. Manually compute the standardized primitive cell by applying 'P'.
    4. Determine the specific SeeK-path case (extended Bravais type).
    5. Load the corresponding k-path data from a built-in database.

    Attributes:
        path (List[List[str]]): The suggested list of k-path segments.
        points (Dict[str, List[float]]): A dictionary of high-symmetry point labels
            and their fractional coordinates in the reciprocal space of the primitive
                cell.
        primitive_structure (Structure): The standardized primitive cell for which the
            k-path is defined. Band structure calculations should use this structure.
        conventional_structure (Structure): The standardized conventional cell from
            which
            the primitive cell was derived.
        extended_bravais_type (str): The specific SeeK-path label (e.g., 'cF1', 'tI2').
    """

    def _input_symmetry_dataset(self):
        """Analyze the input lattice with exact species and site-property types.

        Returns:
            The spglib dataset and zero-based representative site for each type.
            Lattice lengths and the Cartesian symmetry tolerance are in angstroms.
        Raises:
            ValueError: spglib could not identify the input symmetry.
        """
        initial = self._initial_structure
        properties = initial.site_properties
        representatives = []
        numbers = []
        for index, species in enumerate(initial.atomic_species):
            for label, previous in enumerate(representatives, 1):
                if species != initial.atomic_species[previous]:
                    continue
                if all(
                    _equal_property(values[index], values[previous])
                    for values in properties.values()
                ):
                    numbers.append(label)
                    break
            else:
                representatives.append(index)
                numbers.append(len(representatives))
        cell = (initial.lattice_vectors, initial.frac_coords, numbers)
        dataset = _symmetry_dataset(cell, self.symprec)
        if dataset is None:
            raise ValueError(
                "Symmetry identification failed at the requested tolerance."
            )
        return dataset, representatives

    def _standardize_conventional(self):
        """Function: Standardize a decorated conventional cell without primitive search.

        Args:
            None: Read the input structure and symmetry tolerance from this instance.
        Returns:
            tuple: Conventional Structure, Bravais symbol, and space-group number.
        Usage:
            conventional, symbol, number = self._standardize_conventional()
        """
        initial = self._initial_structure
        properties = initial.site_properties
        dataset, representatives = self._input_symmetry_dataset()
        # std_* fields describe only the conventional standardized cell. The
        # primitive lattice and primitive mappings from spglib are never consumed.
        indices = np.array([representatives[int(n) - 1] for n in dataset.std_types])
        rotation = np.asarray(dataset.std_rotation_matrix)
        transformed = {
            key: np.asarray(values)[indices].copy()
            for key, values in properties.items()
        }
        for key in ("velocities", "mag_moments"):
            if key in transformed and transformed[key].ndim == 2:
                if transformed[key].shape[1] == 3:
                    transformed[key] = transformed[key] @ rotation.T
        conventional = self._structure_class(
            lattice=dataset.std_lattice,
            species=[initial.atomic_species[i] for i in indices],
            coords=dataset.std_positions,
            coords_are_cartesian=False,
            site_properties=transformed,
        )
        number = int(dataset.number)
        family = (
            "a"
            if number <= 2
            else (
                "m"
                if number <= 15
                else (
                    "o"
                    if number <= 74
                    else "t" if number <= 142 else "h" if number <= 194 else "c"
                )
            )
        )
        symbol = family + dataset.international[0]
        self.spacegroup_symbol = dataset.international
        self.spacegroup_number = number
        self._cartesian_rotation = rotation
        return conventional, symbol, number

    def _low_dimensional_cell(self, dimension):
        """Function: Order periodic rows and Gauss-reduce the physical plane.

        Args:
            dimension (int): One for a chain or two for a plane.
        Returns:
            Structure: Equivalent cell preserving Cartesian positions and properties.
        Usage:
            plane = self._low_dimensional_cell(2)
        """
        initial = self._initial_structure
        axes = getattr(self, "periodic_axes", None)
        if axes is None:
            gaps = _vacuum_gaps(initial)
            periodic = sorted(np.argsort(gaps, kind="stable")[:dimension].tolist())
        else:
            periodic = sorted(axis - 1 for axis in axes)
        other = [axis for axis in range(3) if axis not in periodic]
        order = periodic + other if dimension == 2 else other + periodic
        lattice = np.array(initial.lattice_vectors[order], copy=True)
        if dimension == 2:
            for _ in range(10000):
                if lattice[1] @ lattice[1] < lattice[0] @ lattice[0] - 1e-12:
                    lattice[[0, 1]] = lattice[[1, 0]]
                projection = (lattice[0] @ lattice[1]) / (lattice[0] @ lattice[0])
                multiple = (
                    0 if abs(projection) <= 0.5 + 1e-12 else int(np.rint(projection))
                )
                if multiple == 0:
                    break
                lattice[1] -= multiple * lattice[0]
            else:
                raise RuntimeError("Two-dimensional Gauss reduction did not converge.")
            # A boundary of the Gauss domain can encode a rhombic primitive cell.
            norm = lattice[0] @ lattice[0]
            dot = lattice[0] @ lattice[1]
            if np.isclose(2 * abs(dot), norm, rtol=1e-9, atol=1e-12):
                shorter, longer = lattice[:2].copy()
                lattice[0] = longer
                lattice[1] = longer - np.sign(dot) * shorter
            if lattice[0] @ lattice[1] < 0:
                lattice[1] *= -1
        if dimension == 2:
            normal = np.cross(lattice[0], lattice[1])
            normal /= np.linalg.norm(normal)
            lattice[2] = (lattice[2] @ normal) * normal
        else:
            direction = lattice[2] / np.linalg.norm(lattice[2])
            lattice[:2] -= np.outer(lattice[:2] @ direction, direction)
        if np.linalg.det(lattice) * np.linalg.det(initial.lattice_vectors) < 0:
            lattice[2 if dimension == 2 else 0] *= -1
        return self._structure_class(
            lattice=lattice,
            species=initial.atomic_species,
            coords=initial.cart_coords,
            coords_are_cartesian=True,
            site_properties={
                key: values.copy() for key, values in initial.site_properties.items()
            },
        )

    def __init__(
        self,
        structure: "Structure",
        dimension: Optional[int] = None,
        symprec: float = 1e-5,
        include_mirrored_path: bool = False,
        primitive_reduction: bool = True,
        *,
        periodic_axes: Optional[List[int]] = None,
    ) -> None:
        """Function: Analyzes and computes the high-symmetry k-point path and Brillouin
            Zone geometry.

        Args:
            structure: Input Structure or fractional-coordinate payload.
            dimension: Periodic dimension from zero to three, or None for gap detection.
            symprec: Positive Cartesian symmetry tolerance in angstroms.
            include_mirrored_path: Add the negated path for structures without inversion.
            periodic_axes: One or two distinct one-based input row indices. When supplied,
                the count determines the dimension and must match any explicit dimension.
            primitive_reduction: Whether to construct the standardized primitive
                context.
        Returns:
            None: Initialize or display the current path context.
        Usage:
            kpath.__init__(structure, dimension, symprec, include_mirrored_path,
                primitive_reduction)
        """
        try:
            from canvas.geometry.structures.model import Structure
        except ImportError:
            import os
            import sys

            core_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            pass
            from canvas.geometry.structures.model import Structure

        self._structure_class = Structure
        if isinstance(structure, dict):
            lattice, species, positions = _structure_arrays(structure)
            if species is None:
                raise ValueError("Structure payload must include atomic species.")
            structure = Structure(
                lattice,
                species,
                positions,
                site_properties=structure.get("site_properties"),
            )
        _structure_arrays(structure)
        if not np.isfinite(symprec) or symprec <= 0:
            raise ValueError("symprec must be finite and positive.")
        if dimension is not None and (
            isinstance(dimension, (bool, np.bool_))
            or not isinstance(dimension, (int, np.integer))
            or dimension not in (0, 1, 2, 3)
        ):
            raise ValueError("dimension must be an integer from 0 to 3.")
        if periodic_axes is not None:
            periodic_axes = tuple(periodic_axes)
            if (
                len(periodic_axes) not in (1, 2)
                or any(isinstance(axis, (bool, np.bool_)) or not isinstance(axis, (int, np.integer))
                       or axis not in (1, 2, 3) for axis in periodic_axes)
                or len(set(periodic_axes)) != len(periodic_axes)
                or dimension not in (None, len(periodic_axes))
                or not primitive_reduction
            ):
                raise ValueError("Periodic axes must be distinct input rows and match the generated dimension.")
            dimension = len(periodic_axes)
        self.periodic_axes = periodic_axes
        self._cartesian_rotation = np.eye(3)
        self.symprec = symprec
        self._initial_structure = structure
        self.include_mirrored_path = include_mirrored_path
        self.primitive_reduction = primitive_reduction

        # Automatically detect structure dimension if not explicitly provided
        self.dimension = (
            dimension
            if dimension is not None
            else detect_structure_dimension(structure)
        )

        self.path: List[List[str]] = []
        self.points: Dict[str, List[float]] = {}
        self.primitive_structure: Optional[Structure] = None
        self.conventional_structure: Optional[Structure] = None
        self.extended_bravais_type: Optional[str] = None
        # Lower-dimensional paths have no 3D group until a symmetry analysis sets it.
        self.spacegroup_symbol: Optional[str] = None
        self.spacegroup_number: Optional[int] = None

        # Intercept routing: Execute standard physics engine if primitive reduction is
        # enabled;
        # otherwise, initialize unreduced supercell context directly with zero overhead.
        if self.primitive_reduction:
            self._find_kpath()
        else:
            self._init_unreduced_context()

    @classmethod
    def get_supported_formats(cls) -> Dict[str, str]:
        """Function: [Class Method] Returns a dictionary mapping all supported K-Path
            export formats to their descriptive names.

        Args:
            None: Use the current context or the analytical test fixture.
        Returns:
            dict[str, str]: Supported path format keys and descriptive names.
        Usage:
            kpath.get_supported_formats()
        """
        from .kpath_exports import EXTRA_FORMATS
        return {
            **EXTRA_FORMATS,
            "vasp": "VASP (Line-mode KPOINTS)",
            "vasp_explicit": "VASP (Explicit Unrolled K-Points)",
            "qe": "Quantum ESPRESSO (K_POINTS crystal_b)",
            "abacus": "ABACUS (KPT Line-mode)",
            "cp2k": "CP2K (&BAND_STRUCTURE block)",
            "castep": "CASTEP (%BLOCK KPOINT_PATH)",
            "siesta": "SIESTA (%block BandPoints; reciprocal coordinates)",
            "phonopy": "Phonopy (band.conf)",
            "wannier90": "Wannier90 (begin kpoint_path)",
            "abinit": "ABINIT (kptbounds & ndivk)",
            "fhi_aims": "FHI-aims (output k_point_path)",
            "dftb_plus": "DFTB+ (Klines syntax)",
            "openmx": "OpenMX (Band.kpath)",
            "wien2k": "WIEN2k (case.klist_band)",
            "crystal": "CRYSTAL (BAND block)",
            "elk": "Elk (plot1d card)",
            "exciting": "EXCITING (<bandstructure> XML)",
            "jdftx": "JDFTx (kpoint-path cards)",
            "bigdft": "BigDFT (YAML kpt_path)",
            "octopus": "Octopus (%KPointsPath)",
            "rmg": "RMG (kpoint_path block)",
            "ams_band": "AMS BAND (Kspace Path)",
            "shengbte": "ShengBTE (BTE.qpoints)",
            "tdep": "TDEP (infile.qpoints_path)",
            "phono3py": "Phono3py (band.conf pair format)",
            "berkeleygw": "BerkeleyGW (k.in format)",
            "yambo": "Yambo (BSKptL syntax)",
            "west": "WEST GW (WEST_kpoints)",
            "wanniertools": "WannierTools (&KPATH_BULK)",
            "atk": "Quantum ATK (BandRoute script)",
            "kwant": "Kwant (Segment tuple list)",
            "kite": "KITE (Tight-binding path)",
            "wannierberri": "WannierBerri (wberri.Path)",
            "tb2j": "TB2J (Exchange coupling path)",
            "rescu": "RESCU / Nanodcal (Matrix style)",
            "pyscf": "PySCF (Continuous interpolated)",
            "gpaw": "GPAW / ASE (BandPath object)",
            "pymatgen": "Pymatgen (HighSymmKPath payload)",
            "deepks": "DeepKS / DP-GEN (Reference path)",
        }

    def _init_unreduced_context(self) -> None:
        """Function: Initializes the KPath context directly using the unreduced input
            structure. Bypasses spglib conventional cell refinement and SeeK-path
            standardization. Retains the exact input cell vectors for accurate folded
            Brillouin Zone geometry calculations while populating only the Gamma point
            [0.0, 0.0, 0.0] and clearing paths.

        Args:
            None: Use the current context or the analytical test fixture.
        Returns:
            None: Store the exact input cell with Gamma and no path segments.
        Usage:
            kpath._init_unreduced_context()
        """
        self.primitive_structure = self._initial_structure
        self.conventional_structure = self._initial_structure
        self.extended_bravais_type = f"Unreduced_{self.dimension}D"

        # Assign origin k-point [0.0, 0.0, 0.0] and clear topological path segments
        self.points = {"GAMMA": [0.0, 0.0, 0.0]}
        self.path = []

    @classmethod
    def get_kpath(
        cls,
        structure: "Structure",
        dimension: Optional[int] = None,
        symprec: float = 1e-5,
        include_mirrored_path: bool = False,
        primitive_reduction: bool = True,
        *,
        periodic_axes: Optional[List[int]] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """Function: Return a full path payload through the common constructor.

        Args:
            structure (Structure): Input geometry, also accepting fractional
                dictionaries.
            dimension (int | None): Explicit dimensionality or automatic detection.
            symprec (float): Positive Cartesian symmetry tolerance in angstroms.
            include_mirrored_path (bool): Add the negated path when inversion is absent.
            primitive_reduction (bool): Construct the standardized primitive context.
            periodic_axes: Optional one-based input lattice rows for a chain or slab.
            **kwargs: Payload options forwarded to find_kpath.
        Returns:
            dict: Path, reciprocal basis, nodes, geometry, and primitive structure.
        Usage:
            payload = KPath.get_kpath(structure, dimension=2)
        """
        instance = cls.__new__(cls)
        KPath.__init__(
            instance,
            structure,
            dimension=dimension,
            symprec=symprec,
            include_mirrored_path=include_mirrored_path,
            primitive_reduction=primitive_reduction,
            periodic_axes=periodic_axes,
        )
        return instance.find_kpath(**kwargs)

    @staticmethod
    def _compute_primitive_reciprocal_box(
        reciprocal_matrix: np.ndarray,
    ) -> Tuple[List[List[float]], List[List[int]]]:
        """Function: Computes the Primitive Brillouin Zone (Reciprocal Unit Cell
            Parallelepiped) centered at the origin Gamma point [0, 0, 0] formed by b1,
            b2, b3 vectors.

        Args:
            reciprocal_matrix: Independent Cartesian reciprocal row vectors.
        Returns:
            tuple: Cartesian corner vertices and six ordered quadrilateral faces.
        Usage:
            kpath._compute_primitive_reciprocal_box(reciprocal_matrix)
        """
        frac_corners = np.array(
            [
                [-0.5, -0.5, -0.5],
                [0.5, -0.5, -0.5],
                [0.5, 0.5, -0.5],
                [-0.5, 0.5, -0.5],
                [-0.5, -0.5, 0.5],
                [0.5, -0.5, 0.5],
                [0.5, 0.5, 0.5],
                [-0.5, 0.5, 0.5],
            ],
            dtype=np.float64,
        )

        verts = np.dot(frac_corners, reciprocal_matrix)

        faces = [
            [0, 1, 2, 3],  # Bottom (-z)
            [4, 5, 6, 7],  # Top (+z)
            [0, 1, 5, 4],  # Front (-y)
            [2, 3, 7, 6],  # Back (+y)
            [0, 3, 7, 4],  # Left (-x)
            [1, 2, 6, 5],  # Right (+x)
        ]
        return verts.tolist(), faces

    def get_brillouin_zone_geometry(
        self, cell_type: str = "primitive", bz_type: str = "first_bz"
    ) -> Dict[str, Any]:
        """Function: Public API: Computes and returns 3D Brillouin Zone geometry
            payload.
            Supports dynamic selection across cell representations ('primitive',
            'current', 'conventional') and BZ geometry types ('first_bz',
            'primitive_bz').

        Args:
            cell_type: Primitive, conventional, or current real-space cell
                representation.
            bz_type: First Brillouin zone or centered primitive reciprocal box.
        Returns:
            dict: Reciprocal basis, certified polyhedron, and transformed point labels.
        Usage:
            kpath.get_brillouin_zone_geometry(cell_type, bz_type)
        """
        import numpy as np

        normalized_cell_type = str(cell_type).lower().strip()
        normalized_bz_type = str(bz_type).lower().strip()
        if normalized_cell_type not in {
            "primitive",
            "prim",
            "current",
            "initial",
            "unreduced",
            "conventional",
            "conv",
        }:
            raise ValueError(
                "Unknown cell_type; use primitive, current, or conventional."
            )
        if normalized_bz_type not in {"first_bz", "primitive_bz"}:
            raise ValueError("Unknown bz_type; use first_bz or primitive_bz.")

        # Target structure selection based on specified cell_type
        if normalized_cell_type in ("current", "initial", "unreduced"):
            target_struct = self._initial_structure
        elif normalized_cell_type in ("conventional", "conv"):
            if self.conventional_structure is not None:
                target_struct = self.conventional_structure
            else:
                try:
                    conv_cell = self._initial_structure.conventional_cell(
                        symprec=self.symprec
                    )
                    if conv_cell is not None:
                        target_struct = self._structure_class(
                            lattice=conv_cell.lattice_vectors,
                            species=conv_cell.atomic_species,
                            coords=conv_cell.frac_coords,
                            coords_are_cartesian=False,
                        )
                    else:
                        target_struct = self._initial_structure
                except Exception:
                    target_struct = self._initial_structure
        else:
            # Default fallback: primitive cell representation
            target_struct = self.primitive_structure or self._initial_structure

        # Compute reciprocal matrix for target structure: B = 2*pi * (A^-1)^T
        if target_struct and hasattr(target_struct, "lattice_vectors"):
            real_lattice = np.array(target_struct.lattice_vectors, dtype=np.float64)
            reciprocal_matrix = 2.0 * np.pi * np.linalg.inv(real_lattice).T
        else:
            reciprocal_matrix = np.eye(3)

        # Dispatch BZ geometry calculation based on bz_type
        if "primitive" in normalized_bz_type:
            verts, faces = self._compute_primitive_reciprocal_box(reciprocal_matrix)
        else:
            verts, faces = self._compute_wigner_seitz_cell(reciprocal_matrix)

        clean_verts = [[round(float(v), 10) for v in vertex] for vertex in verts]
        clean_faces = [[int(idx) for idx in face] for face in faces]

        # Calculate high-symmetry node Cartesian positions for target reciprocal basis
        kpoint_labels = []
        if hasattr(self, "points") and self.points:
            for label, frac_coords in self.points.items():
                frac_array = np.array(frac_coords, dtype=np.float64)
                primitive_basis = (
                    2
                    * np.pi
                    * np.linalg.inv(self.primitive_structure.lattice_vectors).T
                )
                k_cart = frac_array @ primitive_basis
                if normalized_cell_type in ("current", "initial", "unreduced"):
                    k_cart = k_cart @ self._cartesian_rotation
                frac_array = k_cart @ np.linalg.inv(reciprocal_matrix)
                kpoint_labels.append(
                    {
                        "raw_label": label,
                        "label": self._format_klabel(label),
                        "cart_coords": [round(float(x), 10) for x in k_cart],
                        "frac_coords": [round(float(x), 10) for x in frac_array],
                    }
                )

        primitive_dict = None
        if self.primitive_structure:
            prim = self.primitive_structure
            prim_lattice = (
                prim.lattice_vectors.tolist()
                if isinstance(prim.lattice_vectors, np.ndarray)
                else prim.lattice_vectors
            )
            prim_species = getattr(prim, "atomic_species", getattr(prim, "species", []))
            prim_coords = getattr(prim, "frac_coords", getattr(prim, "coords", []))
            if isinstance(prim_coords, np.ndarray):
                prim_coords = prim_coords.tolist()

            primitive_dict = {
                "lattice_vectors": prim_lattice,
                "atomic_species": prim_species,
                "fractional_positions": prim_coords,
            }

        return {
            "bravais_lattice": self.extended_bravais_type,
            "dimension": getattr(self, "dimension", 3),
            "cell_type": normalized_cell_type,
            "bz_type": normalized_bz_type,
            "basis": reciprocal_matrix.tolist(),
            "kpoint_labels": kpoint_labels,
            "verts": clean_verts,
            "faces": clean_faces,
            "primitive_structure": primitive_dict,
        }

    @staticmethod
    def _format_klabel(label: str) -> str:
        """Function: [Internal Helper] Converts raw SeeK-path high-symmetry k-point
            labels
            into standardized academic Unicode typography (Greek letters + subscript
            numbers/letters).

        Args:
            label: High-symmetry label in ASCII or displayed Unicode form.
        Returns:
            str: Display label with Greek letters and Unicode subscripts.
        Usage:
            kpath._format_klabel(label)
        """
        if not label:
            return ""

        GREEK_MAP = {
            "ALPHA": "\u0391",
            "BETA": "\u0392",
            "GAMMA": "\u0393",
            "DELTA": "\u0394",
            "EPSILON": "\u0395",
            "ZETA": "\u0396",
            "ETA": "\u0397",
            "THETA": "\u0398",
            "IOTA": "\u0399",
            "KAPPA": "\u039a",
            "LAMBDA": "\u039b",
            "MU": "\u039c",
            "NU": "\u039d",
            "XI": "\u039e",
            "OMICRON": "\u039f",
            "PI": "\u03a0",
            "RHO": "\u03a1",
            "SIGMA": "\u03a3",
            "TAU": "\u03a4",
            "UPSILON": "\u03a5",
            "PHI": "\u03a6",
            "CHI": "\u03a7",
            "PSI": "\u03a8",
            "OMEGA": "\u03a9",
        }

        SUB_MAP = {
            "0": "\u2080",
            "1": "\u2081",
            "2": "\u2082",
            "3": "\u2083",
            "4": "\u2084",
            "5": "\u2085",
            "6": "\u2086",
            "7": "\u2087",
            "8": "\u2088",
            "9": "\u2089",
            "a": "\u2090",
            "e": "\u2091",
            "h": "\u2095",
            "i": "\u1d62",
            "j": "\u2c7c",
            "k": "\u2096",
            "l": "\u2097",
            "m": "\u2098",
            "n": "\u2099",
            "o": "\u2092",
            "p": "\u209a",
            "r": "\u1d63",
            "s": "\u209b",
            "t": "\u209c",
            "u": "\u1d64",
            "v": "\u1d65",
            "x": "\u2093",
            "A": "\u2090",
            "E": "\u2091",
            "H": "\u2095",
            "I": "\u1d62",
            "J": "\u2c7c",
            "K": "\u2096",
            "L": "\u2097",
            "M": "\u2098",
            "N": "\u2099",
            "O": "\u2092",
            "P": "\u209a",
            "R": "\u1d63",
            "S": "\u209b",
            "T": "\u209c",
            "U": "\u1d64",
            "V": "\u1d65",
            "X": "\u2093",
        }

        parts = label.split("_")
        base_raw = parts[0]
        base = GREEK_MAP.get(base_raw.upper(), base_raw)

        if len(parts) > 1:
            sub_raw = "_".join(parts[1:])
            sub_unicode = "".join(SUB_MAP.get(ch, ch) for ch in sub_raw)
            return f"{base}{sub_unicode}"

        return base

    def find_kpath(self, **kwargs) -> Dict[str, Any]:
        """Function: Executes the full k-path analysis pipeline and constructs a
            comprehensive data payload containing summary text, reciprocal basis
            vectors, formatted k-point labels, topological path segments, and Wigner-
            Seitz Brillouin Zone geometry.

        Args:
            kwargs: Additional keyword options accepted by the existing interface.
        Returns:
            dict: Path nodes, segments, reciprocal basis, geometry, and primitive cell.
        Usage:
            kpath.find_kpath(**kwargs)
        """
        import numpy as np

        if not hasattr(self, "points") or not self.points:
            self._find_kpath()

        # Trigger terminal logging
        self.print_kpath()

        if self.primitive_structure:
            real_lattice = np.array(
                self.primitive_structure.lattice_vectors, dtype=np.float64
            )
            reciprocal_matrix = 2.0 * np.pi * np.linalg.inv(real_lattice).T
        else:
            real_lattice = np.array(
                self._initial_structure.lattice_vectors, dtype=np.float64
            )
            reciprocal_matrix = 2.0 * np.pi * np.linalg.inv(real_lattice).T

        kpoint_labels = []
        for label, frac_coords in self.points.items():
            frac_array = np.array(frac_coords, dtype=np.float64)
            k_cart = np.dot(frac_array, reciprocal_matrix)

            kpoint_labels.append(
                {
                    "raw_label": label,
                    "label": self._format_klabel(label),
                    "cart_coords": [round(float(x), 10) for x in k_cart],
                    "frac_coords": [round(float(x), 10) for x in frac_array],
                }
            )

        formatted_path_segments = [
            [self._format_klabel(seg[0]), self._format_klabel(seg[1])]
            for seg in self.path
            if len(seg) == 2
        ]

        verts, faces = self._compute_wigner_seitz_cell(reciprocal_matrix)
        clean_verts = [[round(float(v), 10) for v in vertex] for vertex in verts]
        clean_faces = [[int(idx) for idx in face] for face in faces]

        primitive_dict = None
        if self.primitive_structure:
            prim = self.primitive_structure
            primitive_dict = {
                "lattice_vectors": (
                    prim.lattice_vectors.tolist()
                    if isinstance(prim.lattice_vectors, np.ndarray)
                    else prim.lattice_vectors
                ),
                "atomic_species": getattr(
                    prim, "atomic_species", getattr(prim, "species", [])
                ),
                "fractional_positions": (
                    prim.frac_coords.tolist()
                    if isinstance(prim.frac_coords, np.ndarray)
                    else prim.frac_coords
                ),
            }

        return {
            "summary_text": self.get_summary_text(),
            "bravais_lattice": self.extended_bravais_type,
            "dimension": getattr(self, "dimension", 3),
            "basis": reciprocal_matrix.tolist(),
            "kpoint_labels": kpoint_labels,
            "path_segments": self.path,
            "formatted_path_segments": formatted_path_segments,
            "verts": clean_verts,
            "faces": clean_faces,
            "primitive_structure": primitive_dict,
        }

    def get_summary_text(self) -> str:
        """Function: Generates the formatted ASCII summary text block of the K-Path
            analysis with aligned columns, UTF-8 labels and space-group metadata.

        Args:
            None: Use the current context or the analytical test fixture.
        Returns:
            str: Formatted description of the existing path context.
        Usage:
            kpath.get_summary_text()
        """
        import numpy as np

        symprec_val = getattr(self, "symprec", 1e-5)
        symprec_str = f"{symprec_val:.2E} \u00c5"
        dim_str = f"{getattr(self, 'dimension', 3)}D"
        bravais_str = getattr(self, "extended_bravais_type", "N/A")

        #
        sg_symbol = getattr(self, "spacegroup_symbol", None)
        sg_number = getattr(self, "spacegroup_number", None)

        target_struct = self.primitive_structure or self._initial_structure
        if (
            (not sg_symbol or not sg_number)
            and target_struct
            and hasattr(target_struct, "symmetry")
        ):
            sym = target_struct.symmetry
            sg_symbol = sg_symbol or getattr(sym, "international_symbol", None)
            sg_number = sg_number or getattr(sym, "spacegroup_number", None)

        if sg_symbol and sg_number:
            sg_str = f"{sg_symbol} (#{sg_number})"
        elif sg_number:
            sg_str = f"#{sg_number}"
        elif sg_symbol:
            sg_str = str(sg_symbol)
        else:
            sg_str = "N/A"

        lines = [
            "=" * 80,
            "                 K-PATH ANALYSIS SUMMARY",
            "=" * 80,
            f"  Identified Bravais Type : {bravais_str:<22} Dimension    : {dim_str}",
            f"  Space Group             : {sg_str:<22} Symmetry Prec: {symprec_str}",
            "-" * 80,
        ]

        def display_number(value, precision, width=0):
            if abs(value) < 0.5 * 10.0 ** -precision:
                value = 0.0
            return f"{value: {width}.{precision}f}"

        if target_struct and hasattr(target_struct, "lattice_vectors"):
            real_lattice = np.array(target_struct.lattice_vectors, dtype=np.float64)
            reciprocal_matrix = 2.0 * np.pi * np.linalg.inv(real_lattice).T

            lines.append("  Reciprocal Lattice Basis (b1, b2, b3) [unit: 1/Angstrom]:")
            for i, b in enumerate(reciprocal_matrix):
                components = ", ".join(display_number(value, 8, 12) for value in b)
                lines.append(f"    b{i+1} : [ {components} ]")
        else:
            lines.append(
                "  [ERROR] Target structure missing. Reciprocal basis unknown."
            )
            lines.append("=" * 80)
            return "\n".join(lines)

        rows = []
        label_width = 11
        value_width = 8
        for raw_label, point in sorted((getattr(self, "points", None) or {}).items()):
            label = f"{self._format_klabel(raw_label)} ({raw_label})"
            frac = np.array(point, dtype=np.float64)
            cart = np.dot(frac, reciprocal_matrix)
            frac_values = [display_number(value, 5) for value in frac]
            cart_values = [display_number(value, 5) for value in cart]
            rows.append((label, frac_values, cart_values))
            label_width = max(label_width, len(label))
            value_width = max(value_width, *(len(v) for v in frac_values + cart_values))

        coordinate_width = 3 * value_width + 8
        table_rule = "-" * (label_width + 2 * coordinate_width + 7)
        lines.extend([
            table_rule,
            f" {'Label':<{label_width}} | {'Fractional Coordinates':^{coordinate_width}} | "
            f"{'Cartesian Coordinates':^{coordinate_width}}",
            table_rule,
        ])

        for label, frac_values, cart_values in rows:
            frac_str = ", ".join(value.rjust(value_width) for value in frac_values)
            cart_str = ", ".join(value.rjust(value_width) for value in cart_values)
            lines.append(f" {label:<{label_width}} | [ {frac_str} ] | [ {cart_str} ]")
        if not rows:
            lines.append("    No points defined.")

        lines.extend([table_rule, "  Suggested K-Path Segments:"])
        if hasattr(self, "path") and self.path:
            formatted_segments = [
                f"{self._format_klabel(p[0])}-{self._format_klabel(p[1])}"
                for p in self.path
                if len(p) == 2
            ]
            lines.append(f"    {' | '.join(formatted_segments)}")

        lines.append("=" * 80)
        return "\n".join(lines)

    def __call__(self, **kwargs) -> Dict[str, Any]:
        """Function: Makes the KPath instance callable as a function with optional
            parameters.

        Args:
            kwargs: Additional keyword options accepted by the existing interface.
        Returns:
            dict: The same payload returned by find_kpath.
        Usage:
            kpath.__call__(**kwargs)
        """
        return self.find_kpath(**kwargs)

    @staticmethod
    def _compute_wigner_seitz_cell(reciprocal_matrix: np.ndarray):
        """Function: Construct a Wigner-Seitz polyhedron with floating CVP separation checks.

        Args:
            reciprocal_matrix (ndarray): Independent reciprocal row vectors.
        Returns:
            tuple: Cartesian vertices and ordered polygon faces. Every vertex is checked
                by QR closest-vector enumeration, so no fixed neighbor cutoff is
                assumed. Vertices sort by complete actual-facet original-basis integer
                incidence; faces by signed h=cU, with outward cycles rotated, never reversed.
                Checked-int64 provenance unavailable/ambiguous: retain the entire legacy order.
                Coordinates are copied losslessly; static helper coordinates are unrounded.
                Facet membership uses 64 binary64 epsilons times the normalized dot-product
                scale, without an absolute floor that would merge thin opposite caps.
                This floating classification bound preserves
                resolvable small facets; it is not an exact-geometry guarantee for all conditioning.
        Usage:
            vertices, faces = KPath._compute_wigner_seitz_cell(reciprocal_lattice)
        """
        from scipy.spatial import HalfspaceIntersection

        basis, transform = _lll_basis_with_labels(np.asarray(reciprocal_matrix, dtype=float))
        scale = np.linalg.norm(basis, axis=1).max()
        basis /= scale
        neighbors = np.vstack((basis, -basis))
        positive = list(transform) if transform is not None else [None] * 3
        neighbor_labels = positive + [_bz_negate(label) for label in positive]
        for _ in range(128):
            offsets = -0.5 * np.sum(neighbors * neighbors, axis=1)
            halfspaces = np.column_stack((neighbors, offsets))
            vertices = HalfspaceIntersection(halfspaces, np.zeros(3)).intersections
            additions = []
            addition_labels = []
            for vertex in vertices:
                translation, coefficients = _closest_translation_with_coefficients(vertex, basis)
                gain = 2 * vertex @ translation - translation @ translation
                if gain > 1e-10 * max(1.0, vertex @ vertex):
                    if not any(
                        np.allclose(translation, old, rtol=0, atol=1e-10)
                        for old in itertools.chain(neighbors, additions)
                    ):
                        additions.extend((translation, -translation))
                        label = _bz_original(transform, coefficients)
                        addition_labels.extend((label, _bz_negate(label)))
            if not additions:
                break
            neighbors = np.vstack((neighbors, additions))
            neighbor_labels.extend(addition_labels)
        else:
            raise RuntimeError("First-Brillouin-zone construction did not converge.")
        faces = []
        face_labels = []
        seen = set()
        for normal, offset, label in zip(neighbors, offsets, neighbor_labels):
            residual = vertices @ normal + offset
            # Scale the rounding error to this plane's arithmetic; an absolute floor would
            # classify both opposite caps as one face in a highly anisotropic cell.
            error_scale = np.abs(vertices) @ np.abs(normal) + abs(offset)
            indices = np.flatnonzero(np.abs(residual) <= 64 * np.finfo(float).eps * error_scale)
            if len(indices) < 3 or tuple(sorted(indices)) in seen:
                continue
            seen.add(tuple(sorted(indices)))
            center = vertices[indices].mean(axis=0)
            first_axis = vertices[indices[0]] - center
            first_axis /= np.linalg.norm(first_axis)
            second_axis = np.cross(normal / np.linalg.norm(normal), first_axis)
            angles = np.arctan2(
                (vertices[indices] - center) @ second_axis,
                (vertices[indices] - center) @ first_axis,
            )
            faces.append(indices[np.argsort(angles)].tolist())
            face_labels.append(label)
        vertices, faces, _ = _canonicalize_wigner_seitz(
            (vertices * scale).tolist(), faces, face_labels
        )
        return vertices, faces

    def _get_transformation_matrix(self, bravais_symbol: str):
        """Function: Returns the HPKOT standard transformation matrix (P) based on the
            centering type of the Bravais lattice. This satisfies the crystallographic
            equation: A_primitive = P @ A_conventional

        Args:
            bravais_symbol: Crystallographic family and centering symbol.
        Returns:
            ndarray: HPKOT rational row-basis transform from conventional to primitive.
        Usage:
            kpath._get_transformation_matrix(bravais_symbol)
        """
        import numpy as np

        # Extract the centering letter (e.g., 'mC' -> 'C', 'cF' -> 'F', 'tI' -> 'I')
        centering = bravais_symbol[1] if len(bravais_symbol) > 1 else "P"

        if bravais_symbol == "oC":
            return np.array([[0.5, -0.5, 0], [0.5, 0.5, 0], [0, 0, 1]])
        if bravais_symbol == "oA":
            return np.array([[0, 0.5, -0.5], [0, 0.5, 0.5], [1, 0, 0]])
        if centering == "C":
            # Base-centered (C-centered)
            # This specific matrix prevents the x-axis inversion in mC systems.
            return np.array([[0.5, 0.5, 0.0], [-0.5, 0.5, 0.0], [0.0, 0.0, 1.0]])
        elif centering == "F":
            # Face-centered (F-centered)
            return np.array([[0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]])
        elif centering == "I":
            # Body-centered (I-centered)
            return np.array([[-0.5, 0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, -0.5]])
        elif centering == "A":
            # A-centered (relatively rare)
            return np.array([[1.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.0, -0.5, 0.5]])
        elif centering == "R":
            # Rhombohedral (based on a hexagonal conventional cell)
            return np.array(
                [[2 / 3, 1 / 3, 1 / 3], [-1 / 3, 1 / 3, 1 / 3], [-1 / 3, -2 / 3, 1 / 3]]
            )
        else:
            # Primitive / Simple lattices (P)
            return np.identity(3)

    def _apply_time_reversal_symmetry(self):
        """Append k → -k partners when mirroring is requested and inversion is absent.

        The spatial inversion rotation -I relates both ends independently of its
        real-space translation. The original decorated structure determines symmetry.
        Gamma is shared between the original and mirrored segments.

        Args:
            None: Use the current context or the analytical test fixture.
        Returns:
            None: Add explicitly mirrored nodes and segments once.
        Usage:
            kpath._apply_time_reversal_symmetry()
        """
        if not getattr(self, "include_mirrored_path", False) or not self.path:
            return
        dataset, _ = self._input_symmetry_dataset()
        inversion = -np.eye(3, dtype=int)
        if np.any(np.all(dataset.rotations == inversion, axis=(1, 2))):
            return

        # 1. Generate mirrored coordinates (Prime points)
        prime_points = {}
        for label, coord in self.points.items():
            if label == "GAMMA" or label.endswith("'"):
                continue
            prime_points[f"{label}'"] = [(0.0 if x == 0 else -x) for x in coord]

        # Merge prime points into the main points dictionary
        self.points.update(prime_points)

        # 2. Generate mirrored topological path segments
        mirrored_path = []
        for segment in list(self.path):
            if any(label.endswith("'") for label in segment):
                continue
            # Append Prime (') to all node labels except the invariant GAMMA point
            mirrored_segment = [lbl if lbl == "GAMMA" else f"{lbl}'" for lbl in segment]
            if mirrored_segment not in self.path:
                mirrored_path.append(mirrored_segment)

        # Extend the global path with the mirrored segments
        self.path.extend(mirrored_path)

    def _find_kpath(self) -> None:
        """Function: Route physical dimensionality and construct the path context.

        Args:
            None: Use validated constructor options and the source structure.
        Returns:
            None: Populate standardized structures, symmetry, points, and segments.
        Usage:
            kpath._find_kpath()
        """
        self.extended_bravais_type = None
        if self.dimension == 0:
            self.primitive_structure = self._initial_structure
            self.conventional_structure = self._initial_structure
            self.extended_bravais_type = "Molecule_0D"
            self.points = {"GAMMA": [0.0, 0.0, 0.0]}
            self.path = []
            return
        if self.dimension == 2:
            self._find_2d_kpath()
            return
        if self.dimension == 1:
            self._find_1d_kpath()
            return
        self.conventional_structure, symbol, number = self._standardize_conventional()
        if symbol == "aP":
            self.primitive_structure, self.extended_bravais_type = (
                self._get_triclinic_primitive_cell()
            )
            self.conventional_structure = self.primitive_structure.copy()
        else:
            self._get_primitive_from_conventional(symbol)
            parameters = self._get_cell_params(
                self.conventional_structure.lattice_vectors
            )
            self.extended_bravais_type = self._determine_extended_bravais_type(
                symbol, number, *parameters
            )
        solver = getattr(self, f"_{self.extended_bravais_type}_get_kpath", None)
        if solver is None:
            raise NotImplementedError(f"Unsupported Bravais type: {symbol}")
        solver()
        self._apply_time_reversal_symmetry()

    def _find_2d_kpath(self, tol: float = 1e-3) -> None:
        """Function: Classify the Gauss-reduced physical plane and generate its path.

        Args:
            tol (float): Relative length tolerance and angular tolerance in degrees.
        Returns:
            None: Store a plane-aligned cell and its correctly based 2D path.
        Usage:
            kpath._find_2d_kpath()
        """
        self.primitive_structure = self._low_dimensional_cell(2)
        self.conventional_structure = self.primitive_structure.copy()
        a, b, _, _, _, gamma = self._get_cell_params(
            self.primitive_structure.lattice_vectors
        )
        equal = abs(a - b) <= tol * max(a, b)
        if abs(gamma - 90) < tol:
            family = "Square" if equal else "Rectangular"
        elif equal and (abs(gamma - 60) < tol or abs(gamma - 120) < tol):
            family = "Hexagonal"
        elif equal:
            family = "Centered_Rectangular"
        else:
            family = "Oblique"
        self.extended_bravais_type = family + "_2D"
        getattr(self, "_" + self.extended_bravais_type.lower() + "_get_kpath")()
        self._apply_time_reversal_symmetry()

    def _find_1d_kpath(self) -> None:
        """Function: Align the periodic chain with the third direct lattice row.

        Args:
            None: Read the source geometry and estimated vacuum axes.
        Returns:
            None: Store the chain cell and Gamma-to-zone-boundary segment.
        Usage:
            kpath._find_1d_kpath()
        """
        self.primitive_structure = self._low_dimensional_cell(1)
        self.conventional_structure = self.primitive_structure.copy()
        self.extended_bravais_type = "Chain_1D"
        self.points = {"GAMMA": [0.0, 0.0, 0.0], "Z": [0.0, 0.0, 0.5]}
        self.path = [["GAMMA", "Z"]]
        self._apply_time_reversal_symmetry()

    # ==========================================================================
    # 2D BRAVAIS LATTICE SOLVERS (Inside KPath base class)
    # ==========================================================================

    def _square_2d_get_kpath(self) -> None:
        """Function: Square 2d get kpath.

        Args:
            None: Use the current context or the analytical test fixture.
        Returns:
            None: Populate fractional point coordinates and path topology.
        Usage:
            kpath._square_2d_get_kpath()
        """
        self.points = {
            "GAMMA": [0.0, 0.0, 0.0],
            "M": [0.5, 0.5, 0.0],
            "X": [0.5, 0.0, 0.0],
        }
        self.path = [["GAMMA", "X"], ["X", "M"], ["M", "GAMMA"]]

    def _rectangular_2d_get_kpath(self) -> None:
        """Function: Rectangular 2d get kpath.

        Args:
            None: Use the current context or the analytical test fixture.
        Returns:
            None: Populate fractional point coordinates and path topology.
        Usage:
            kpath._rectangular_2d_get_kpath()
        """
        self.points = {
            "GAMMA": [0.0, 0.0, 0.0],
            "S": [0.5, 0.5, 0.0],
            "X": [0.5, 0.0, 0.0],
            "Y": [0.0, 0.5, 0.0],
        }
        self.path = [
            ["GAMMA", "X"],
            ["X", "S"],
            ["S", "Y"],
            ["Y", "GAMMA"],
        ]

    def _hexagonal_2d_get_kpath(self) -> None:
        """Function: Hexagonal 2d get kpath.

        Args:
            None: Use the current context or the analytical test fixture.
        Returns:
            None: Populate fractional point coordinates and path topology.
        Usage:
            kpath._hexagonal_2d_get_kpath()
        """
        a, b, _, _, _, gamma = self._get_cell_params(
            self.primitive_structure.lattice_vectors
        )
        if gamma >= 90.0:
            self.points = {
                "GAMMA": [0.0, 0.0, 0.0],
                "K": [1.0 / 3.0, 1.0 / 3.0, 0.0],
                "M": [0.5, 0.0, 0.0],
            }
        else:
            self.points = {
                "GAMMA": [0.0, 0.0, 0.0],
                "K": [1.0 / 3.0, 2.0 / 3.0, 0.0],
                "M": [0.5, 0.5, 0.0],
            }
        self.path = [["GAMMA", "M"], ["M", "K"], ["K", "GAMMA"]]

    def _oblique_2d_get_kpath(self) -> None:
        """Function: Generate the oblique-plane path with explicit obtuse-axis mapping.

        Args:
            None: Use the primitive cell's first two plane vectors.
        Returns:
            None: Populate plane-fractional nodes and path segments.
        Usage:
            kpath._oblique_2d_get_kpath()
        """
        a, b, _, _, _, gamma = self._get_cell_params(
            self.primitive_structure.lattice_vectors
        )
        axis_sign = 1.0 if gamma <= 90 else -1.0
        cosine = abs(np.cos(np.radians(gamma)))
        sine_squared = 1.0 - cosine * cosine
        eta = (1.0 - a * cosine / b) / (2.0 * sine_squared)
        nu = 0.5 - eta * b * cosine / a
        self.points = {
            "GAMMA": [0, 0, 0],
            "X": [0.5, 0, 0],
            "H_1": [1 - eta, nu, 0],
            "C": [0.5, 0.5, 0],
            "H": [eta, 1 - nu, 0],
            "Y": [0, 0.5, 0],
        }
        self.points = {
            label: [float(x), float(axis_sign * y), float(z)]
            for label, (x, y, z) in self.points.items()
        }
        self.path = [
            ["GAMMA", "X"],
            ["X", "H_1"],
            ["H_1", "C"],
            ["C", "H"],
            ["H", "Y"],
            ["Y", "GAMMA"],
        ]

    def _centered_rectangular_2d_get_kpath(self) -> None:
        """Function: Restrict the rhombic primitive-plane path to inequivalent segments.

        Args:
            None: Use the equal-length in-plane primitive vectors.
        Returns:
            None: Populate centered-rectangular nodes and path topology.
        Usage:
            kpath._centered_rectangular_2d_get_kpath()
        """
        self._oblique_2d_get_kpath()
        self.path = [
            ["GAMMA", "X"],
            ["X", "H_1"],
            ["H_1", "C"],
            ["C", "H"],
            ["H", "GAMMA"],
        ]

    # ==========================================================================
    # --- MULTI-FORMAT EXPORTER & FLUENT API EXTENSIONS ---
    # ==========================================================================

    _KPATH_MAP: Dict[str, str] = {
        # --- DFT & Electronic Structure Packages ---
        "vasp": "_to_vasp_kpath",
        "vasp_explicit": "_to_vasp_explicit_kpath",
        "abacus": "_to_abacus_kpath",
        "qe": "_to_qe_kpath",
        "quantum_espresso": "_to_qe_kpath",
        "cp2k": "_to_cp2k_kpath",
        "castep": "_to_castep_kpath",
        "siesta": "_to_siesta_kpath",
        "abinit": "_to_abinit_kpath",
        "fhi_aims": "_to_fhi_aims_kpath",
        "aims": "_to_fhi_aims_kpath",
        "dftb_plus": "_to_dftb_plus_kpath",
        "dftbplus": "_to_dftb_plus_kpath",
        "openmx": "_to_openmx_kpath",
        "wien2k": "_to_wien2k_kpath",
        "crystal": "_to_crystal_kpath",
        "elk": "_to_elk_kpath",
        "exciting": "_to_exciting_kpath",
        "jdftx": "_to_jdftx_kpath",
        "bigdft": "_to_bigdft_kpath",
        "octopus": "_to_octopus_kpath",
        "rmg": "_to_rmg_kpath",
        "ams_band": "_to_ams_band_kpath",
        # --- Phonon & Thermal Transport Packages ---
        "phonopy": "_to_phonopy_kpath",
        "shengbte": "_to_shengbte_kpath",
        "tdep": "_to_tdep_kpath",
        "phono3py": "_to_phono3py_kpath",
        # --- GW / BSE / Excited State Packages ---
        "berkeleygw": "_to_berkeleygw_kpath",
        "bgw": "_to_berkeleygw_kpath",
        "yambo": "_to_yambo_kpath",
        "west": "_to_west_kpath",
        # --- Wannier, Topology & Transport Packages ---
        "wannier90": "_to_wannier90_kpath",
        "wanniertools": "_to_wanniertools_kpath",
        "atk": "_to_atk_kpath",
        "quantum_atk": "_to_atk_kpath",
        "kwant": "_to_kwant_kpath",
        "kite": "_to_kite_kpath",
        "wannierberri": "_to_wannierberri_kpath",
        "tb2j": "_to_tb2j_kpath",
        "rescu": "_to_rescu_kpath",
        "nanodcal": "_to_rescu_kpath",
        # --- Python Science & AI/ML Frameworks ---
        "pyscf": "_to_pyscf_kpath",
        "gpaw": "_to_gpaw_kpath",
        "ase": "_to_gpaw_kpath",
        "pymatgen": "_to_pymatgen_kpath",
        "deepks": "_to_deepks_kpath",
        "dpgen": "_to_deepks_kpath",
    }

    @staticmethod
    def _normalize_klabel(label: str) -> str:
        """Function: [Static Helper] Normalizes user or UI inputs containing Greek
            characters/subscripts (e.g., '', '') back to standardized internal ASCII
            keys (e.g., 'SIGMA_0', 'GAMMA').

        Args:
            label: High-symmetry label in ASCII or displayed Unicode form.
        Returns:
            str: Internal ASCII label for point lookup.
        Usage:
            kpath._normalize_klabel(label)
        """
        if not label:
            return ""

        greek_rev = {
            "\u0391": "ALPHA",
            "\u0392": "BETA",
            "\u0393": "GAMMA",
            "\u0394": "DELTA",
            "\u0395": "EPSILON",
            "\u0396": "ZETA",
            "\u0397": "ETA",
            "\u0398": "THETA",
            "\u0399": "IOTA",
            "\u039a": "KAPPA",
            "\u039b": "LAMBDA",
            "\u039c": "MU",
            "\u039d": "NU",
            "\u039e": "XI",
            "\u03a0": "PI",
            "\u03a1": "RHO",
            "\u03a3": "SIGMA",
            "\u03a4": "TAU",
            "\u03a5": "UPSILON",
            "\u03a6": "PHI",
            "\u03a7": "CHI",
            "\u03a8": "PSI",
            "\u03a9": "OMEGA",
        }
        sub_rev = {
            "\u2080": "0",
            "\u2081": "1",
            "\u2082": "2",
            "\u2083": "3",
            "\u2084": "4",
            "\u2085": "5",
            "\u2086": "6",
            "\u2087": "7",
            "\u2088": "8",
            "\u2089": "9",
            "\u2093": "x",
            "\u2095": "h",
            "\u2090": "a",
        }

        first_char = greek_rev.get(label[0], label[0])
        subs = [sub_rev.get(ch, ch) for ch in label[1:]]
        sub_str = "".join(subs)

        if sub_str:
            return (
                f"{first_char}_{sub_str}"
                if "_" not in first_char
                else f"{first_char}{sub_str}"
            )
        return first_char

    def get_basis_data(self, basis: str = "standard") -> Dict[str, Any]:
        """Describe the reference and output reciprocal bases without mutating the path.

        Args:
            basis: 'standard' uses the path primitive. 'input' uses the original cell.
        Returns:
            Owned lists for the direct row lattices in angstrom and output reciprocal
            rows in inverse angstrom. The fractional map acts on a column triple:
            $q_{out}=A_{in}R^T A_{std}^{-1}q_{std}$ in input mode, where $R$ rotates
            input Cartesian columns to the standardized frame. Includes the volume
            ratio and whether the input is a supercell of the reference.
        Raises:
            ValueError: Unknown basis.
        Usage:
            kpath.get_basis_data("input")
        """
        if basis not in ("standard", "input"):
            raise ValueError("K-path basis must be standard or input.")
        standard = np.asarray(self.primitive_structure.lattice_vectors)
        original = np.asarray(self._initial_structure.lattice_vectors)
        output = original if basis == "input" else standard
        transform = (
            original @ self._cartesian_rotation.T @ np.linalg.inv(standard)
            if basis == "input" else np.eye(3)
        )
        ratio = abs(np.linalg.det(original) / np.linalg.det(standard))
        metadata = {
            "basis": basis,
            "standard_lattice_angstrom": standard.tolist(),
            "output_lattice_angstrom": output.tolist(),
            "reciprocal_inv_angstrom": (2.0 * np.pi * np.linalg.inv(output).T).tolist(),
            "standard_to_output_fractional": transform.tolist(),
            "input_to_standard_volume_ratio": float(ratio),
            "input_is_supercell": bool(round(ratio) >= 2 and abs(ratio - round(ratio)) < 1e-5),
        }
        if getattr(self, "periodic_axes", None) is not None:
            metadata["periodic_axes"] = list(self.periodic_axes)
        return metadata

    def project_bulk_points(self, miller: Tuple[int, int, int]) -> Dict[str, Any]:
        """Map bulk path points and primitive bulk TRIM onto an input-cell surface.

        Args:
            miller: Three signed Miller indices in the input direct-lattice basis,
                each between -1000 and 1000. At least one must be nonzero.
        Returns:
            dict: Surface direct and reciprocal rows, and surface equivalence
                groups with their bulk labels and fractions. Surface fractions
                represent the reciprocal primitive parallelogram in [0, 1).
                Cartesian coordinates include original bulk points, raw planar
                projections and first-zone representatives, in inverse angstroms.
        Raises:
            ValueError: For an invalid surface or a path with dimension other than 3.
        Usage:
            report = KPath(structure, dimension=3).project_bulk_points((1, 1, 1))
        """
        if self.dimension != 3:
            raise ValueError("Surface projection requires a 3D bulk path.")
        indices = np.asarray(miller)
        if (indices.shape != (3,) or indices.dtype.kind not in "iu"
                or not np.any(indices) or np.any(indices < -1000)
                or np.any(indices > 1000)):
            raise ValueError("Supply three Miller indices in [-1000,1000], not all zero.")

        return self._project_bulk_points(indices, self.get_basis_data("input"))

    def _project_bulk_points(self, indices, basis):
        from ..geometry.cell_geometry import CellGeometry
        from ..geometry.lattice_matching import _reduce

        rows = CellGeometry._get_transformation_matrix(indices, 1, False)[:2]
        direct = rows @ np.asarray(basis["output_lattice_angstrom"])
        dual = 2 * np.pi * np.linalg.solve(direct @ direct.T, direct)
        transform = np.asarray(basis["standard_to_output_fractional"])
        bulk_dual = np.asarray(basis["reciprocal_inv_angstrom"])
        u, v = _reduce(dual, np.eye(2, dtype=np.int64))[0]
        if v @ v < u @ u:
            u, v = v, u
        short_norm = u @ u
        perpendicular = v - ((v @ u) / short_norm) * u
        tolerance = 1e-8
        groups = []
        representatives = []

        # The phase s = U q_in evaluates k on the two in-plane direct rows.
        # Taking s modulo integers groups equal points of the surface BZ.
        trim = [
            ("TRIM_" + "".join(map(str, bits)), "trim", np.array(bits) * 0.5)
            for bits in itertools.product((0, 1), repeat=3)
        ]
        for label, kind, point in trim + [
            (label, "path", np.asarray(point)) for label, point in self.points.items()
        ]:
            input_point = transform @ point
            unwrapped = rows @ input_point
            phase = unwrapped % 1
            phase[(phase < tolerance) | (1 - phase < tolerance)] = 0
            for index, reference in enumerate(representatives):
                delta = phase - reference
                if np.max(np.abs(delta - np.rint(delta))) <= tolerance:
                    break
            else:
                index = len(groups)
                representatives.append(phase)
                cell_point = phase @ dual
                bottom = math.floor((cell_point @ perpendicular) / (perpendicular @ perpendicular))
                closest = cell_point
                # In a Gauss-reduced basis only the two bracketing long-vector
                # shifts can be closest. Remove the nearest short shift for each.
                for j in (bottom, bottom + 1):
                    residual = cell_point - j * v
                    trial = residual - np.rint((residual @ u) / short_norm) * u
                    if trial @ trial < closest @ closest:
                        closest = trial
                groups.append({
                    "id": index + 1,
                    "surface_fractional": phase.tolist(),
                    "surface_cartesian_inv_angstrom": closest.tolist(),
                    "bulk_points": [],
                })
            groups[index]["bulk_points"].append({
                "label": label, "kind": kind,
                "bulk_standard_fractional": point.tolist(),
                "bulk_input_fractional": input_point.tolist(),
                "bulk_cartesian_inv_angstrom": (input_point @ bulk_dual).tolist(),
                "projected_cartesian_inv_angstrom": (unwrapped @ dual).tolist(),
            })
        return {
            "miller": indices.tolist(), "surface_direct_angstrom": direct.tolist(),
            "surface_reciprocal_inv_angstrom": dual.tolist(), "surface_points": groups,
        }

    def get_segment_data(
        self, segments: Optional[List[Tuple[str, str]]] = None, kspacing: float = 0.03,
        *, basis: str = "standard",
    ) -> List[Dict[str, Any]]:
        """Function: Public API: Evaluates high-symmetry k-point node pairs, normalizes
            labels, and calculates segment sampling counts based on reciprocal Cartesian
            distances and 2*pi normalized k-spacing resolution.

        Args:
            segments: Optional independent pairs of high-symmetry point labels.
            kspacing: Positive maximum reciprocal spacing in 2*pi/angstrom units.
            basis: 'standard' or 'input'. Mapping leaves labels, order and counts intact.
        Returns:
            list[dict]: Fractional endpoints, display labels, and endpoint-inclusive
                counts: max(5, ceil(length_A_inv / (2*pi*kspacing)) + 1).
                The interior inserted-point count is num_pts - 2.
        Usage:
            kpath.get_segment_data(segments, kspacing)
        """
        if basis not in ("standard", "input"):
            raise ValueError("K-path basis must be standard or input.")
        if not np.isfinite(kspacing) or kspacing <= 0:
            raise ValueError("kspacing must be finite and positive.")
        if segments is not None:
            raw_pairs = segments
        elif hasattr(self, "path") and self.path:
            raw_pairs = self.path
        else:
            raw_pairs = []

        # Determine reciprocal basis matrix: B = 2*pi * (A^-1)^T
        target_struct = self.primitive_structure or self._initial_structure
        if target_struct and hasattr(target_struct, "lattice_vectors"):
            real_lattice = np.array(target_struct.lattice_vectors, dtype=np.float64)
            rec_matrix = 2.0 * np.pi * np.linalg.inv(real_lattice).T
        else:
            rec_matrix = np.eye(3)

        parsed_data = []
        for pair in raw_pairs:
            if len(pair) != 2:
                raise ValueError("Every path segment must contain exactly two labels.")
            start_raw, end_raw = pair[0], pair[1]
            start_key = self._normalize_klabel(start_raw)
            end_key = self._normalize_klabel(end_raw)

            # Fallback lookup for direct ASCII labels
            if start_key not in self.points and start_raw in self.points:
                start_key = start_raw
            if end_key not in self.points and end_raw in self.points:
                end_key = end_raw

            if start_key not in self.points or end_key not in self.points:
                raise KeyError(
                    f"K-point pair ({start_raw}, {end_raw}) "
                    f"resolved as ({start_key}, {end_key}) "
                    "not found in the calculated map. "
                    f"Available points: {list(self.points)}"
                )

            s_frac = np.array(self.points[start_key], dtype=np.float64)
            e_frac = np.array(self.points[end_key], dtype=np.float64)

            if (s_frac.shape != (3,) or e_frac.shape != (3,) or
                    not np.isfinite(s_frac).all() or not np.isfinite(e_frac).all()):
                raise ValueError("Path endpoints must be finite coordinate triples.")
            s_cart = np.dot(s_frac, rec_matrix)
            e_cart = np.dot(e_frac, rec_matrix)

            # Calculate Cartesian Euclidean distance in reciprocal space (unit:
            # 1/Angstrom)
            dist = np.linalg.norm(e_cart - s_cart)
            if dist == 0:
                raise ValueError("A path segment must have nonzero length.")

            # Both dist and effective_spacing are in Angstrom^-1. The input
            # kspacing is in 2*pi/Angstrom; convert it exactly once.
            effective_spacing = kspacing * 2.0 * np.pi
            intervals = int(np.ceil(dist / effective_spacing))
            pts = max(5, intervals + 1)

            parsed_data.append(
                {
                    "start_label": start_key,
                    "end_label": end_key,
                    "start_unicode": self._format_klabel(start_key),
                    "end_unicode": self._format_klabel(end_key),
                    "start_frac": s_frac,
                    "end_frac": e_frac,
                    "num_pts": pts,
                }
            )

        if basis == "input":
            transform = np.asarray(self.get_basis_data(basis)["standard_to_output_fractional"])
            for segment in parsed_data:
                segment["start_frac"] = transform @ segment["start_frac"]
                segment["end_frac"] = transform @ segment["end_frac"]
        return parsed_data

    # Retain private alias for backwards compatibility with internal handlers
    _parse_segment_data = get_segment_data

    # --------------------------------------------------------------------------
    # Format-Specific Private Exporter Handlers (context: dict)
    # --------------------------------------------------------------------------

    def _to_vasp_kpath(self, context: dict) -> str:
        """Function: Serializes K-Path into standard VASP Line-mode KPOINTS format.

        Args:
            context: Evaluated fractional endpoints, sampling counts, and export
                options.
        Returns:
            str: Software-format path text using fractional reciprocal coordinates.
        Usage:
            kpath._to_vasp_kpath(context)
        """
        segments_data = context["segments_data"]
        # VASP Line-mode uses max segment points for line 2 count
        max_pts = max(seg["num_pts"] for seg in segments_data) if segments_data else 20
        lines = [
            f"KPATH generated for VASP (k-spacing={context['kspacing']:.3f})",
            f"{max_pts}",
            "Line-mode",
            "Reciprocal",
        ]
        for seg in segments_data:
            s, e = seg["start_frac"], seg["end_frac"]
            lines.append(
                f"  {s[0]:12.8f} {s[1]:12.8f} {s[2]:12.8f}  ! {seg['start_label']}"
            )
            lines.append(
                f"  {e[0]:12.8f} {e[1]:12.8f} {e[2]:12.8f}  ! {seg['end_label']}"
            )
            lines.append("")
        return "\n".join(lines)

    def _to_vasp_explicit_kpath(self, context: dict) -> str:
        """Function: Serializes an explicit band path for VASP NSCF calculations.
            Hybrid workflows require vasp_hybrid with a weighted SCF mesh.

        Args:
            context: Evaluated fractional endpoints, sampling counts, and export
                options.
        Returns:
            str: Software-format path text using fractional reciprocal coordinates.
        Usage:
            kpath._to_vasp_explicit_kpath(context)
        """
        segments_data = context["segments_data"]
        total_pts = sum(seg["num_pts"] for seg in segments_data)
        lines = [
            (
                f"Explicit band path for NSCF (not an integration mesh) "
                f"(k-spacing={context['kspacing']:.3f})"
            ),
            f"{total_pts}",
            "Reciprocal",
        ]
        for seg in segments_data:
            s, e, pts = seg["start_frac"], seg["end_frac"], seg["num_pts"]
            for i in range(pts):
                t = i / (pts - 1) if pts > 1 else 0.0
                k_pt = (1 - t) * s + t * e
                lbl = (
                    f" ! {seg['start_label']}"
                    if i == 0
                    else (f" ! {seg['end_label']}" if i == pts - 1 else "")
                )
                lines.append(
                    f"  {k_pt[0]:12.8f} {k_pt[1]:12.8f} {k_pt[2]:12.8f}  1.0{lbl}"
                )
        return "\n".join(lines)

    def _to_abacus_kpath(self, context: dict) -> str:
        """Function: Serialize the path in abacus representation.

        Args:
            context (dict): Evaluated segment coordinates, counts, and export options.
        Returns:
            str: Serialized coordinates with all segment endpoints retained.
        Usage:
            text = kpath._to_abacus_kpath(context)
        """
        segments = context["segments_data"]
        nodes = []
        for index, segment in enumerate(segments):
            nodes.append(
                (segment["start_frac"], segment["num_pts"] - 1, segment["start_label"])
            )
            connected = index + 1 < len(segments) and np.allclose(
                segment["end_frac"],
                segments[index + 1]["start_frac"],
                atol=1e-12,
                rtol=0,
            )
            if not connected:
                nodes.append((segment["end_frac"], 1, segment["end_label"]))
        lines = ["K_POINTS", str(len(nodes)), "Line"]
        for point, count, label in nodes:
            lines.append(" ".join(f"{x:.12f}" for x in point) + f" {count} # {label}")
        return "\n".join(lines)

    def _to_qe_kpath(self, context: dict) -> str:
        """Function: Serializes K-Path into Quantum ESPRESSO K_POINTS {crystal_b} cards
            handling segment jumps.

        Args:
            context: Evaluated fractional endpoints, sampling counts, and export
                options.
        Returns:
            str: Software-format path text using fractional reciprocal coordinates.
        Usage:
            kpath._to_qe_kpath(context)
        """
        segments_data = context["segments_data"]
        if not segments_data:
            return "K_POINTS {crystal_b}\n0"

        # Build contiguous node list with jump indicators
        qe_nodes = []
        for i, seg in enumerate(segments_data):
            qe_nodes.append((seg["start_frac"], seg["num_pts"] - 1, seg["start_label"]))
            # Check if current segment end connects to next segment start
            is_last = i == len(segments_data) - 1
            next_starts_here = not is_last and np.allclose(
                seg["end_frac"], segments_data[i + 1]["start_frac"], atol=1e-12, rtol=0
            )
            if is_last or not next_starts_here:
                # Terminal or jump point: assign 0 steps to indicate endpoint/break
                qe_nodes.append(
                    (seg["end_frac"], 0 if not is_last else 1, seg["end_label"])
                )

        lines = ["K_POINTS {crystal_b}", f"{len(qe_nodes)}"]
        for frac, pts, label in qe_nodes:
            lines.append(
                f"  {frac[0]:12.8f} {frac[1]:12.8f} {frac[2]:12.8f} {pts:<4d} ! {label}"
            )
        return "\n".join(lines)

    def _to_cp2k_kpath(self, context: dict) -> str:
        """Function: Serializes K-Path into CP2K &BAND_STRUCTURE input blocks with
            separate
            &KPOINT_SET blocks.

        Args:
            context: Evaluated fractional endpoints, sampling counts, and export
                options.
        Returns:
            str: Software-format path text using fractional reciprocal coordinates.
        Usage:
            kpath._to_cp2k_kpath(context)
        """
        segments_data = context["segments_data"]
        lines = ["&BAND_STRUCTURE"]
        for seg in segments_data:
            s, e, pts = seg["start_frac"], seg["end_frac"], seg["num_pts"]
            lines.extend(
                [
                    "  &KPOINT_SET",
                    (
                        f"    SPECIAL_POINT {seg['start_label']:<10} {s[0]:.6f} "
                        f"{s[1]:.6f} {s[2]:.6f}"
                    ),
                    (
                        f"    SPECIAL_POINT {seg['end_label']:<10} {e[0]:.6f} "
                        f"{e[1]:.6f} {e[2]:.6f}"
                    ),
                    f"    NPOINTS {pts}",
                    "  &END KPOINT_SET",
                ]
            )
        lines.append("&END BAND_STRUCTURE")
        return "\n".join(lines)

    def _to_castep_kpath(self, context: dict) -> str:
        """Function: Serialize the path in castep representation.

        Args:
            context (dict): Evaluated segment coordinates, counts, and export options.
        Returns:
            str: Serialized coordinates with all segment endpoints retained.
        Usage:
            text = kpath._to_castep_kpath(context)
        """
        lines = ["%BLOCK BS_KPOINT_PATH"]
        previous = None
        for segment in context["segments_data"]:
            start, end = segment["start_frac"], segment["end_frac"]
            connected = previous is not None and np.allclose(
                previous, start, atol=1e-12, rtol=0
            )
            if previous is not None and not connected:
                lines.append("BREAK")
            if not connected:
                lines.append(" ".join(f"{x:.12f}" for x in start))
            lines.append(" ".join(f"{x:.12f}" for x in end))
            previous = end
        lines.extend(
            [
                "%ENDBLOCK BS_KPOINT_PATH",
                f"BS_KPOINT_PATH_SPACING {context['kspacing'] * 2*np.pi:.12f} 1/ang",
            ]
        )
        return "\n".join(lines)

    def _to_siesta_kpath(self, context: dict) -> str:
        """Function: Serializes K-Path into SIESTA %block BandLines format.

        Args:
            context: Evaluated fractional endpoints, sampling counts, and export
                options.
        Returns:
            str: Software-format path text using fractional reciprocal coordinates.
        Usage:
            kpath._to_siesta_kpath(context)
        """
        points, _, _ = _sample_path(context["segments_data"])
        lines = ["BandLinesScale ReciprocalLatticeVectors", "%block BandPoints"]
        lines.extend("  " + " ".join(format(float(v), ".17g") for v in point)
                     for point in points)
        lines.append("%endblock BandPoints")
        return "\n".join(lines)

    def _to_abinit_kpath(self, context: dict) -> str:
        """Function: Serialize the path in abinit representation.

        Args:
            context (dict): Evaluated segment coordinates, counts, and export options.
        Returns:
            str: Serialized coordinates with all segment endpoints retained.
        Usage:
            text = kpath._to_abinit_kpath(context)
        """
        segments = context["segments_data"]
        points, _, breaks = _sample_path(segments)
        if breaks or not segments:
            lines = [
                "# Explicit NSCF path; discontinuities contain no interpolated points.",
                "kptopt 0",
                f"nkpt {len(points)}",
                "kpt",
            ]
            lines.extend(" ".join(f"{x:.12f}" for x in point) for point in points)
            if len(points):
                lines.append("wtk " + " ".join(["1"] * len(points)))
        else:
            nodes = [segments[0]["start_frac"]] + [seg["end_frac"] for seg in segments]
            lines = [f"kptopt {-len(segments)}", "kptbounds"]
            lines.extend(" ".join(f"{x:.12f}" for x in point) for point in nodes)
            lines.append(
                "ndivk " + " ".join(str(seg["num_pts"] - 1) for seg in segments)
            )
        return "\n".join(lines)

    def _to_fhi_aims_kpath(self, context: dict) -> str:
        """Function: Serializes K-Path into FHI-aims control.in output band cards.

        Args:
            context: Evaluated fractional endpoints, sampling counts, and export
                options.
        Returns:
            str: Software-format path text using fractional reciprocal coordinates.
        Usage:
            kpath._to_fhi_aims_kpath(context)
        """
        segments_data = context["segments_data"]
        lines = ["# FHI-aims control.in K-Path"]
        for seg in segments_data:
            s, e, pts = seg["start_frac"], seg["end_frac"], seg["num_pts"]
            lines.append(
                f"output band {s[0]:.6f} {s[1]:.6f} {s[2]:.6f} "
                f"{e[0]:.6f} {e[1]:.6f} {e[2]:.6f} {pts} "
                f"{seg['start_label']} {seg['end_label']}"
            )
        return "\n".join(lines)

    def _to_dftb_plus_kpath(self, context: dict) -> str:
        """Function: Serialize the path in dftb_plus representation.

        Args:
            context (dict): Evaluated segment coordinates, counts, and export options.
        Returns:
            str: Serialized coordinates with all segment endpoints retained.
        Usage:
            text = kpath._to_dftb_plus_kpath(context)
        """
        segments = context["segments_data"]
        lines = ["KPointsAndWeights = Klines {"]
        previous = None
        for segment in segments:
            start, end = segment["start_frac"], segment["end_frac"]
            if previous is None or not np.allclose(previous, start, atol=1e-12, rtol=0):
                lines.append(
                    "  1 "
                    + " ".join(f"{x:.12f}" for x in start)
                    + " # "
                    + segment["start_label"]
                )
            lines.append(
                f"  {segment['num_pts'] - 1} "
                + " ".join(f"{x:.12f}" for x in end)
                + " # "
                + segment["end_label"]
            )
            previous = end
        lines.append("}")
        return "\n".join(lines)

    def _to_openmx_kpath(self, context: dict) -> str:
        """Function: Serializes K-Path into OpenMX Band.kpath block.

        Args:
            context: Evaluated fractional endpoints, sampling counts, and export
                options.
        Returns:
            str: Software-format path text using fractional reciprocal coordinates.
        Usage:
            kpath._to_openmx_kpath(context)
        """
        segments_data = context["segments_data"]
        lines = [f"Band.kpath  {len(segments_data)}"]
        lines.append("<Band.kpath")
        for seg in segments_data:
            s, e, pts = seg["start_frac"], seg["end_frac"], seg["num_pts"]
            lines.append(
                f"  {pts}  {s[0]:.6f} {s[1]:.6f} {s[2]:.6f}  "
                f"{e[0]:.6f} {e[1]:.6f} {e[2]:.6f}  "
                f"{seg['start_label']} {seg['end_label']}"
            )
        lines.append("Band.kpath>")
        return "\n".join(lines)

    def _to_wien2k_kpath(self, context: dict) -> str:
        """Function: Serializes K-Path into WIEN2k case.klist_band formatted unrolled
            k-points.

        Args:
            context: Evaluated fractional endpoints, sampling counts, and export
                options.
        Returns:
            str: Software-format path text using fractional reciprocal coordinates.
        Usage:
            kpath._to_wien2k_kpath(context)
        """
        segments_data = context["segments_data"]
        lines = ["WIEN2k case.klist_band generated by KPath Engine"]
        denominator = 10000
        for seg in segments_data:
            s, e, pts = seg["start_frac"], seg["end_frac"], seg["num_pts"]
            for i in range(pts):
                t = i / (pts - 1) if pts > 1 else 0.0
                k_pt = (1 - t) * s + t * e
                ix, iy, iz = (
                    int(round(k_pt[0] * denominator)),
                    int(round(k_pt[1] * denominator)),
                    int(round(k_pt[2] * denominator)),
                )
                tag = (
                    f"{seg['start_label']:<10}"
                    if i == 0
                    else (f"{seg['end_label']:<10}" if i == pts - 1 else " " * 10)
                )
                lines.append(f"{tag}{ix:10d}{iy:10d}{iz:10d}{denominator:10d}      1.0")
        lines.append("END")
        return "\n".join(lines)

    def _to_crystal_kpath(self, context: dict) -> str:
        """Function: Serializes K-Path into CRYSTAL .d12 BAND block with shrinking
            factors.

        Args:
            context: Evaluated fractional endpoints, sampling counts, and export
                options.
        Returns:
            str: Software-format path text using fractional reciprocal coordinates.
        Usage:
            kpath._to_crystal_kpath(context)
        """
        segments_data = context["segments_data"]
        shrink = 1000
        lines = [
            "BAND",
            "K-Path Generated by KPath Engine",
            f"{len(segments_data)} {shrink}",
        ]
        for seg in segments_data:
            s, e = seg["start_frac"], seg["end_frac"]
            lines.append(
                f"  {int(round(s[0]*shrink))} {int(round(s[1]*shrink))} "
                f"{int(round(s[2]*shrink))} "
                f"{int(round(e[0]*shrink))} {int(round(e[1]*shrink))} "
                f"{int(round(e[2]*shrink))} # "
                f"{seg['start_label']} -> {seg['end_label']}"
            )
        lines.append("END")
        return "\n".join(lines)

    def _to_elk_kpath(self, context: dict) -> str:
        """Function: Serialize the path in elk representation.

        Args:
            context (dict): Evaluated segment coordinates, counts, and export options.
        Returns:
            str: Serialized coordinates with all segment endpoints retained.
        Usage:
            text = kpath._to_elk_kpath(context)
        """
        segments = context["segments_data"]
        _, _, breaks = _sample_path(segments)
        if breaks:
            raise ValueError(
                (
                    "Elk plot1d requires one continuous path; export each branch "
                    "separately."
                )
            )
        if not segments:
            raise ValueError("Elk plot1d requires a nonempty path.")
        nodes = [segments[0]["start_frac"]] + [seg["end_frac"] for seg in segments]
        count = max(seg["num_pts"] - 1 for seg in segments) * len(segments) + 1
        lines = ["plot1d", f"{len(nodes)} {count}"]
        lines.extend(" ".join(f"{x:.12f}" for x in point) for point in nodes)
        return "\n".join(lines)

    def _to_exciting_kpath(self, context: dict) -> str:
        """Function: Serializes K-Path into EXCITING XML <bandstructure> block.

        Args:
            context: Evaluated fractional endpoints, sampling counts, and export
                options.
        Returns:
            str: Software-format path text using fractional reciprocal coordinates.
        Usage:
            kpath._to_exciting_kpath(context)
        """
        segments_data = context["segments_data"]
        lines = ["<bandstructure>", "  <plot1d>"]
        for seg in segments_data:
            s, e, pts = seg["start_frac"], seg["end_frac"], seg["num_pts"]
            lines.append(f'    <path steps="{pts}">')
            lines.append(
                (
                    f'      <point coord="{s[0]:.6f} {s[1]:.6f} {s[2]:.6f}" '
                    f'label="{seg["start_label"]}"/>'
                )
            )
            lines.append(
                (
                    f'      <point coord="{e[0]:.6f} {e[1]:.6f} {e[2]:.6f}" '
                    f'label="{seg["end_label"]}"/>'
                )
            )
            lines.append("    </path>")
        lines.extend(["  </plot1d>", "</bandstructure>"])
        return "\n".join(lines)

    def _to_jdftx_kpath(self, context: dict) -> str:
        """Function: Serialize the path in jdftx representation.

        Args:
            context (dict): Evaluated segment coordinates, counts, and export options.
        Returns:
            str: Serialized coordinates with all segment endpoints retained.
        Usage:
            text = kpath._to_jdftx_kpath(context)
        """
        points, labels, breaks = _sample_path(context["segments_data"])
        lines = [
            "# Explicit fractional reciprocal path for a fixed-density calculation.",
            "# Path breaks after indices (zero based): " + repr(breaks),
        ]
        for index, point in enumerate(points):
            lines.append(
                "kpoint "
                + " ".join(f"{x:.12f}" for x in point)
                + " 1.0 # "
                + labels.get(index, "")
            )
        return "\n".join(lines)

    def _to_bigdft_kpath(self, context: dict) -> str:
        """Function: Serializes K-Path into BigDFT YAML Dict kpt_path structure.

        Args:
            context: Evaluated fractional endpoints, sampling counts, and export
                options.
        Returns:
            str: Software-format path text using fractional reciprocal coordinates.
        Usage:
            kpath._to_bigdft_kpath(context)
        """
        segments_data = context["segments_data"]
        lines = ["# BigDFT YAML K-Path", "kpt_path:"]
        for seg in segments_data:
            s, e = seg["start_frac"], seg["end_frac"]
            lines.append(
                f"  - [{s[0]:.6f}, {s[1]:.6f}, {s[2]:.6f}]  # {seg['start_label']}"
            )
            lines.append(
                f"  - [{e[0]:.6f}, {e[1]:.6f}, {e[2]:.6f}]  # {seg['end_label']}"
            )
        return "\n".join(lines)

    def _to_octopus_kpath(self, context: dict) -> str:
        """Function: Serialize the path in octopus representation.

        Args:
            context (dict): Evaluated segment coordinates, counts, and export options.
        Returns:
            str: Serialized coordinates with all segment endpoints retained.
        Usage:
            text = kpath._to_octopus_kpath(context)
        """
        points, labels, breaks = _sample_path(context["segments_data"])
        lines = [
            "# Explicit sampling preserves disconnected segments.",
            "# Path breaks after indices (zero based): " + repr(breaks),
            "%KPointsReduced",
        ]
        for index, point in enumerate(points):
            lines.append(
                "  1.0 | "
                + " | ".join(f"{x:.12f}" for x in point)
                + " # "
                + labels.get(index, "")
            )
        lines.append("%")
        return "\n".join(lines)

    def _to_rmg_kpath(self, context: dict) -> str:
        """Function: Serializes K-Path into RMG real-space kpoint_path block.

        Args:
            context: Evaluated fractional endpoints, sampling counts, and export
                options.
        Returns:
            str: Software-format path text using fractional reciprocal coordinates.
        Usage:
            kpath._to_rmg_kpath(context)
        """
        segments_data = context["segments_data"]
        lines = ['kpoint_path = """']
        for seg in segments_data:
            s, e, pts = seg["start_frac"], seg["end_frac"], seg["num_pts"]
            lines.append(
                (
                    f"  {s[0]:.6f} {s[1]:.6f} {s[2]:.6f} {e[0]:.6f} {e[1]:.6f} "
                    f"{e[2]:.6f} {pts} {seg['start_label']} {seg['end_label']}"
                )
            )
        lines.append('"""')
        return "\n".join(lines)

    def _to_ams_band_kpath(self, context: dict) -> str:
        """Function: Serializes K-Path into AMS BAND Kspace Path definition.

        Args:
            context: Evaluated fractional endpoints, sampling counts, and export
                options.
        Returns:
            str: Software-format path text using fractional reciprocal coordinates.
        Usage:
            kpath._to_ams_band_kpath(context)
        """
        segments_data = context["segments_data"]
        lines = ["Kspace", "  Path"]
        for seg in segments_data:
            s, e = seg["start_frac"], seg["end_frac"]
            lines.append(f"    {seg['start_label']} {s[0]:.6f} {s[1]:.6f} {s[2]:.6f}")
            lines.append(f"    {seg['end_label']} {e[0]:.6f} {e[1]:.6f} {e[2]:.6f}")
        lines.extend(["  End", "End"])
        return "\n".join(lines)

    def _to_phonopy_kpath(self, context: dict) -> str:
        """Function: Serialize the path in phonopy representation.

        Args:
            context (dict): Evaluated segment coordinates, counts, and export options.
        Returns:
            str: Serialized coordinates with all segment endpoints retained.
        Usage:
            text = kpath._to_phonopy_kpath(context)
        """
        segments = context["segments_data"]
        pairs, labels = [], []
        for segment in segments:
            points = np.concatenate((segment["start_frac"], segment["end_frac"]))
            pairs.append(" ".join(f"{x:.12f}" for x in points))
            labels.extend((segment["start_label"], segment["end_label"]))
        count = max((segment["num_pts"] for segment in segments), default=5)
        return "\n".join(
            [
                "# Fractional reciprocal coordinates; each pair is a separate branch.",
                "BAND = " + ", ".join(pairs),
                "BAND_LABELS = " + " ".join(labels),
                f"BAND_POINTS = {count}",
            ]
        )

    def _to_shengbte_kpath(self, context: dict) -> str:
        """Function: Serializes K-Path into ShengBTE BTE.qpoints format.

        Args:
            context: Evaluated fractional endpoints, sampling counts, and export
                options.
        Returns:
            str: Software-format path text using fractional reciprocal coordinates.
        Usage:
            kpath._to_shengbte_kpath(context)
        """
        segments_data = context["segments_data"]
        lines = [f"{len(segments_data)}  # Number of q-path segments"]
        for seg in segments_data:
            s, e, pts = seg["start_frac"], seg["end_frac"], seg["num_pts"]
            lines.append(
                (
                    f"  {s[0]:.6f} {s[1]:.6f} {s[2]:.6f}  {e[0]:.6f} {e[1]:.6f} "
                    f"{e[2]:.6f}  {pts}"
                )
            )
        return "\n".join(lines)

    def _to_tdep_kpath(self, context: dict) -> str:
        """Function: Serialize the path in tdep representation.

        Args:
            context (dict): Evaluated segment coordinates, counts, and export options.
        Returns:
            str: Serialized coordinates with all segment endpoints retained.
        Usage:
            text = kpath._to_tdep_kpath(context)
        """
        segments = context["segments_data"]
        count = max((segment["num_pts"] for segment in segments), default=5)
        lines = ["CUSTOM", str(count), str(len(segments))]
        for segment in segments:
            values = np.concatenate((segment["start_frac"], segment["end_frac"]))
            lines.append(
                " ".join(f"{x:.12f}" for x in values)
                + f" {segment['start_label']} {segment['end_label']}"
            )
        return "\n".join(lines)

    def _to_phono3py_kpath(self, context: dict) -> str:
        """Function: Serialize the path in phono3py representation.

        Args:
            context (dict): Evaluated segment coordinates, counts, and export options.
        Returns:
            str: Serialized coordinates with all segment endpoints retained.
        Usage:
            text = kpath._to_phono3py_kpath(context)
        """
        return self._to_phonopy_kpath(context)

    def _to_berkeleygw_kpath(self, context: dict) -> str:
        """Function: Serialize the path in berkeleygw representation.

        Args:
            context (dict): Evaluated segment coordinates, counts, and export options.
        Returns:
            str: Serialized coordinates with all segment endpoints retained.
        Usage:
            text = kpath._to_berkeleygw_kpath(context)
        """
        points, labels, breaks = _sample_path(context["segments_data"])
        lines = [
            "# Fractional reciprocal k-point list for the BerkeleyGW workflow.",
            "# Path breaks after indices (zero based): " + repr(breaks),
            "begin kpoints",
        ]
        for index, point in enumerate(points):
            lines.append(
                " ".join(f"{x:.12f}" for x in point) + " 1.0 # " + labels.get(index, "")
            )
        lines.append("end")
        return "\n".join(lines)

    def _to_yambo_kpath(self, context: dict) -> str:
        """Function: Serializes K-Path into Yambo yambo.in QPkrange / BSEKPointPath
            syntax.

        Args:
            context: Evaluated fractional endpoints, sampling counts, and export
                options.
        Returns:
            str: Software-format path text using fractional reciprocal coordinates.
        Usage:
            kpath._to_yambo_kpath(context)
        """
        segments_data = context["segments_data"]
        lines = ["% BSKptL"]
        for seg in segments_data:
            s, e = seg["start_frac"], seg["end_frac"]
            lines.append(
                f"  {s[0]:.4f} | {s[1]:.4f} | {s[2]:.4f} | # {seg['start_label']}"
            )
            lines.append(
                f"  {e[0]:.4f} | {e[1]:.4f} | {e[2]:.4f} | # {seg['end_label']}"
            )
        lines.append("%")
        return "\n".join(lines)

    def _to_west_kpath(self, context: dict) -> str:
        """Function: Serializes K-Path into WEST GW west.in configuration format.

        Args:
            context: Evaluated fractional endpoints, sampling counts, and export
                options.
        Returns:
            str: Software-format path text using fractional reciprocal coordinates.
        Usage:
            kpath._to_west_kpath(context)
        """
        segments_data = context["segments_data"]
        lines = ["# WEST GW K-Path", "WEST_kpoints {"]
        for seg in segments_data:
            s, pts = seg["start_frac"], seg["num_pts"]
            lines.append(
                f"  {s[0]:.6f} {s[1]:.6f} {s[2]:.6f} {pts} # {seg['start_label']}"
            )
        lines.append("}")
        return "\n".join(lines)

    def _to_wannier90_kpath(self, context: dict) -> str:
        """Function: Serializes K-Path into Wannier90 .win begin kpoint_path block.

        Args:
            context: Evaluated fractional endpoints, sampling counts, and export
                options.
        Returns:
            str: Software-format path text using fractional reciprocal coordinates.
        Usage:
            kpath._to_wannier90_kpath(context)
        """
        segments_data = context["segments_data"]
        lines = ["begin kpoint_path"]
        for seg in segments_data:
            s, e = seg["start_frac"], seg["end_frac"]
            lines.append(
                (
                    f"  {seg['start_label']} {s[0]:.6f} {s[1]:.6f} {s[2]:.6f}  "
                    f"{seg['end_label']} {e[0]:.6f} {e[1]:.6f} {e[2]:.6f}"
                )
            )
        lines.append("end kpoint_path")
        return "\n".join(lines)

    def _to_wanniertools_kpath(self, context: dict) -> str:
        """Function: Serialize the path in wanniertools representation.

        Args:
            context (dict): Evaluated segment coordinates, counts, and export options.
        Returns:
            str: Serialized coordinates with all segment endpoints retained.
        Usage:
            text = kpath._to_wanniertools_kpath(context)
        """
        segments = context["segments_data"]
        lines = ["KPATH_BULK", str(len(segments))]
        for segment in segments:
            start = " ".join(f"{x:.12f}" for x in segment["start_frac"])
            end = " ".join(f"{x:.12f}" for x in segment["end_frac"])
            lines.append(
                f"{segment['start_label']} {start} {segment['end_label']} {end}"
            )
        return "\n".join(lines)

    def _to_atk_kpath(self, context: dict) -> str:
        """Function: Serializes K-Path into Quantum ATK NanoLab Python script syntax.

        Args:
            context: Evaluated fractional endpoints, sampling counts, and export
                options.
        Returns:
            str: Software-format path text using fractional reciprocal coordinates.
        Usage:
            kpath._to_atk_kpath(context)
        """
        segments_data = context["segments_data"]
        lines = ["# Quantum ATK BandRoute script", "band_route = ["]
        for seg in segments_data:
            s, e = seg["start_frac"], seg["end_frac"]
            lines.append(
                (
                    f"    ([{s[0]:.4f}, {s[1]:.4f}, {s[2]:.4f}], [{e[0]:.4f}, "
                    f"{e[1]:.4f}, {e[2]:.4f}], '{seg['start_label']}', "
                    f"'{seg['end_label']}'),"
                )
            )
        lines.append("]")
        return "\n".join(lines)

    def _to_kwant_kpath(self, context: dict) -> str:
        """Function: Serializes K-Path into Kwant continuous segment tuple list with
            interpolation steps.

        Args:
            context: Evaluated fractional endpoints, sampling counts, and export
                options.
        Returns:
            str: Software-format path text using fractional reciprocal coordinates.
        Usage:
            kpath._to_kwant_kpath(context)
        """
        segments_data = context["segments_data"]
        lines = [
            "import numpy as np",
            "",
            "# Kwant K-Path segment tuples: (start, end, pts, label_start, label_end)",
            "k_segments = [",
        ]
        for seg in segments_data:
            s, e, pts = seg["start_frac"], seg["end_frac"], seg["num_pts"]
            lines.append(
                (
                    f"    (np.array([{s[0]:.6f}, {s[1]:.6f}, {s[2]:.6f}]), "
                    f"np.array([{e[0]:.6f}, {e[1]:.6f}, {e[2]:.6f}]), {pts}, "
                    f"'{seg['start_label']}', '{seg['end_label']}'),"
                )
            )
        lines.append("]")
        return "\n".join(lines)

    def _to_kite_kpath(self, context: dict) -> str:
        """Function: Serializes K-Path into KITE tight-binding path configuration.

        Args:
            context: Evaluated fractional endpoints, sampling counts, and export
                options.
        Returns:
            str: Software-format path text using fractional reciprocal coordinates.
        Usage:
            kpath._to_kite_kpath(context)
        """
        segments_data = context["segments_data"]
        lines = ["# KITE Tight-Binding Path", "k_segments = ["]
        for seg in segments_data:
            s, e, pts = seg["start_frac"], seg["end_frac"], seg["num_pts"]
            lines.append(
                (
                    f"    ('{seg['start_label']}', [{s[0]:.4f}, {s[1]:.4f}, "
                    f"{s[2]:.4f}], '{seg['end_label']}', [{e[0]:.4f}, {e[1]:.4f}, "
                    f"{e[2]:.4f}], {pts}),"
                )
            )
        lines.append("]")
        return "\n".join(lines)

    def _to_wannierberri_kpath(self, context: dict) -> str:
        """Function: Serialize the path in wannierberri representation.

        Args:
            context (dict): Evaluated segment coordinates, counts, and export options.
        Returns:
            str: Serialized coordinates with all segment endpoints retained.
        Usage:
            text = kpath._to_wannierberri_kpath(context)
        """
        points, labels, breaks = _sample_path(context["segments_data"])
        lines = [
            "import wannierberri as wberri",
            "",
            "def build_wannierberri_path(system):",
            "    return wberri.Path(",
            "        system=system,",
            "        k_list=" + repr(points.tolist()) + ",",
            "        labels=" + repr(labels) + ",",
            "        breaks=" + repr(breaks) + ",",
            "    )",
        ]
        return "\n".join(lines)

    def _to_tb2j_kpath(self, context: dict) -> str:
        """Function: Serialize the path in tb2j representation.

        Args:
            context (dict): Evaluated segment coordinates, counts, and export options.
        Returns:
            str: Serialized coordinates with all segment endpoints retained.
        Usage:
            text = kpath._to_tb2j_kpath(context)
        """
        segments = context["segments_data"]
        nodes, breaks = [], []
        previous = None
        for segment in segments:
            start = segment["start_frac"]
            if previous is None or not np.allclose(previous, start, atol=1e-12, rtol=0):
                if nodes:
                    breaks.append(len(nodes) - 1)
                nodes.append((segment["start_label"], start.tolist()))
            nodes.append((segment["end_label"], segment["end_frac"].tolist()))
            previous = segment["end_frac"]
        return "\n".join(
            [
                "# Fractional reciprocal path nodes for a TB2J workflow.",
                "kpath = " + repr(nodes),
                "kpath_breaks = " + repr(breaks),
            ]
        )

    def _to_rescu_kpath(self, context: dict) -> str:
        """Function: Serialize the path in rescu representation.

        Args:
            context (dict): Evaluated segment coordinates, counts, and export options.
        Returns:
            str: Serialized coordinates with all segment endpoints retained.
        Usage:
            text = kpath._to_rescu_kpath(context)
        """
        lines = [
            "% Fractional reciprocal nodes; fourth column is outgoing point count.",
            "kpath = [",
        ]
        for segment in context["segments_data"]:
            for key, count in (("start_frac", segment["num_pts"] - 1), ("end_frac", 1)):
                lines.append(
                    "  " + " ".join(f"{x:.12f}" for x in segment[key]) + f" {count};"
                )
        lines.append("];")
        lines.append("% Each pair of rows is one independent path segment.")
        return "\n".join(lines)

    def _to_pyscf_kpath(self, context: dict) -> str:
        """Function: Serialize the path in pyscf representation.

        Args:
            context (dict): Evaluated segment coordinates, counts, and export options.
        Returns:
            str: Serialized coordinates with all segment endpoints retained.
        Usage:
            text = kpath._to_pyscf_kpath(context)
        """
        points, labels, breaks = _sample_path(context["segments_data"])
        lines = [
            "import numpy as np",
            "",
            "kpath_labels = " + repr(labels),
            "kpath_breaks = " + repr(breaks),
            "",
            "def build_pyscf_kpath(cell):",
            "    kpts_frac = np.array("
            + repr(points.tolist())
            + ", dtype=float).reshape(-1, 3)",
            "    return kpts_frac, cell.get_abs_kpts(kpts_frac)",
        ]
        return "\n".join(lines)

    def _to_gpaw_kpath(self, context: dict) -> str:
        """Function: Serialize the path in gpaw representation.

        Args:
            context (dict): Evaluated segment coordinates, counts, and export options.
        Returns:
            str: Serialized coordinates with all segment endpoints retained.
        Usage:
            text = kpath._to_gpaw_kpath(context)
        """
        segments = context["segments_data"]
        points, labels, breaks = _sample_path(segments)
        raw_labels = list(
            dict.fromkeys(
                label
                for seg in segments
                for label in (seg["start_label"], seg["end_label"])
            )
        )
        aliases = {label: f"K{index}" for index, label in enumerate(raw_labels)}
        special_points = {}
        parts = []
        previous = None
        for segment in segments:
            start, end = segment["start_label"], segment["end_label"]
            special_points[aliases[start]] = segment["start_frac"].tolist()
            special_points[aliases[end]] = segment["end_frac"].tolist()
            connected = previous is not None and np.allclose(
                previous, segment["start_frac"], atol=1e-12, rtol=0
            )
            if connected:
                parts[-1] += aliases[end]
            else:
                parts.append(aliases[start] + aliases[end])
            previous = segment["end_frac"]
        lattice = self.primitive_structure.lattice_vectors.tolist()
        lines = [
            "import numpy as np",
            "from ase.dft.kpoints import BandPath",
            "",
            "label_map = " + repr({alias: raw for raw, alias in aliases.items()}),
            "special_points = " + repr(special_points),
            "kpts = np.array("
            + repr(points.tolist())
            + ", dtype=float).reshape(-1, 3)",
            "path_breaks = " + repr(breaks),
            "bandpath = BandPath(",
            "    cell=" + repr(lattice) + ",",
            "    path=" + repr(",".join(parts)) + ",",
            "    kpts=kpts, special_points=special_points,",
            ")",
        ]
        return "\n".join(lines)

    def _to_pymatgen_kpath(self, context: dict) -> str:
        """Function: Serializes K-Path into complete pymatgen HighSymmKPath dict payload
            with all special points.

        Args:
            context: Evaluated fractional endpoints, sampling counts, and export
                options.
        Returns:
            str: Software-format path text using fractional reciprocal coordinates.
        Usage:
            kpath._to_pymatgen_kpath(context)
        """
        segments_data = context["segments_data"]
        kpoints_dict = {}
        path_list = []
        for seg in segments_data:
            kpoints_dict[seg["start_label"]] = seg["start_frac"].tolist()
            kpoints_dict[seg["end_label"]] = seg["end_frac"].tolist()
            path_list.append([seg["start_label"], seg["end_label"]])

        lines = [
            "# Pymatgen HighSymmKPath complete payload",
            "kpath_dict = {",
            f"    'kpoints': {kpoints_dict},",
            f"    'path': {path_list}",
            "}",
        ]
        return "\n".join(lines)

    def _to_deepks_kpath(self, context: dict) -> str:
        """Function: Serializes K-Path into DeepKS / DP-GEN sys_kpoints reference
            configuration.

        Args:
            context: Evaluated fractional endpoints, sampling counts, and export
                options.
        Returns:
            str: Software-format path text using fractional reciprocal coordinates.
        Usage:
            kpath._to_deepks_kpath(context)
        """
        segments_data = context["segments_data"]
        lines = ["# DeepKS / DP-GEN band reference path configuration"]
        for seg in segments_data:
            s, e, pts = seg["start_frac"], seg["end_frac"], seg["num_pts"]
            lines.append(
                f"{seg['start_label']:<8} {s[0]:.6f} {s[1]:.6f} {s[2]:.6f}  "
                f"{seg['end_label']:<8} {e[0]:.6f} {e[1]:.6f} {e[2]:.6f}  {pts}"
            )
        return "\n".join(lines)

    # --------------------------------------------------------------------------
    # Public Serialization Dispatcher & Package Exporters
    # --------------------------------------------------------------------------

    def export_kpath(
        self,
        format: str = "vasp",
        kspacing: float = 0.03,
        segments: Optional[List[Tuple[str, str]]] = None,
        *,
        scf_kpoints=None,
        scf_lattice=None,
        basis: str = "standard",
    ) -> str:
        """Function: Evaluates and serializes K-Path text via dynamic method reflection
            dispatch.

        Args:
            format: Target software format key or supported alias.
            kspacing: Positive maximum reciprocal spacing in 2*pi/angstrom units.
            segments: Optional independent pairs of high-symmetry point labels.
            scf_kpoints: Optional Nx4 fractional SCF points and integration weights.
            scf_lattice: Associated row lattice in angstrom, required for vasp_hybrid.
            basis: 'standard' or 'input'. SCF coordinates use the selected basis.
        Returns:
            str: Serialized selected path in the requested representation.
        Usage:
            kpath.export_kpath(format, kspacing, segments)
        """
        from .kpath_exports import EXTRA_FORMATS, render

        fmt_key = format.lower().strip()
        method_name = self._KPATH_MAP.get(fmt_key) or f"_to_{fmt_key}_kpath"
        if fmt_key not in EXTRA_FORMATS and not hasattr(self, method_name):
            raise ValueError(f"Unsupported K-Path format '{format}'.")
        model = self._initial_structure if basis == "input" else self.primitive_structure
        context = {
            "segments_data": self._parse_segment_data(segments, kspacing, basis=basis),
            "kspacing": kspacing,
            "bravais_type": getattr(self, "extended_bravais_type", "N/A"),
            "dimension": getattr(self, "dimension", 3),
            "format": fmt_key,
            "lattice": np.asarray(model.lattice_vectors),
            "structure": model.to_dict(),
            "scf_kpoints": scf_kpoints,
            "scf_lattice": scf_lattice,
        }
        if not context["segments_data"]:
            raise ValueError("A band-path export requires at least one path segment.")
        context["points"], context["labels"], context["breaks"] = _sample_path(
            context["segments_data"]
        )
        if fmt_key == "vasp_opt":
            return self._to_vasp_kpath(context)
        if fmt_key in EXTRA_FORMATS:
            text = render(context)
            if fmt_key == "json" and basis == "input":
                document = json.loads(text)
                document["basis_metadata"] = self.get_basis_data(basis)
                text = json.dumps(document, indent=2, ensure_ascii=False) + "\n"
            return text
        return getattr(self, method_name)(context)

    @classmethod
    def from_exchange_json(cls, text):
        """Function: Restore a portable path without symmetrization.
        Args: text: Atomkit k-path JSON v1. Returns: KPath in the recorded basis.
        Usage: KPath.from_exchange_json(text).
        """
        data = json.loads(text)
        if data.get("schema") != "atomkit.kpath" or data.get("version") != 1:
            raise ValueError("Unsupported k-path exchange schema.")
        lattice = np.asarray(data["lattice_angstrom"], dtype=float)
        if (
            lattice.shape != (3, 3)
            or not np.isfinite(lattice).all()
            or abs(np.linalg.det(lattice)) < 1e-12
        ):
            raise ValueError("Invalid exchange lattice.")
        points, pairs = {}, []
        for seg in data["segments"]:
            for side in ("start", "end"):
                label, point = seg[side + "_label"], np.asarray(
                    seg[side + "_frac"], dtype=float
                )
                if (
                    not isinstance(label, str)
                    or not label
                    or point.shape != (3,)
                    or not np.isfinite(point).all()
                ):
                    raise ValueError("Invalid exchange endpoint.")
                if label in points and not np.array_equal(points[label], point):
                    raise ValueError("Conflicting exchange labels.")
                points[label] = point
            pairs.append((seg["start_label"], seg["end_label"]))
        if not pairs:
            raise ValueError("Empty exchange path.")
        from canvas.geometry.structures import Structure

        obj = cls(
            Structure.from_dict(data["structure"]),
            dimension=data["dimension"],
            primitive_reduction=False,
        )
        if not np.array_equal(obj.primitive_structure.lattice_vectors, lattice):
            raise ValueError("Exchange structure and reciprocal basis disagree.")
        obj._initial_structure = obj.primitive_structure
        obj.points, obj.path = points, pairs
        obj.dimension = data["dimension"]
        obj.extended_bravais_type = "exchange"
        from .kpath_exports import exchange

        spacing = data["kspacing_2pi_per_angstrom"]
        segs = obj.get_segment_data(kspacing=spacing)
        samples, labels, breaks = _sample_path(segs)
        expected = exchange(
            {
                "points": samples,
                "labels": labels,
                "breaks": breaks,
                "segments_data": segs,
                "lattice": lattice,
                "kspacing": spacing,
                "dimension": obj.dimension,
                "structure": data["structure"],
            }
        )
        for field in (
            "fractional",
            "cartesian_inv_angstrom",
            "reciprocal_inv_angstrom",
            "distance_inv_angstrom",
        ):
            actual = np.asarray(data[field], dtype=float)
            wanted = np.asarray(expected[field])
            if actual.shape != wanted.shape or not np.allclose(
                actual, wanted, atol=1e-12, rtol=1e-12
            ):
                raise ValueError(f"Inconsistent exchange {field}.")
        if data["break_after"] != breaks or data["labels"] != {
            str(k): v for k, v in labels.items()
        }:
            raise ValueError("Inconsistent exchange labels or breaks.")
        if [s["num_pts"] for s in data["segments"]] != [s["num_pts"] for s in segs]:
            raise ValueError("Inconsistent exchange sample counts.")
        return obj

    @classmethod
    def get_export_filename(cls, format):
        """Function: Resolve the artifact name. Args: format key. Returns: filename.
        Usage: KPath.get_export_filename("vasp").
        """
        from .kpath_exports import filename

        aliases = {"quantum_espresso": "qe", "ase": "gpaw", "aims": "fhi_aims"}
        return filename(aliases.get(format.lower().strip(), format.lower().strip()))

    @classmethod
    def get_export_catalog(cls):
        """Function: Return export capabilities. Args: None. Returns: format records.
        Usage: KPath.get_export_catalog().
        """
        from .kpath_exports import catalog

        return catalog(cls.get_supported_formats())

    def export_bundle(
        self,
        format: str = "vasp",
        kspacing: float = 0.03,
        segments: Optional[List[Tuple[str, str]]] = None,
        *,
        scf_kpoints=None,
        scf_lattice=None,
        basis: str = "standard",
    ) -> Tuple[str, bytes]:
        """Function: Package the path with a genuinely serialized primitive structure.

        Args:
            format (str): Target path format or supported alias.
            kspacing (float): Positive maximum spacing in 2*pi/angstrom units.
            basis: Reciprocal basis of the exported path and paired structure.
            segments (list[tuple[str, str]] | None): Optional independent path segments.
        Returns:
            tuple[str, bytes]: Archive filename and in-memory ZIP bytes. A complete JSON
                structure is used for workflows without a native structure writer;
                serialization failures propagate rather than becoming fake input files.
        Usage:
            filename, archive_bytes = kpath.export_bundle("vasp")
        """
        from canvas.geometry.io.structure_writer import StructureWriter

        fmt = format.lower().strip()
        kpath_text = self.export_kpath(
            format=fmt,
            kspacing=kspacing,
            segments=segments,
            scf_kpoints=scf_kpoints,
            scf_lattice=scf_lattice,
            basis=basis,
        )
        aliases = {
            "vasp_explicit": "vasp",
            "vasp_opt": "vasp",
            "vasp_hybrid": "vasp",
            "quantum_espresso": "qe",
            "fhi_aims": "fhi-aims",
            "aims": "fhi-aims",
            "dftb_plus": "dftbplus",
            "phonopy": "vasp",
            "phono3py": "vasp",
            "tdep": "vasp",
            "shengbte": "vasp",
            "gpaw": "ase",
            "pymatgen": "json",
            "wannierberri": "json",
        }
        structure_format = aliases.get(fmt, fmt)
        if structure_format not in StructureWriter._format_writers:
            structure_format = "json"
        stream = io.StringIO()
        output_model = self._initial_structure if basis == "input" else self.primitive_structure
        StructureWriter(output_model).write(stream, format=structure_format)
        structure_filename = StructureWriter.get_default_filename(structure_format)
        kpath_filename = self.get_export_filename(fmt)
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr(kpath_filename, kpath_text)
            prefix = "INPUT_" if basis == "input" else "PRIMITIVE_"
            archive.writestr(prefix + structure_filename, stream.getvalue())
        return f"kpath_{fmt}_bundle.zip", buffer.getvalue()

    def to_file(
        self,
        format: str = "vasp",
        kspacing: float = 0.03,
        segments: Optional[List[Tuple[str, str]]] = None,
        bundle: bool = False,
        filename: Optional[str] = None,
        *,
        scf_kpoints=None,
        scf_lattice=None,
        basis: str = "standard",
    ) -> str:
        """Function: High-level Fluent API method to export K-Path or full calculation
            package directly to disk.

        Args:
            format: Target software format key or supported alias.
            kspacing: Positive maximum reciprocal spacing in 2*pi/angstrom units.
            basis: Reciprocal basis of the exported path and paired structure.
            segments: Optional independent pairs of high-symmetry point labels.
            bundle: Whether to package the path and primitive structure in a ZIP
                archive.
            filename: Input or output filesystem path for this operation.
        Returns:
            str: The output filename after successful serialization.
        Usage:
            kpath.to_file(format, kspacing, segments, bundle, filename)
        """
        if bundle:
            zip_name, zip_bytes = self.export_bundle(
                format=format,
                kspacing=kspacing,
                segments=segments,
                scf_kpoints=scf_kpoints,
                scf_lattice=scf_lattice,
                basis=basis,
            )
            output_path = filename or zip_name
            with open(output_path, "wb") as f:
                f.write(zip_bytes)
            print(f"[INFO] Packaged bundle successfully saved to '{output_path}'")
            return output_path
        else:
            kpath_text = self.export_kpath(
                format=format,
                kspacing=kspacing,
                segments=segments,
                scf_kpoints=scf_kpoints,
                scf_lattice=scf_lattice,
                basis=basis,
            )
            output_path = filename or self.get_export_filename(format)
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(kpath_text)
            print(f"[INFO] K-Path successfully saved to '{output_path}'")
            return output_path

    # ==========================================================================
    # --- DYNAMIC MATHEMATICAL ENGINES (Low-Symmetry Systems) ---
    # Strictly translated from Fortran subroutines.
    # All lattice parameters (a, b, c, alpha, beta, gamma) are derived from
    # the standardized CONVENTIONAL cell to match the exact mathematical
    # context of the original SeeK-path and VASPKIT logic.
    # ==========================================================================

    def _get_cell_params(self, lattice):
        """Function: Extracts lengths and angles (in degrees) from a row-major 3x3
            matrix.

        Args:
            lattice: Real-space row lattice vectors in angstroms.
        Returns:
            tuple[float, ...]: Lengths a, b, c and angles alpha, beta, gamma in degrees.
        Usage:
            kpath._get_cell_params(lattice)
        """
        import numpy as np

        lattice = np.asarray(lattice, dtype=float)
        if (
            lattice.shape != (3, 3)
            or not np.all(np.isfinite(lattice))
            or np.linalg.matrix_rank(lattice) != 3
        ):
            raise ValueError(
                "Cell parameters require a finite nonsingular row lattice."
            )
        a_vec, b_vec, c_vec = lattice[0], lattice[1], lattice[2]
        a = np.linalg.norm(a_vec)
        b = np.linalg.norm(b_vec)
        c = np.linalg.norm(c_vec)
        # Prevent numerical errors in arccos
        clip = lambda val: max(min(val, 1.0), -1.0)
        alpha = np.degrees(np.arccos(clip(np.dot(b_vec, c_vec) / (b * c))))
        beta = np.degrees(np.arccos(clip(np.dot(a_vec, c_vec) / (a * c))))
        gamma = np.degrees(np.arccos(clip(np.dot(a_vec, b_vec) / (a * b))))
        return a, b, c, alpha, beta, gamma

    # --------------------------------------------------------------------------
    # 1. Triclinic (aP)
    # Note: Dynamic lattice reduction is handled upstream. Coordinates are fixed.
    # --------------------------------------------------------------------------
    def _aP_get_kpath(self):
        """Function: K-path solver for Triclinic (aP) lattices following SC2010/Seekpath
            standards. Since Triclinic lattices possess no centering (P), the
            conventional cell is identical to the primitive cell. The high-symmetry
            points correspond to the 8 Time-Reversal Invariant Momenta (TRIM) at the
            zone boundaries.

        Args:
            None: Use the current context or the analytical test fixture.
        Returns:
            None: Populate fractional point coordinates and path topology.
        Usage:
            kpath._aP_get_kpath()
        """
        # Define high-symmetry points (Fractional coordinates in reciprocal space)
        self.points = {
            "GAMMA": [0.0, 0.0, 0.0],
            "X": [0.5, 0.0, 0.0],
            "Y": [0.0, 0.5, 0.0],
            "Z": [0.0, 0.0, 0.5],
            "L": [0.5, 0.5, 0.0],
            "M": [0.0, 0.5, 0.5],
            "N": [0.5, 0.0, 0.5],
            "R": [0.5, 0.5, 0.5],
        }

        # Define the standard topological path segments for Triclinic systems
        self.path = [
            ["X", "GAMMA"],
            ["GAMMA", "Y"],
            ["L", "GAMMA"],
            ["GAMMA", "Z"],
            ["N", "GAMMA"],
            ["GAMMA", "M"],
            ["R", "GAMMA"],
        ]

    def _aP2_get_kpath(self):
        """Function: Ap2 get kpath.

        Args:
            None: Use the current context or the analytical test fixture.
        Returns:
            None: Populate fractional point coordinates and path topology.
        Usage:
            kpath._aP2_get_kpath()
        """
        self.points = {
            "GAMMA": [0.0, 0.0, 0.0],
            "Z": [0.0, 0.0, 0.5],
            "Y": [0.0, 0.5, 0.0],
            "X": [0.5, 0.0, 0.0],
            "V": [0.5, 0.5, 0.0],
            "U": [0.5, 0.0, 0.5],
            "T": [0.0, 0.5, 0.5],
            "R": [0.5, 0.5, 0.5],
        }
        self.path = [
            ["GAMMA", "X"],
            ["Y", "GAMMA"],
            ["GAMMA", "Z"],
            ["R", "GAMMA"],
            ["GAMMA", "T"],
            ["U", "GAMMA"],
            ["GAMMA", "V"],
        ]

    def _aP3_get_kpath(self):
        """Function: Ap3 get kpath.

        Args:
            None: Use the current context or the analytical test fixture.
        Returns:
            None: Populate fractional point coordinates and path topology.
        Usage:
            kpath._aP3_get_kpath()
        """
        self.points = {
            "GAMMA": [0.0, 0.0, 0.0],
            "Z": [0.0, 0.0, 0.5],
            "Y": [0.0, 0.5, 0.0],
            "Y_2": [0.0, -0.5, 0.0],
            "X": [0.5, 0.0, 0.0],
            "V_2": [0.5, -0.5, 0.0],
            "U_2": [-0.5, 0.0, 0.5],
            "T_2": [0.0, -0.5, 0.5],
            "R_2": [-0.5, -0.5, 0.5],
        }
        self.path = [
            ["GAMMA", "X"],
            ["Y", "GAMMA"],
            ["GAMMA", "Z"],
            ["R_2", "GAMMA"],
            ["GAMMA", "T_2"],
            ["U_2", "GAMMA"],
            ["GAMMA", "V_2"],
        ]

    # --------------------------------------------------------------------------
    # 2. Monoclinic (mP, mC)
    # --------------------------------------------------------------------------
    def _mP1_get_kpath(self):
        """Function: Mp1 get kpath.

        Args:
            None: Use the current context or the analytical test fixture.
        Returns:
            None: Populate fractional point coordinates and path topology.
        Usage:
            kpath._mP1_get_kpath()
        """
        import numpy as np

        lattice = np.array(self.conventional_structure.lattice_vectors)
        a, b, c, _, beta, _ = self._get_cell_params(lattice)
        cos_b = np.cos(np.radians(beta))
        sin_b = np.sin(np.radians(beta))

        Y = (1.0 + a / c * cos_b) / (2.0 * sin_b**2)
        N = 0.5 + Y * c * cos_b / a

        self.points = {
            "GAMMA": [0.0, 0.0, 0.0],
            "Z": [0.0, 0.5, 0.0],
            "B": [0.0, 0.0, 0.5],
            "B_2": [0.0, 0.0, -0.5],
            "Y": [0.5, 0.0, 0.0],
            "Y_2": [-0.5, 0.0, 0.0],
            "C": [0.5, 0.5, 0.0],
            "C_2": [-0.5, 0.5, 0.0],
            "D": [0.0, 0.5, 0.5],
            "D_2": [0.0, 0.5, -0.5],
            "A": [-0.5, 0.0, 0.5],
            "E": [-0.5, 0.5, 0.5],
            "H": [-Y, 0.0, 1.0 - N],
            "H_2": [-1.0 + Y, 0.0, N],
            "H_4": [-Y, 0.0, -N],
            "M": [-Y, 0.5, 1.0 - N],
            "M_2": [-1.0 + Y, 0.5, N],
            "M_4": [-Y, 0.5, -N],
        }
        self.path = [
            ["GAMMA", "Z"],
            ["Z", "D"],
            ["D", "B"],
            ["B", "GAMMA"],
            ["GAMMA", "A"],
            ["A", "E"],
            ["E", "Z"],
            ["Z", "C_2"],
            ["C_2", "Y_2"],
            ["Y_2", "GAMMA"],
        ]

    def _mC1_get_kpath(self):
        """Function: Mc1 get kpath.

        Args:
            None: Use the current context or the analytical test fixture.
        Returns:
            None: Populate fractional point coordinates and path topology.
        Usage:
            kpath._mC1_get_kpath()
        """
        import numpy as np

        lattice = np.array(self.conventional_structure.lattice_vectors)
        a, b, c, _, beta, _ = self._get_cell_params(lattice)
        cos_b = np.cos(np.radians(beta))
        sin_b = np.sin(np.radians(beta))

        Z = (2.0 + a / c * cos_b) / (4.0 * sin_b**2)
        H = 0.5 - 2.0 * Z * c * cos_b / a
        S = 0.75 - b**2 / (4.0 * a**2 * sin_b**2)
        P = S - (0.75 - S) * a * cos_b / c

        self.points = {
            "GAMMA": [0.0, 0.0, 0.0],
            "Y_2": [-0.5, 0.5, 0.0],
            "Y_4": [0.5, -0.5, 0.0],
            "A": [0.0, 0.0, 0.5],
            "M_2": [-0.5, 0.5, 0.5],
            "V": [0.5, 0.0, 0.0],
            "V_2": [0.0, 0.5, 0.0],
            "L_2": [0.0, 0.5, 0.5],
            "C": [1.0 - S, 1.0 - S, 0.0],
            "C_2": [-1.0 + S, S, 0.0],
            "C_4": [S, -1.0 + S, 0.0],
            "D": [-1.0 + P, P, 0.5],
            "D_2": [1.0 - P, 1.0 - P, 0.5],
            "E": [-1.0 + Z, 1.0 - Z, 1.0 - H],
            "E_2": [-Z, Z, H],
            "E_4": [Z, -Z, 1.0 - H],
        }
        self.path = [
            ["GAMMA", "C"],
            ["C_2", "Y_2"],
            ["Y_2", "GAMMA"],
            ["GAMMA", "M_2"],
            ["M_2", "D"],
            ["D_2", "A"],
            ["A", "GAMMA"],
            ["L_2", "GAMMA"],
            ["GAMMA", "V_2"],
        ]

    def _mC2_get_kpath(self):
        """Function: Mc2 get kpath.

        Args:
            None: Use the current context or the analytical test fixture.
        Returns:
            None: Populate fractional point coordinates and path topology.
        Usage:
            kpath._mC2_get_kpath()
        """
        import numpy as np

        lattice = np.array(self.conventional_structure.lattice_vectors)
        a, b, c, _, beta, _ = self._get_cell_params(lattice)
        cos_b = np.cos(np.radians(beta))
        sin_b = np.sin(np.radians(beta))

        # []:  Setyawan-Curtarolo (SC2010)
        #  ATOMKIT/VASPKIT  Fortran
        Z = (a**2 / b**2 + (1.0 + a / c * cos_b) / sin_b**2) / 4.0
        M = (1.0 + a**2 / b**2) / 4.0
        D = -a * c * cos_b / (2.0 * b**2)
        X = 0.5 - 2.0 * Z * c * cos_b / a
        P = 1.0 + Z - 2.0 * M
        S = X - 2.0 * D

        self.points = {
            "GAMMA": [0.0, 0.0, 0.0],
            "Y": [0.5, 0.5, 0.0],
            "A": [0.0, 0.0, 0.5],
            "M": [0.5, 0.5, 0.5],
            "V_2": [0.0, 0.5, 0.0],
            "L_2": [0.0, 0.5, 0.5],
            "F": [-1.0 + P, 1.0 - P, 1.0 - S],
            "F_2": [1.0 - P, P, S],
            "F_4": [P, 1.0 - P, 1.0 - S],
            "H": [-Z, Z, X],
            "H_2": [Z, 1.0 - Z, 1.0 - X],
            "H_4": [Z, -Z, 1.0 - X],
            "G": [-M, M, D],
            "G_2": [M, 1.0 - M, -D],
            "G_4": [M, -M, -D],
            "G_6": [1.0 - M, M, D],
        }
        self.path = [
            ["GAMMA", "Y"],
            ["Y", "M"],
            ["M", "A"],
            ["A", "GAMMA"],
            ["L_2", "GAMMA"],
            ["GAMMA", "V_2"],
        ]

    def _mC3_get_kpath(self):
        """Function: K-path solver for Base-Centered Monoclinic (mC3) lattices. Provides
            only the fundamental path. Time-reversal symmetry mapping is delegated to
            the global interceptor.

        Args:
            None: Use the current context or the analytical test fixture.
        Returns:
            None: Populate fractional point coordinates and path topology.
        Usage:
            kpath._mC3_get_kpath()
        """
        import numpy as np

        lattice = np.array(self.conventional_structure.lattice_vectors)
        a, b, c, _, beta, _ = self._get_cell_params(lattice)
        cos_b = np.cos(np.radians(beta))
        sin_b = np.sin(np.radians(beta))
        # Rigorous math based on Setyawan-Curtarolo standard (SC2010)
        Z = (a**2 / b**2 + (1.0 + a / c * cos_b) / sin_b**2) / 4.0

        R = 1.0 - Z * b**2 / a**2
        E = 0.5 - 2.0 * Z * c * cos_b / a
        F = E / 2.0 + a**2 / (4.0 * b**2) + a * c * cos_b / (2.0 * b**2)
        U = 2.0 * F - Z
        W = c / (2.0 * a * cos_b) * (1.0 - 4.0 * U + a**2 * sin_b**2 / b**2)
        D = -0.25 + W / 2.0 - Z * c * cos_b / a
        # 1. Define standard base points
        self.points = {
            "GAMMA": [0.0, 0.0, 0.0],
            "Y": [0.5, 0.5, 0.0],
            "A": [0.0, 0.0, 0.5],
            "M_2": [-0.5, 0.5, 0.5],
            "V": [0.5, 0.0, 0.0],
            "V_2": [0.0, 0.5, 0.0],
            "L_2": [0.0, 0.5, 0.5],
            "I": [-1.0 + R, R, 0.5],
            "I_2": [1.0 - R, 1.0 - R, 0.5],
            "K": [-U, U, W],
            "K_2": [-1.0 + U, 1.0 - U, 1.0 - W],
            "K_4": [1.0 - U, U, W],
            "H": [-Z, Z, E],
            "H_2": [Z, 1.0 - Z, 1.0 - E],
            "H_4": [Z, -Z, 1.0 - E],
            "N": [-F, F, D],
            "N_2": [F, 1.0 - F, -D],
            "N_4": [F, -F, -D],
            "N_6": [1.0 - F, F, D],
        }

        # 2. Define the standard topological path segments
        self.path = [
            ["GAMMA", "A"],
            ["A", "I_2"],
            ["I", "M_2"],
            ["M_2", "GAMMA"],
            ["GAMMA", "Y"],
            ["L_2", "GAMMA"],
            ["GAMMA", "V_2"],
        ]

    # --------------------------------------------------------------------------
    # 3. Orthorhombic Face-Centered (oF)
    # --------------------------------------------------------------------------
    def _oF1_get_kpath(self):
        """Function: Of1 get kpath.

        Args:
            None: Use the current context or the analytical test fixture.
        Returns:
            None: Populate fractional point coordinates and path topology.
        Usage:
            kpath._oF1_get_kpath()
        """
        import numpy as np

        lattice = np.array(self.conventional_structure.lattice_vectors)
        a, b, c, _, _, _ = self._get_cell_params(lattice)

        J = (1.0 + a**2 / b**2 - a**2 / c**2) / 4.0
        H = (1.0 + a**2 / b**2 + a**2 / c**2) / 4.0

        self.points = {
            "GAMMA": [0.0, 0.0, 0.0],
            "T": [1.0, 0.5, 0.5],
            "Z": [0.5, 0.5, 0.0],
            "Y": [0.5, 0.0, 0.5],
            "SIGMA_0": [0.0, H, H],
            "U_0": [1.0, 1.0 - H, 1.0 - H],
            "A_0": [0.5, 0.5 + J, J],
            "C_0": [0.5, 0.5 - J, 1.0 - J],
            "L": [0.5, 0.5, 0.5],
        }
        self.path = [
            ["GAMMA", "Y"],
            ["Y", "T"],
            ["T", "Z"],
            ["Z", "GAMMA"],
            ["GAMMA", "SIGMA_0"],
            ["U_0", "T"],
            ["Y", "C_0"],
            ["A_0", "Z"],
            ["GAMMA", "L"],
        ]

    def _oF2_get_kpath(self):
        """Function: Of2 get kpath.

        Args:
            None: Use the current context or the analytical test fixture.
        Returns:
            None: Populate fractional point coordinates and path topology.
        Usage:
            kpath._oF2_get_kpath()
        """
        import numpy as np

        lattice = np.array(self.conventional_structure.lattice_vectors)
        a, b, c, _, _, _ = self._get_cell_params(lattice)

        J = (1.0 + c**2 / a**2 - c**2 / b**2) / 4.0
        K = (1.0 + c**2 / a**2 + c**2 / b**2) / 4.0

        self.points = {
            "GAMMA": [0.0, 0.0, 0.0],
            "T": [0.0, 0.5, 0.5],
            "Z": [0.5, 0.5, 1.0],
            "Y": [0.5, 0.0, 0.5],
            "LAMBDA_0": [K, K, 0.0],
            "Q_0": [1.0 - K, 1.0 - K, 1.0],
            "G_0": [0.5 - J, 1.0 - J, 0.5],
            "H_0": [0.5 + J, J, 0.5],
            "L": [0.5, 0.5, 0.5],
        }
        self.path = [
            ["GAMMA", "T"],
            ["T", "Z"],
            ["Z", "Y"],
            ["Y", "GAMMA"],
            ["GAMMA", "LAMBDA_0"],
            ["Q_0", "Z"],
            ["T", "G_0"],
            ["H_0", "Y"],
            ["GAMMA", "L"],
        ]

    def _oF3_get_kpath(self):
        """Function: Of3 get kpath.

        Args:
            None: Use the current context or the analytical test fixture.
        Returns:
            None: Populate fractional point coordinates and path topology.
        Usage:
            kpath._oF3_get_kpath()
        """
        import numpy as np

        lattice = np.array(self.conventional_structure.lattice_vectors)
        a, b, c, _, _, _ = self._get_cell_params(lattice)

        H = (1.0 + a**2 / b**2 - a**2 / c**2) / 4.0
        K = (1.0 + b**2 / a**2 - b**2 / c**2) / 4.0
        P = (1.0 + c**2 / b**2 - c**2 / a**2) / 4.0

        self.points = {
            "GAMMA": [0.0, 0.0, 0.0],
            "T": [0.0, 0.5, 0.5],
            "Z": [0.5, 0.5, 0.0],
            "Y": [0.5, 0.0, 0.5],
            "A_0": [0.5, 0.5 + H, H],
            "C_0": [0.5, 0.5 - H, 1.0 - H],
            "B_0": [0.5 + K, 0.5, K],
            "D_0": [0.5 - K, 0.5, 1.0 - K],
            "G_0": [P, 0.5 + P, 0.5],
            "H_0": [1.0 - P, 0.5 - P, 0.5],
            "L": [0.5, 0.5, 0.5],
        }
        self.path = [
            ["GAMMA", "Y"],
            ["Y", "C_0"],
            ["A_0", "Z"],
            ["Z", "B_0"],
            ["D_0", "T"],
            ["T", "G_0"],
            ["H_0", "Y"],
            ["T", "GAMMA"],
            ["GAMMA", "Z"],
            ["GAMMA", "L"],
        ]

    # --------------------------------------------------------------------------
    # 4. Orthorhombic Body-Centered (oI)
    # --------------------------------------------------------------------------
    def _oI1_get_kpath(self):
        """Function: Oi1 get kpath.

        Args:
            None: Use the current context or the analytical test fixture.
        Returns:
            None: Populate fractional point coordinates and path topology.
        Usage:
            kpath._oI1_get_kpath()
        """
        import numpy as np

        lattice = np.array(self.conventional_structure.lattice_vectors)
        a, b, c, _, _, _ = self._get_cell_params(lattice)

        Z = (1.0 + a**2 / c**2) / 4.0
        H = (1.0 + b**2 / c**2) / 4.0
        D = (b**2 - a**2) / (4.0 * c**2)
        N = (a**2 + b**2) / (4.0 * c**2)

        self.points = {
            "GAMMA": [0.0, 0.0, 0.0],
            "X": [0.5, 0.5, -0.5],
            "S": [0.5, 0.0, 0.0],
            "R": [0.0, 0.5, 0.0],
            "T": [0.0, 0.0, 0.5],
            "W": [0.25, 0.25, 0.25],
            "SIGMA_0": [-Z, Z, Z],
            "F_2": [Z, 1.0 - Z, -Z],
            "Y_0": [H, -H, H],
            "U_0": [1.0 - H, H, -H],
            "L_0": [-N, N, 0.5 - D],
            "M_0": [N, -N, 0.5 + D],
            "J_0": [0.5 - D, 0.5 + D, -N],
        }
        self.path = [
            ["GAMMA", "X"],
            ["X", "F_2"],
            ["SIGMA_0", "GAMMA"],
            ["GAMMA", "Y_0"],
            ["U_0", "X"],
            ["GAMMA", "R"],
            ["R", "W"],
            ["W", "S"],
            ["S", "GAMMA"],
            ["GAMMA", "T"],
            ["T", "W"],
        ]

    def _oI2_get_kpath(self):
        """Function: Oi2 get kpath.

        Args:
            None: Use the current context or the analytical test fixture.
        Returns:
            None: Populate fractional point coordinates and path topology.
        Usage:
            kpath._oI2_get_kpath()
        """
        import numpy as np

        lattice = np.array(self.conventional_structure.lattice_vectors)
        a, b, c, _, _, _ = self._get_cell_params(lattice)

        Z = (1.0 + b**2 / a**2) / 4.0
        H = (1.0 + c**2 / a**2) / 4.0
        D = (c**2 - b**2) / (4.0 * a**2)
        N = (b**2 + c**2) / (4.0 * a**2)

        self.points = {
            "GAMMA": [0.0, 0.0, 0.0],
            "X": [-0.5, 0.5, 0.5],
            "S": [0.5, 0.0, 0.0],
            "R": [0.0, 0.5, 0.0],
            "T": [0.0, 0.0, 0.5],
            "W": [0.25, 0.25, 0.25],
            "Y_0": [Z, -Z, Z],
            "U_2": [-Z, Z, 1.0 - Z],
            "LAMBDA_0": [H, H, -H],
            "G_2": [-H, 1.0 - H, H],
            "K": [0.5 - D, -N, N],
            "K_2": [0.5 + D, N, -N],
            "K_4": [-N, 0.5 - D, 0.5 + D],
        }
        self.path = [
            ["GAMMA", "X"],
            ["X", "U_2"],
            ["Y_0", "GAMMA"],
            ["GAMMA", "LAMBDA_0"],
            ["G_2", "X"],
            ["GAMMA", "R"],
            ["R", "W"],
            ["W", "S"],
            ["S", "GAMMA"],
            ["GAMMA", "T"],
            ["T", "W"],
        ]

    def _oI3_get_kpath(self):
        """Function: Oi3 get kpath.

        Args:
            None: Use the current context or the analytical test fixture.
        Returns:
            None: Populate fractional point coordinates and path topology.
        Usage:
            kpath._oI3_get_kpath()
        """
        import numpy as np

        lattice = np.array(self.conventional_structure.lattice_vectors)
        a, b, c, _, _, _ = self._get_cell_params(lattice)

        Z = (1.0 + c**2 / b**2) / 4.0
        Y = (1.0 + a**2 / b**2) / 4.0
        D = (a**2 - c**2) / (4.0 * b**2)
        M = (c**2 + a**2) / (4.0 * b**2)

        self.points = {
            "GAMMA": [0.0, 0.0, 0.0],
            "X": [0.5, -0.5, 0.5],
            "S": [0.5, 0.0, 0.0],
            "R": [0.0, 0.5, 0.0],
            "T": [0.0, 0.0, 0.5],
            "W": [0.25, 0.25, 0.25],
            "SIGMA_0": [-Y, Y, Y],
            "F_0": [Y, -Y, 1.0 - Y],
            "LAMBDA_0": [Z, Z, -Z],
            "G_0": [1.0 - Z, -Z, Z],
            "V_0": [M, 0.5 - D, -M],
            "H_0": [-M, 0.5 + D, M],
            "H_2": [0.5 + D, -M, 0.5 - D],
        }
        self.path = [
            ["GAMMA", "X"],
            ["X", "F_0"],
            ["SIGMA_0", "GAMMA"],
            ["GAMMA", "LAMBDA_0"],
            ["G_0", "X"],
            ["GAMMA", "R"],
            ["R", "W"],
            ["W", "S"],
            ["S", "GAMMA"],
            ["GAMMA", "T"],
            ["T", "W"],
        ]

    # --------------------------------------------------------------------------
    # 5. Orthorhombic Base-Centered (oA, oC)
    # --------------------------------------------------------------------------
    def _oA1_get_kpath(self):
        """Function: Oa1 get kpath.

        Args:
            None: Use the current context or the analytical test fixture.
        Returns:
            None: Populate fractional point coordinates and path topology.
        Usage:
            kpath._oA1_get_kpath()
        """
        import numpy as np

        lattice = np.array(self.conventional_structure.lattice_vectors)
        _, b, c, _, _, _ = self._get_cell_params(lattice)
        X = (1.0 + b**2 / c**2) / 4.0

        self.points = {
            "GAMMA": [0.0, 0.0, 0.0],
            "Y": [-0.5, 0.5, 0.0],
            "T": [-0.5, 0.5, 0.5],
            "Z": [0.0, 0.0, 0.5],
            "S": [0.0, 0.5, 0.0],
            "R": [0.0, 0.5, 0.5],
            "SIGMA_0": [X, X, 0.0],
            "C_0": [-X, 1.0 - X, 0.0],
            "A_0": [X, X, 0.5],
            "E_0": [-X, 1.0 - X, 0.5],
        }
        self.path = [
            ["GAMMA", "Y"],
            ["Y", "C_0"],
            ["SIGMA_0", "GAMMA"],
            ["GAMMA", "Z"],
            ["Z", "A_0"],
            ["E_0", "T"],
            ["T", "Y"],
            ["GAMMA", "S"],
            ["S", "R"],
            ["R", "Z"],
            ["Z", "T"],
        ]

    def _oA2_get_kpath(self):
        """Function: Oa2 get kpath.

        Args:
            None: Use the current context or the analytical test fixture.
        Returns:
            None: Populate fractional point coordinates and path topology.
        Usage:
            kpath._oA2_get_kpath()
        """
        import numpy as np

        lattice = np.array(self.conventional_structure.lattice_vectors)
        _, b, c, _, _, _ = self._get_cell_params(lattice)
        X = (1.0 + c**2 / b**2) / 4.0

        self.points = {
            "GAMMA": [0.0, 0.0, 0.0],
            "Y": [0.5, 0.5, 0.0],
            "T": [0.5, 0.5, 0.5],
            "T_2": [0.5, 0.5, -0.5],
            "Z": [0.0, 0.0, 0.5],
            "Z_2": [0.0, 0.0, -0.5],
            "S": [0.0, 0.5, 0.0],
            "R": [0.0, 0.5, 0.5],
            "R_2": [0.0, 0.5, -0.5],
            "DELTA_0": [-X, X, 0.0],
            "F_0": [X, 1.0 - X, 0.0],
            "B_0": [-X, X, 0.5],
            "B_2": [-X, X, -0.5],
            "G_0": [X, 1.0 - X, 0.5],
            "G_2": [X, 1.0 - X, -0.5],
        }
        self.path = [
            ["GAMMA", "Y"],
            ["Y", "F_0"],
            ["DELTA_0", "GAMMA"],
            ["GAMMA", "Z"],
            ["Z", "B_0"],
            ["G_0", "T"],
            ["T", "Y"],
            ["GAMMA", "S"],
            ["S", "R"],
            ["R", "Z"],
            ["Z", "T"],
        ]

    def _oC1_get_kpath(self):
        """Function: Oc1 get kpath.

        Args:
            None: Use the current context or the analytical test fixture.
        Returns:
            None: Populate fractional point coordinates and path topology.
        Usage:
            kpath._oC1_get_kpath()
        """
        import numpy as np

        lattice = np.array(self.conventional_structure.lattice_vectors)
        a, b, _, _, _, _ = self._get_cell_params(lattice)
        X = (1.0 + a**2 / b**2) / 4.0

        self.points = {
            "GAMMA": [0.0, 0.0, 0.0],
            "Y": [-0.5, 0.5, 0.0],
            "T": [-0.5, 0.5, 0.5],
            "Z": [0.0, 0.0, 0.5],
            "S": [0.0, 0.5, 0.0],
            "R": [0.0, 0.5, 0.5],
            "SIGMA_0": [X, X, 0.0],
            "C_0": [-X, 1.0 - X, 0.0],
            "A_0": [X, X, 0.5],
            "E_0": [-X, 1.0 - X, 0.5],
        }
        self.path = [
            ["GAMMA", "Y"],
            ["Y", "C_0"],
            ["SIGMA_0", "GAMMA"],
            ["GAMMA", "Z"],
            ["Z", "A_0"],
            ["E_0", "T"],
            ["T", "Y"],
            ["GAMMA", "S"],
            ["S", "R"],
            ["R", "Z"],
            ["Z", "T"],
        ]

    def _oC2_get_kpath(self):
        """Function: Oc2 get kpath.

        Args:
            None: Use the current context or the analytical test fixture.
        Returns:
            None: Populate fractional point coordinates and path topology.
        Usage:
            kpath._oC2_get_kpath()
        """
        import numpy as np

        lattice = np.array(self.conventional_structure.lattice_vectors)
        a, b, _, _, _, _ = self._get_cell_params(lattice)
        X = (1.0 + b**2 / a**2) / 4.0

        self.points = {
            "GAMMA": [0.0, 0.0, 0.0],
            "Y": [0.5, 0.5, 0.0],
            "T": [0.5, 0.5, 0.5],
            "T_2": [0.5, 0.5, -0.5],
            "Z": [0.0, 0.0, 0.5],
            "Z_2": [0.0, 0.0, -0.5],
            "S": [0.0, 0.5, 0.0],
            "R": [0.0, 0.5, 0.5],
            "R_2": [0.0, 0.5, -0.5],
            "DELTA_0": [-X, X, 0.0],
            "F_0": [X, 1.0 - X, 0.0],
            "B_0": [-X, X, 0.5],
            "B_2": [-X, X, -0.5],
            "G_0": [X, 1.0 - X, 0.5],
            "G_2": [X, 1.0 - X, -0.5],
        }
        self.path = [
            ["GAMMA", "Y"],
            ["Y", "F_0"],
            ["DELTA_0", "GAMMA"],
            ["GAMMA", "Z"],
            ["Z", "B_0"],
            ["G_0", "T"],
            ["T", "Y"],
            ["GAMMA", "S"],
            ["S", "R"],
            ["R", "Z"],
            ["Z", "T"],
        ]

    # --------------------------------------------------------------------------
    # 6. Tetragonal Body-Centered (tI)
    # --------------------------------------------------------------------------
    def _tI1_get_kpath(self):
        """Function: Ti1 get kpath.

        Args:
            None: Use the current context or the analytical test fixture.
        Returns:
            None: Populate fractional point coordinates and path topology.
        Usage:
            kpath._tI1_get_kpath()
        """
        import numpy as np

        lattice = np.array(self.conventional_structure.lattice_vectors)
        a, _, c, _, _, _ = self._get_cell_params(lattice)
        H = (1.0 + c**2 / a**2) / 4.0

        self.points = {
            "GAMMA": [0.0, 0.0, 0.0],
            "M": [-0.5, 0.5, 0.5],
            "X": [0.0, 0.0, 0.5],
            "P": [0.25, 0.25, 0.25],
            "Z": [H, H, -H],
            "Z_0": [-H, 1.0 - H, H],
            "N": [0.0, 0.5, 0.0],
        }
        self.path = [
            ["GAMMA", "X"],
            ["X", "M"],
            ["M", "GAMMA"],
            ["GAMMA", "Z"],
            ["Z_0", "M"],
            ["X", "P"],
            ["P", "N"],
            ["N", "GAMMA"],
        ]

    def _tI2_get_kpath(self):
        """Function: Ti2 get kpath.

        Args:
            None: Use the current context or the analytical test fixture.
        Returns:
            None: Populate fractional point coordinates and path topology.
        Usage:
            kpath._tI2_get_kpath()
        """
        import numpy as np

        lattice = np.array(self.conventional_structure.lattice_vectors)
        a, _, c, _, _, _ = self._get_cell_params(lattice)
        H = (1.0 + a**2 / c**2) / 4.0
        Z = a**2 / (2.0 * c**2)

        self.points = {
            "GAMMA": [0.0, 0.0, 0.0],
            "M": [0.5, 0.5, -0.5],
            "X": [0.0, 0.0, 0.5],
            "P": [0.25, 0.25, 0.25],
            "N": [0.0, 0.5, 0.0],
            "S_0": [-H, H, H],
            "S": [H, 1.0 - H, -H],
            "R": [-Z, Z, 0.5],
            "G": [0.5, 0.5, -Z],
        }
        self.path = [
            ["GAMMA", "X"],
            ["X", "P"],
            ["P", "N"],
            ["N", "GAMMA"],
            ["GAMMA", "M"],
            ["M", "S"],
            ["S_0", "GAMMA"],
            ["X", "R"],
            ["G", "M"],
        ]

    # --------------------------------------------------------------------------
    # 7. Rhombohedral (hR)
    # --------------------------------------------------------------------------
    def _hR1_get_kpath(self):
        """Function: Hr1 get kpath.

        Args:
            None: Use the current context or the analytical test fixture.
        Returns:
            None: Populate fractional point coordinates and path topology.
        Usage:
            kpath._hR1_get_kpath()
        """
        import numpy as np

        lattice = np.array(self.conventional_structure.lattice_vectors)
        a, _, c, _, _, _ = self._get_cell_params(lattice)

        D = a**2 / (4.0 * c**2)
        Y = 5.0 / 6.0 - 2.0 * D
        N = 1.0 / 3.0 + D

        self.points = {
            "GAMMA": [0.0, 0.0, 0.0],
            "T": [0.5, 0.5, 0.5],
            "L": [0.5, 0.0, 0.0],
            "L_2": [0.0, -0.5, 0.0],
            "L_4": [0.0, 0.0, -0.5],
            "F": [0.5, 0.0, 0.5],
            "F_2": [0.5, 0.5, 0.0],
            "S_0": [N, -N, 0.0],
            "S_2": [1.0 - N, 0.0, N],
            "S_4": [N, 0.0, -N],
            "S_6": [1.0 - N, N, 0.0],
            "H_0": [0.5, -1.0 + Y, 1.0 - Y],
            "H_2": [Y, 1.0 - Y, 0.5],
            "H_4": [Y, 0.5, 1.0 - Y],
            "H_6": [0.5, 1.0 - Y, -1.0 + Y],
            "M_0": [N, -1.0 + Y, N],
            "M_2": [1.0 - N, 1.0 - Y, 1.0 - N],
            "M_4": [Y, N, N],
            "M_6": [1.0 - N, 1.0 - N, 1.0 - Y],
            "M_8": [N, N, -1.0 + Y],
        }
        self.path = [
            ["GAMMA", "T"],
            ["T", "H_2"],
            ["H_0", "L"],
            ["L", "GAMMA"],
            ["GAMMA", "S_0"],
            ["S_2", "F"],
            ["F", "GAMMA"],
        ]

    def _hR2_get_kpath(self):
        """Function: Hr2 get kpath.

        Args:
            None: Use the current context or the analytical test fixture.
        Returns:
            None: Populate fractional point coordinates and path topology.
        Usage:
            kpath._hR2_get_kpath()
        """
        import numpy as np

        lattice = np.array(self.conventional_structure.lattice_vectors)
        a, _, c, _, _, _ = self._get_cell_params(lattice)

        Z = 1.0 / 6.0 - c**2 / (9.0 * a**2)
        H = 0.5 - 2.0 * Z
        N = 0.5 + Z

        self.points = {
            "GAMMA": [0.0, 0.0, 0.0],
            "T": [0.5, -0.5, 0.5],
            "P_0": [H, -1.0 + H, H],
            "P_2": [H, H, H],
            "R_0": [1.0 - H, -H, -H],
            "M": [1.0 - N, -N, 1.0 - N],
            "M_2": [N, -1.0 + N, -1.0 + N],
            "L": [0.5, 0.0, 0.0],
            "F": [0.5, -0.5, 0.0],
        }
        self.path = [
            ["GAMMA", "L"],
            ["L", "T"],
            ["T", "P_0"],
            ["P_2", "GAMMA"],
            ["GAMMA", "F"],
        ]

    # --------------------------------------------------------------------------
    # 8. Cubic System (cP, cF, cI) - Rigid Lattices
    # --------------------------------------------------------------------------
    def _cP1_get_kpath(self):
        """Function: Cp1 get kpath.

        Args:
            None: Use the current context or the analytical test fixture.
        Returns:
            None: Populate fractional point coordinates and path topology.
        Usage:
            kpath._cP1_get_kpath()
        """
        self.points = {
            "GAMMA": [0.0, 0.0, 0.0],
            "R": [0.5, 0.5, 0.5],
            "M": [0.5, 0.5, 0.0],
            "X": [0.0, 0.5, 0.0],
            "X_1": [0.5, 0.0, 0.0],
        }
        self.path = [
            ["GAMMA", "X"],
            ["X", "M"],
            ["M", "GAMMA"],
            ["GAMMA", "R"],
            ["R", "X"],
            ["R", "M"],
            ["M", "X_1"],
        ]

    def _cP2_get_kpath(self):
        """Function: Cp2 get kpath.

        Args:
            None: Use the current context or the analytical test fixture.
        Returns:
            None: Populate fractional point coordinates and path topology.
        Usage:
            kpath._cP2_get_kpath()
        """
        self.points = {
            "GAMMA": [0.0, 0.0, 0.0],
            "R": [0.5, 0.5, 0.5],
            "M": [0.5, 0.5, 0.0],
            "X": [0.0, 0.5, 0.0],
            "X_1": [0.5, 0.0, 0.0],
        }
        self.path = [
            ["GAMMA", "X"],
            ["X", "M"],
            ["M", "GAMMA"],
            ["GAMMA", "R"],
            ["R", "X"],
            ["R", "M"],
        ]

    def _cF1_get_kpath(self):
        """Function: Cf1 get kpath.

        Args:
            None: Use the current context or the analytical test fixture.
        Returns:
            None: Populate fractional point coordinates and path topology.
        Usage:
            kpath._cF1_get_kpath()
        """
        self.points = {
            "GAMMA": [0.0, 0.0, 0.0],
            "X": [0.5, 0.0, 0.5],
            "L": [0.5, 0.5, 0.5],
            "W": [0.5, 0.25, 0.75],
            "W_2": [0.75, 0.25, 0.5],
            "K": [0.375, 0.375, 0.75],
            "U": [0.625, 0.25, 0.625],
        }
        self.path = [
            ["GAMMA", "X"],
            ["X", "U"],
            ["K", "GAMMA"],
            ["GAMMA", "L"],
            ["L", "W"],
            ["W", "X"],
            ["X", "W_2"],
        ]

    def _cF2_get_kpath(self):
        """Function: Cf2 get kpath.

        Args:
            None: Use the current context or the analytical test fixture.
        Returns:
            None: Populate fractional point coordinates and path topology.
        Usage:
            kpath._cF2_get_kpath()
        """
        self.points = {
            "GAMMA": [0.0, 0.0, 0.0],
            "X": [0.5, 0.0, 0.5],
            "L": [0.5, 0.5, 0.5],
            "W": [0.5, 0.25, 0.75],
            "W_2": [0.75, 0.25, 0.5],
            "K": [0.375, 0.375, 0.75],
            "U": [0.625, 0.25, 0.625],
        }
        self.path = [
            ["GAMMA", "X"],
            ["X", "U"],
            ["K", "GAMMA"],
            ["GAMMA", "L"],
            ["L", "W"],
            ["W", "X"],
        ]

    def _cI1_get_kpath(self):
        """Function: Ci1 get kpath.

        Args:
            None: Use the current context or the analytical test fixture.
        Returns:
            None: Populate fractional point coordinates and path topology.
        Usage:
            kpath._cI1_get_kpath()
        """
        self.points = {
            "GAMMA": [0.0, 0.0, 0.0],
            "H": [0.5, -0.5, 0.5],
            "P": [0.25, 0.25, 0.25],
            "N": [0.0, 0.0, 0.5],
        }
        self.path = [
            ["GAMMA", "H"],
            ["H", "N"],
            ["N", "GAMMA"],
            ["GAMMA", "P"],
            ["P", "H"],
            ["P", "N"],
        ]

    # --------------------------------------------------------------------------
    # 9. Tetragonal Primitive (tP) - Rigid Lattice
    # --------------------------------------------------------------------------
    def _tP1_get_kpath(self):
        """Function: Tp1 get kpath.

        Args:
            None: Use the current context or the analytical test fixture.
        Returns:
            None: Populate fractional point coordinates and path topology.
        Usage:
            kpath._tP1_get_kpath()
        """
        self.points = {
            "GAMMA": [0.0, 0.0, 0.0],
            "Z": [0.0, 0.0, 0.5],
            "M": [0.5, 0.5, 0.0],
            "A": [0.5, 0.5, 0.5],
            "R": [0.0, 0.5, 0.5],
            "X": [0.0, 0.5, 0.0],
        }
        self.path = [
            ["GAMMA", "X"],
            ["X", "M"],
            ["M", "GAMMA"],
            ["GAMMA", "Z"],
            ["Z", "R"],
            ["R", "A"],
            ["A", "Z"],
            ["X", "R"],
            ["M", "A"],
        ]

    # --------------------------------------------------------------------------
    # 10. Hexagonal Primitive (hP) - Rigid Lattices
    # --------------------------------------------------------------------------
    def _hP1_get_kpath(self):
        """Function: Hp1 get kpath.

        Args:
            None: Use the current context or the analytical test fixture.
        Returns:
            None: Populate fractional point coordinates and path topology.
        Usage:
            kpath._hP1_get_kpath()
        """
        self.points = {
            "GAMMA": [0.0, 0.0, 0.0],
            "A": [0.0, 0.0, 0.5],
            "K": [1.0 / 3.0, 1.0 / 3.0, 0.0],
            "H": [1.0 / 3.0, 1.0 / 3.0, 0.5],
            "H_2": [1.0 / 3.0, 1.0 / 3.0, -0.5],
            "M": [0.5, 0.0, 0.0],
            "L": [0.5, 0.0, 0.5],
        }
        self.path = [
            ["GAMMA", "M"],
            ["M", "K"],
            ["K", "GAMMA"],
            ["GAMMA", "A"],
            ["A", "L"],
            ["L", "H"],
            ["H", "A"],
            ["L", "M"],
            ["H", "K"],
            ["K", "H_2"],
        ]

    def _hP2_get_kpath(self):
        """Function: Hp2 get kpath.

        Args:
            None: Use the current context or the analytical test fixture.
        Returns:
            None: Populate fractional point coordinates and path topology.
        Usage:
            kpath._hP2_get_kpath()
        """
        self.points = {
            "GAMMA": [0.0, 0.0, 0.0],
            "A": [0.0, 0.0, 0.5],
            "K": [1.0 / 3.0, 1.0 / 3.0, 0.0],
            "H": [1.0 / 3.0, 1.0 / 3.0, 0.5],
            "H_2": [1.0 / 3.0, 1.0 / 3.0, -0.5],
            "M": [0.5, 0.0, 0.0],
            "L": [0.5, 0.0, 0.5],
        }
        self.path = [
            ["GAMMA", "M"],
            ["M", "K"],
            ["K", "GAMMA"],
            ["GAMMA", "A"],
            ["A", "L"],
            ["L", "H"],
            ["H", "A"],
            ["L", "M"],
            ["H", "K"],
        ]

    # --------------------------------------------------------------------------
    # 11. Orthorhombic Primitive (oP) - Rigid Lattice
    # --------------------------------------------------------------------------
    def _oP1_get_kpath(self):
        """Function: Op1 get kpath.

        Args:
            None: Use the current context or the analytical test fixture.
        Returns:
            None: Populate fractional point coordinates and path topology.
        Usage:
            kpath._oP1_get_kpath()
        """
        self.points = {
            "GAMMA": [0.0, 0.0, 0.0],
            "X": [0.5, 0.0, 0.0],
            "Z": [0.0, 0.0, 0.5],
            "U": [0.5, 0.0, 0.5],
            "Y": [0.0, 0.5, 0.0],
            "S": [0.5, 0.5, 0.0],
            "T": [0.0, 0.5, 0.5],
            "R": [0.5, 0.5, 0.5],
        }
        self.path = [
            ["GAMMA", "X"],
            ["X", "S"],
            ["S", "Y"],
            ["Y", "GAMMA"],
            ["GAMMA", "Z"],
            ["Z", "U"],
            ["U", "R"],
            ["R", "T"],
            ["T", "Z"],
            ["X", "U"],
            ["Y", "T"],
            ["S", "R"],
        ]

    def _get_primitive_from_conventional(self, bravais_symbol: str):
        """Function: Build a primitive cell with the explicit HPKOT row transform.

        Args:
            bravais_symbol (str): Crystallographic family and centering, such as oC.
        Returns:
            None: Store the primitive geometry with synchronized indexed properties.
        Usage:
            kpath._get_primitive_from_conventional("cF")
        """
        conventional = self.conventional_structure
        transformation = self._get_transformation_matrix(bravais_symbol)
        lattice = transformation @ conventional.lattice_vectors
        positions = conventional.frac_coords @ np.linalg.inv(transformation)
        properties = conventional.site_properties
        unique = []
        for index, position in enumerate(positions):
            for previous in unique:
                if (
                    conventional.atomic_species[index]
                    != conventional.atomic_species[previous]
                ):
                    continue
                displacement = (position - positions[previous]) @ lattice
                displacement -= _closest_translation(displacement, lattice)
                if np.linalg.norm(displacement) > self.symprec:
                    continue
                if not all(
                    _equal_property(value[index], value[previous])
                    for value in properties.values()
                ):
                    raise ValueError(
                        "Primitive translation would merge different site properties."
                    )
                break
            else:
                unique.append(index)
        expected = len(positions) * abs(np.linalg.det(transformation))
        if not np.isclose(expected, len(unique), rtol=0, atol=1e-7):
            raise ValueError(
                "The proposed centering is incompatible with the decorated sites."
            )
        self.primitive_structure = self._structure_class(
            lattice=lattice,
            species=[conventional.atomic_species[index] for index in unique],
            coords=positions[unique] % 1.0,
            coords_are_cartesian=False,
            site_properties={
                key: values[unique].copy() for key, values in properties.items()
            },
        )

    def _determine_extended_bravais_type(
        self,
        symbol: str,
        spg_num: int,
        a: float,
        b: float,
        c: float,
        alpha: float,
        beta: float,
        gamma: float,
    ) -> str:
        """Function: Determines the specific SeeK-path extended type based on the
            Bravais
            symbol and geometry. Follows the HPKOT convention, including the reciprocal
            lattice metric tensor calculation for aP.

        Args:
            symbol: Crystallographic Bravais symbol for the conventional cell.
            spg_num: Crystallographic space-group number.
            a: Conventional first lattice-vector length in angstroms.
            b: Conventional second lattice-vector length in angstroms.
            c: Conventional third lattice-vector length in angstroms.
            alpha: Angle between the second and third lattice vectors in degrees.
            beta: Angle between the first and third lattice vectors in degrees.
            gamma: Angle between the first and second lattice vectors in degrees.
        Returns:
            str: Extended HPKOT case compatible with the standardized input basis.
        Usage:
            kpath._determine_extended_bravais_type(symbol, spg_num, a, b, c, alpha,
                beta, gamma)
        """
        import math

        import numpy as np

        if symbol == "cP":
            return "cP1" if 195 <= spg_num <= 206 else "cP2"
        if symbol == "cF":
            return "cF1" if 195 <= spg_num <= 206 else "cF2"
        if symbol == "cI":
            return "cI1"
        if symbol == "tP":
            return "tP1"
        if symbol == "tI":
            return "tI1" if c <= a else "tI2"
        if symbol == "oP":
            return "oP1"
        if symbol == "oF":
            tol = 0.0
            a2_inv, b2_inv, c2_inv = 1 / (a * a), 1 / (b * b), 1 / (c * c)
            if a2_inv > b2_inv + c2_inv + tol:
                return "oF1"
            if c2_inv > a2_inv + b2_inv + tol:
                return "oF2"
            return "oF3"
        if symbol == "oI":
            if c > a and c > b:
                return "oI1"
            if a > c and a > b:
                return "oI2"
            if b > a and b > c:
                return "oI3"
            return "oI1"  # Fallback for equilateral case
        if symbol == "oC":
            return "oC1" if a <= b else "oC2"
        if symbol == "oA":
            return "oA1" if b <= c else "oA2"
        if symbol == "hP":
            hP1_spg_nums = {
                143,
                144,
                145,
                146,
                147,
                148,
                149,
                151,
                153,
                157,
                159,
                160,
                161,
                162,
                163,
            }
            return "hP1" if spg_num in hP1_spg_nums else "hP2"
        if symbol == "hR":
            return "hR1" if math.sqrt(3.0) * a <= math.sqrt(2.0) * c else "hR2"
        if symbol == "mP":
            return "mP1"
        if symbol == "mC":
            beta_rad = math.radians(beta)
            if b < a * math.sin(beta_rad):
                return "mC1"
            else:
                condition = (
                    -a * math.cos(beta_rad) / c
                    + (a**2 * math.sin(beta_rad) ** 2) / b**2
                )
                return "mC2" if condition <= 1 else "mC3"

        # === The Missing Triclinic (aP) Logic ===
        if symbol == "aP":
            # SC2010 classification for aP MUST use reciprocal space angles (alpha*,
            # beta*, gamma*)
            ca, cb, cg = (
                math.cos(math.radians(alpha)),
                math.cos(math.radians(beta)),
                math.cos(math.radians(gamma)),
            )

            # Construct Real Space Metric Tensor G
            G = np.array(
                [
                    [a * a, a * b * cg, a * c * cb],
                    [a * b * cg, b * b, b * c * ca],
                    [a * c * cb, b * c * ca, c * c],
                ]
            )

            # Invert to get Reciprocal Metric Tensor G*
            G_inv = np.linalg.inv(G)

            # Extract cosines of reciprocal angles from G* elements
            cos_kalpha = G_inv[1, 2] / math.sqrt(G_inv[1, 1] * G_inv[2, 2])
            cos_kbeta = G_inv[0, 2] / math.sqrt(G_inv[0, 0] * G_inv[2, 2])
            cos_kgamma = G_inv[0, 1] / math.sqrt(G_inv[0, 0] * G_inv[1, 1])

            # Type II (aP2): Reciprocal angles are > 90 degrees (cos <= 0)
            cosines = np.array([cos_kalpha, cos_kbeta, cos_kgamma])
            if np.all(cosines <= 1e-10):
                return "aP2"
            if np.all(cosines >= -1e-10):
                return "aP3"
            raise ValueError(
                "Standardize the triclinic reciprocal basis before classification."
            )

        return symbol

    def _get_triclinic_primitive_cell(self) -> Tuple[Structure, str]:
        """Function: Construct the HPKOT triclinic basis using local integer reduction.

        Args:
            None: Use the standardized conventional structure when available.
        Returns:
            tuple[Structure, str]: Equivalent primitive structure and aP2/aP3 case.
        Usage:
            primitive, extended_type = kpath._get_triclinic_primitive_cell()
        """
        source = self.conventional_structure or self._initial_structure
        reciprocal = 2 * np.pi * np.linalg.inv(source.lattice_vectors).T
        reduced = _niggli_basis(reciprocal)
        pairs = [(1, 2), (0, 2), (0, 1)]
        smallest = int(np.argmin([abs(reduced[i] @ reduced[j]) for i, j in pairs]))
        order = ([1, 2, 0], [2, 0, 1], [0, 1, 2])[smallest]
        reduced = reduced[order]
        metric = reduced @ reduced.T
        off_diagonal = np.array([metric[1, 2], metric[0, 2], metric[0, 1]])
        tolerance = 1e-10 * np.max(np.diag(metric))
        if np.all(off_diagonal <= tolerance):
            extended = "aP2"
        elif np.all(off_diagonal >= -tolerance):
            extended = "aP3"
        else:
            raise RuntimeError("Reciprocal Niggli angles must have a consistent sign.")
        lattice = 2 * np.pi * np.linalg.inv(reduced).T
        primitive = self._structure_class(
            lattice=lattice,
            species=source.atomic_species,
            coords=source.cart_coords,
            coords_are_cartesian=True,
            site_properties={
                key: values.copy() for key, values in source.site_properties.items()
            },
        )
        primitive.wrap_positions()
        return primitive, extended

    def __repr__(self) -> str:
        """Function: Repr.

        Args:
            None: Use the current context or the analytical test fixture.
        Returns:
            str: Formatted description of the existing path context.
        Usage:
            kpath.__repr__()
        """
        if self.path:
            path_str = " -> ".join(self.path[0])
            return (
                f"<KPath for '{self.extended_bravais_type}': "
                f"{len(self.points)} points, {len(self.path)} segments. "
                f"Example path: {path_str}>"
            )
        return "<KPath: No valid path found>"

    def export_json(self, filename: str):
        """Function: Serialize a complete path context with explicit reciprocal units.

        Args:
            filename (str): Destination JSON path.
        Returns:
            None: Write the schema, fractional geometry, properties, and context
                metadata.
        Usage:
            kpath.export_json("kpath.json")
        """
        primitive = self.primitive_structure
        reciprocal = 2 * np.pi * np.linalg.inv(primitive.lattice_vectors).T
        data = {
            "schema_version": 2,
            "reciprocal_units": "angstrom^-1; 2*pi included",
            "b1": reciprocal[0].tolist(),
            "b2": reciprocal[1].tolist(),
            "b3": reciprocal[2].tolist(),
            "kpoints": {
                label: (np.asarray(point) @ reciprocal).tolist()
                for label, point in self.points.items()
            },
            "kpoints_rel": {
                label: np.asarray(point).tolist()
                for label, point in self.points.items()
            },
            "path": self.path,
            "bravais_type": self.extended_bravais_type,
            "primitive_lattice": primitive.lattice_vectors.tolist(),
            "primitive_positions": primitive.frac_coords.tolist(),
            "primitive_symbols": list(primitive.atomic_species),
            "primitive_site_properties": _structure_payload(primitive)[
                "site_properties"
            ],
            "initial_structure": _structure_payload(self._initial_structure),
            "conventional_structure": _structure_payload(
                self.conventional_structure or primitive
            ),
            "dimension": self.dimension,
            "symprec": self.symprec,
            "include_mirrored_path": self.include_mirrored_path,
            "primitive_reduction": self.primitive_reduction,
            "cartesian_rotation": self._cartesian_rotation.tolist(),
            "spacegroup_symbol": getattr(self, "spacegroup_symbol", None),
            "spacegroup_number": getattr(self, "spacegroup_number", None),
        }
        with open(filename, "w", encoding="utf-8") as stream:
            json.dump(data, stream, indent=2)

    @classmethod
    def read_json(cls, filename: str) -> "KPath":
        """Function: Restore the complete path context without symmetry recalculation.

        Args:
            filename (str): JSON path; legacy flat fractional-geometry schemas are
                accepted.
        Returns:
            KPath: Initialized context supporting geometry, export, and visualization
                APIs.
        Usage:
            restored = KPath.read_json("kpath.json")
        """
        with open(filename, "r", encoding="utf-8") as stream:
            data = json.load(stream)
        primitive = _structure_from_payload(
            {
                "lattice": data.get("primitive_lattice"),
                "species": data.get("primitive_symbols"),
                "frac_coords": data.get("primitive_positions"),
                "site_properties": data.get("primitive_site_properties", {}),
            }
        )
        initial = (
            _structure_from_payload(data["initial_structure"])
            if data.get("initial_structure")
            else primitive.copy()
        )
        instance = cls.__new__(cls)
        KPath.__init__(
            instance,
            initial,
            dimension=data.get("dimension"),
            symprec=data.get("symprec", 1e-5),
            primitive_reduction=False,
        )
        instance.primitive_structure = primitive
        instance.conventional_structure = (
            _structure_from_payload(data["conventional_structure"])
            if data.get("conventional_structure")
            else primitive.copy()
        )
        instance.points = {
            label: np.asarray(point, dtype=float).tolist()
            for label, point in data.get("kpoints_rel", {}).items()
        }
        for point in instance.points.values():
            if len(point) != 3 or not np.all(np.isfinite(point)):
                raise ValueError(
                    "Serialized k-points must be finite coordinate triples."
                )
        instance.path = data.get("path", [])
        instance.extended_bravais_type = data.get("bravais_type", "Imported_from_JSON")
        instance.include_mirrored_path = bool(data.get("include_mirrored_path", False))
        instance.primitive_reduction = bool(data.get("primitive_reduction", True))
        instance._cartesian_rotation = np.asarray(
            data.get("cartesian_rotation", np.eye(3))
        )
        if instance._cartesian_rotation.shape != (3, 3) or not np.allclose(
            instance._cartesian_rotation @ instance._cartesian_rotation.T, np.eye(3)
        ):
            raise ValueError("Serialized Cartesian rotation must be orthogonal.")
        instance.spacegroup_symbol = data.get("spacegroup_symbol")
        instance.spacegroup_number = data.get("spacegroup_number")
        instance.get_segment_data()
        return instance

    @staticmethod
    def read_structure_from_json(filename: str) -> "Structure":
        """Function: Read only the primitive geometry and its indexed properties.

        Args:
            filename (str): Serialized KPath JSON path.
        Returns:
            Structure: Primitive geometry reconstructed from fractional coordinates.
        Usage:
            primitive = KPath.read_structure_from_json("kpath.json")
        """
        with open(filename, "r", encoding="utf-8") as stream:
            data = json.load(stream)
        return _structure_from_payload(
            {
                "lattice": data.get("primitive_lattice"),
                "species": data.get("primitive_symbols"),
                "frac_coords": data.get("primitive_positions"),
                "site_properties": data.get("primitive_site_properties", {}),
            }
        )

    def visualize_bz(self, show_fig: bool = True):
        """Function: Renders 3D Brillouin Zone polyhedron, reciprocal basis vectors, and
            high-symmetry node markers using Plotly.

        Args:
            show_fig: Whether to display the completed Plotly figure.
        Returns:
            plotly.graph_objects.Figure: First-zone polyhedron, reciprocal axes, and
                nodes.
        Usage:
            kpath.visualize_bz(show_fig)
        """
        from tools.atomkit.kpath_plotter import visualize_bz

        return visualize_bz(self, show_fig=show_fig)

    def visualize_kpath(
        self, segments: Optional[List[Tuple[str, str]]] = None, show_fig: bool = True
    ):
        """Function: Renders the 3D Brillouin Zone base geometry and overlays
            topological
            band path segments with arrows.

        Args:
            segments: Optional independent pairs of high-symmetry point labels.
            show_fig: Whether to display the completed Plotly figure.
        Returns:
            plotly.graph_objects.Figure: Brillouin zone with directed selected segments.
        Usage:
            kpath.visualize_kpath(segments, show_fig)
        """
        from tools.atomkit.kpath_plotter import visualize_kpath

        return visualize_kpath(self, segments=segments, show_fig=show_fig)

    def print_kpath(self):
        """Function: Debug output: Prints Fractional and Cartesian coordinates of all
            points, along with the Reciprocal Lattice Basis (including the 2*PI factor).

        Args:
            None: Use the current context or the analytical test fixture.
        Returns:
            None: Initialize or display the current path context.
        Usage:
            kpath.print_kpath()
        """
        import numpy as np

        print("\n" + "=" * 80)
        print("                 K-PATH ANALYSIS SUMMARY")
        print("=" * 80)

        bravais = getattr(self, "extended_bravais_type", "N/A")
        print(f"  Identified Bravais Type : {bravais}")
        print("-" * 80)

        # 1.  (Reciprocal Basis)
        #  2*PI  VASP/Seekpath
        if self.primitive_structure:
            real_lattice = np.array(self.primitive_structure.lattice_vectors)
            # : B = 2 * PI * inv(A).T
            reciprocal_matrix = 2 * np.pi * np.linalg.inv(real_lattice).T

            print("  Reciprocal Lattice Basis (b1, b2, b3) [unit: 1/Angstrom]:")
            for i, b in enumerate(reciprocal_matrix):
                print(f"    b{i+1} : [ {b[0]:12.8f}, {b[1]:12.8f}, {b[2]:12.8f} ]")
        else:
            print("  [ERROR] Primitive structure missing. Reciprocal basis unknown.")
            return

        print("-" * 80)
        print(
            (
                f"  {'Label':>8} | {'Fractional Coordinates':^30} | "
                f"{'Cartesian Coordinates':^30}"
            )
        )
        print("-" * 80)

        # 2.
        if hasattr(self, "points") and self.points:
            for label in sorted(self.points.keys()):
                frac = np.array(self.points[label])
                cart = np.dot(frac, reciprocal_matrix)

                frac_str = f"{frac[0]:8.5f}, {frac[1]:8.5f}, {frac[2]:8.5f}"
                cart_str = f"{cart[0]:8.5f}, {cart[1]:8.5f}, {cart[2]:8.5f}"
                print(f"  {label:>8} | [ {frac_str} ] | [ {cart_str} ]")
        else:
            print("    No points defined.")

        print("-" * 80)
        print("  Suggested K-Path Segments:")
        if hasattr(self, "path") and self.path:
            path_str = " | ".join([f"{p[0]}-{p[1]}" for p in self.path])
            print(f"    {path_str}")

        print("=" * 80 + "\n")

    def write_primitive_poscar(self, filename="POSCAR_PRIMITIVE"):
        """Function: Write a POSCAR with synchronized species and position ordering.

        Args:
            filename (str): Destination POSCAR path, default POSCAR_PRIMITIVE.
        Returns:
            None: Delegate scientific serialization to the existing VASP structure
                writer.
        Usage:
            kpath.write_primitive_poscar("POSCAR_PRIMITIVE")
        """
        if self.primitive_structure is None:
            raise ValueError("No primitive structure is available.")
        from canvas.geometry.io.structure_writer import StructureWriter
        StructureWriter(self.primitive_structure).write(filename, format="vasp")


class KPath_2D(KPath):
    """Convenience Subclass for 2D Brillouin Zone & K-Path Generation."""

    def __init__(
        self,
        structure: "Structure",
        symprec: float = 1e-5,
        include_mirrored_path: bool = False,
        primitive_reduction: bool = True,
        *, periodic_axes: Optional[List[int]] = None,
    ):
        """Function: Init.

        Args:
            structure: Input Structure or fractional-coordinate payload.
            symprec: Positive Cartesian symmetry tolerance in angstroms.
            include_mirrored_path: Add the negated path for structures without inversion.
            primitive_reduction: Whether to construct the standardized primitive
                context.
        Returns:
            None: Initialize or display the current path context.
        Usage:
            kpath.__init__(structure, symprec, include_mirrored_path,
                primitive_reduction)
        """
        super().__init__(
            structure=structure,
            dimension=2,
            symprec=symprec,
            include_mirrored_path=include_mirrored_path,
            primitive_reduction=primitive_reduction,
            periodic_axes=periodic_axes,
        )


class KPath_1D(KPath):
    """Convenience Subclass for 1D Brillouin Zone & K-Path Generation."""

    def __init__(
        self,
        structure: "Structure",
        symprec: float = 1e-5,
        include_mirrored_path: bool = False,
        primitive_reduction: bool = True,
        *, periodic_axes: Optional[List[int]] = None,
    ):
        """Function: Init.

        Args:
            structure: Input Structure or fractional-coordinate payload.
            symprec: Positive Cartesian symmetry tolerance in angstroms.
            include_mirrored_path: Add the negated path for structures without inversion.
            primitive_reduction: Whether to construct the standardized primitive
                context.
        Returns:
            None: Initialize or display the current path context.
        Usage:
            kpath.__init__(structure, symprec, include_mirrored_path,
                primitive_reduction)
        """
        super().__init__(
            structure=structure,
            dimension=1,
            symprec=symprec,
            include_mirrored_path=include_mirrored_path,
            primitive_reduction=primitive_reduction,
            periodic_axes=periodic_axes,
        )


def _get_demo_structure():
    """Function: Helper to load 'POSCAR' if present, or construct a default Silicon
        (FCC)
        cell.

    Args:
        None: Use the current context or the analytical test fixture.
    Returns:
        Structure: Existing POSCAR geometry or a two-site primitive silicon cell.
    Usage:
        _get_demo_structure()
    """
    from tools.atomkit.kpath_plotter import _get_demo_structure

    return _get_demo_structure()


# ==============================================================================
# --- CUSTOM PATH TEST FUNCTION ---
# ==============================================================================


# ==============================================================================
# --- SILICON BRILLOUIN ZONE VISUALIZATION TEST ---
# ==============================================================================


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Crystallographic band-path analyzer")
    parser.add_argument("input_file", nargs="?", help="Input structure path")
    parser.add_argument("--dim", type=int, choices=(0, 1, 2, 3), default=None)
    parser.add_argument("--output", help="Optional path-output filename")
    parser.add_argument("--format", default="vasp", help="Optional output format")
    arguments = parser.parse_args()
    if arguments.input_file:
        from canvas.geometry.structures.model import Structure
        active_structure = Structure.from_file(arguments.input_file)
    else:
        active_structure = _get_demo_structure()
    active_path = KPath(active_structure, dimension=arguments.dim)
    active_path.print_kpath()
    if arguments.output:
        active_path.to_file(format=arguments.format, filename=arguments.output)
