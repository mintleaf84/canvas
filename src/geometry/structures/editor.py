# -*- coding: utf-8 -*-
"""
structure_editor.py

This module defines the StructureEditorMixin class, which provides a comprehensive
suite of methods for manipulating and editing crystal structures.
"""

from __future__ import annotations

import copy
from datetime import datetime
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Union

import numpy as np
import periodictable

try:
    from canvas.geometry.structures.protocols import StructureProtocol
except ImportError:
    try:
        from canvas.geometry.structures.protocols import StructureProtocol
    except ImportError:
        StructureProtocol = Any  # type: ignore

if TYPE_CHECKING:
    from canvas.geometry.structures.model import Structure  # noqa: F401
    from canvas.geometry.modeling.api.builder import StructureBuilder  # noqa: F401


class StructureEditorMixin:
    """
    A Mixin class for editing Structure objects.
    It relies on StructureProtocol to ensure the host class has necessary attributes.
    Coordinate changes use explicit assignment to keep stored arrays consistent.
    """

    # =========================================================================
    # --- Helper: Provenance Tracking (ATOMKIT Studio Timeline) ---
    # =========================================================================

    def _log_history(self: StructureProtocol, action: str, params: dict) -> None:
        """Record an editing operation and invalidate cached reciprocal geometry.

        Function:
            Record an editing operation and invalidate cached reciprocal geometry.
        Args:
            action: Name of the operation recorded in provenance.
            params: Operation parameters stored in the provenance entry.
        Returns:
            None. The documented state update or regression assertions are applied.
        Usage:
            Run with python -m unittest backend.tests.structures.test_editor_regressions -v.
        """
        self._reciprocal_lattice = None
        if not hasattr(self, "history"):
            self.history = []

        safe_params = {}
        for k, v in params.items():
            if isinstance(v, np.ndarray):
                safe_params[k] = v.tolist()
            elif hasattr(v, "__class__") and v.__class__.__name__ in (
                "Structure",
                "StructureBuilder",
            ):
                safe_params[k] = f"{v.__class__.__name__}Object"
            else:
                safe_params[k] = v

        entry = {
            "step": len(self.history) + 1,
            "action": action,
            "params": safe_params,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        self.history.append(entry)
        if hasattr(self, '_mark_dislocation_geometry_edited'):
            self._mark_dislocation_geometry_edited(action)

    # =========================================================================
    # --- Helper: Property Synchronization ---
    # =========================================================================

    def _filter_site_properties(
        self: StructureProtocol,
        mask_or_indices: Union[np.ndarray, List[int]],
    ) -> None:
        """Apply a shared site filter or permutation to every indexed property.

        Function:
            Apply a shared site filter or permutation to every indexed property.
        Args:
            mask_or_indices: Boolean site mask or integer permutation applied to every
                site array.
        Returns:
            None. The documented state update or regression assertions are applied.
        Usage:
            Run with python -m unittest backend.tests.structures.test_editor_regressions -v.
        """
        for key in list(self._site_properties.keys()):
            self._site_properties[key] = self._site_properties[key][mask_or_indices]

    def _extend_site_properties_with_defaults(
        self: StructureProtocol, num_new: int = 1
    ) -> None:
        """Append zero-valued defaults with each site property dtype and trailing shape.

        Function:
            Append zero-valued defaults with each site property dtype and trailing
            shape.
        Args:
            num_new: Number of default-valued site-property rows to append.
        Returns:
            None. The documented state update or regression assertions are applied.
        Usage:
            Run with python -m unittest backend.tests.structures.test_editor_regressions -v.
        """
        for key, arr in self._site_properties.items():
            shape = list(arr.shape)
            shape[0] = num_new
            defaults = np.zeros(shape, dtype=bool if arr.dtype == bool else arr.dtype)
            self._site_properties[key] = np.concatenate([arr, defaults], axis=0)

    # =========================================================================
    # --- Basic Manipulations ---
    # =========================================================================

    def wrap_positions(self: StructureProtocol) -> "StructureProtocol":
        """Fold periodic fractional positions into [0, 1) and restore coordinate
        storage.

        Nonperiodic Cartesian molecules are left unchanged. Empty coordinate
        arrays are normalized to shape (0, 3); nonfinite coordinates are rejected.

        Function:
            Fold periodic fractional positions into [0, 1) and restore coordinate
            storage.
        Args:
            None.
        Returns:
            The receiver, supporting chained editing operations.
        Usage:
            Run with python -m unittest backend.tests.structures.test_editor_regressions -v.
        """
        coordinates = np.asarray(self.atomic_coords, dtype=float)
        if coordinates.size == 0:
            coordinates = coordinates.reshape(0, 3)
        if coordinates.shape != (self.num_atoms, 3) or not np.all(
            np.isfinite(coordinates)
        ):
            raise ValueError("Coordinates must be a finite (N,3) array.")
        self.atomic_coords = coordinates
        if not self.is_crystal:
            return self  # type: ignore

        orig_cart = self._cartesian
        self.to_direct()

        # Copy-Modify-Assign pattern to trigger internal property setters
        new_coords = self.atomic_coords.copy()

        # Apply the floor operation to get fractional remainders
        periodic = np.asarray(getattr(self, 'pbc', [True] * 3), dtype=bool)
        new_coords[:, periodic] -= np.floor(new_coords[:, periodic])

        # Precision handling: ensure no floating point errors leave values at exactly
        # 1.0
        wrapped = new_coords[:, periodic]
        wrapped[wrapped < 0] = 0.0
        wrapped[wrapped >= 1.0] = 0.0
        new_coords[:, periodic] = wrapped

        self.atomic_coords = new_coords

        # Restore the original coordinate modality (Cartesian vs Direct)
        if orig_cart:
            self.to_cartesian()

        self._log_history("wrap_positions", {})
        return self  # type: ignore

    def add_atom(
        self: StructureProtocol,
        symbol: str,
        position: List[float],
        coord_type: str = "Direct",
    ) -> "StructureProtocol":
        """Append a validated element and position, keeping every site array aligned.

        Function:
            Append a validated element and position, keeping every site array aligned.
        Args:
            symbol: Validated chemical element symbol.
            position: Finite three-component input position.
            coord_type: Direct/Fractional or Cartesian label for the documented input
                quantity.
        Returns:
            The receiver, supporting chained editing operations.
        Usage:
            structure.add_atom('H', [0.1, 0.2, 0.3])
        """
        periodictable.elements.symbol(symbol)
        pos = self._vector(position, "position")
        mode = self._coordinate_mode(coord_type)
        if mode == "fractional" and not self.is_crystal:
            raise ValueError(
                "Fractional placement requires a nonsingular periodic cell."
            )
        cartesian = (
            self.cart_coords.reshape(self.num_atoms, 3)
            if self.num_atoms
            else np.empty((0, 3))
        )
        cartesian_pos = pos if mode == "cartesian" else pos @ self.lattice_vectors
        properties = {}
        for key, value in self._site_properties.items():
            defaults = np.zeros((1,) + value.shape[1:], dtype=value.dtype)
            properties[key] = np.concatenate((value, defaults), axis=0)
        self.atomic_species = list(self.atomic_species) + [symbol]
        self.cart_coords = np.vstack((cartesian, cartesian_pos))
        self._site_properties = properties
        self._selected_atoms = np.zeros(self.num_atoms, dtype=bool)
        self.wrap_positions()
        self._log_history(
            "add_atom",
            {"symbol": symbol, "position": position, "coord_type": coord_type},
        )
        return self

    def delete_selected_atoms(
        self: StructureProtocol, indices: Optional[List[int]] = None
    ) -> "StructureProtocol":
        """Delete zero-based indices or selected sites after complete bounds validation.

        Function:
            Delete zero-based indices or selected sites after complete bounds
            validation.
        Args:
            indices: Zero-based indices; None targets the active selection or all sites
                as documented.
        Returns:
            The receiver, supporting chained editing operations.
        Usage:
            structure.delete_selected_atoms(indices=[0])
        """
        ids = (
            np.flatnonzero(self.selected_atoms)
            if indices is None
            else self._indices(indices, self.num_atoms)
        )
        if not len(ids):
            return self
        mask = np.ones(self.num_atoms, dtype=bool)
        mask[ids] = False
        coords = self.atomic_coords.reshape(self.num_atoms, 3)[mask]
        species = [symbol for symbol, keep in zip(self.atomic_species, mask) if keep]
        selection = self.selected_atoms[mask].copy()
        properties = {
            key: value[mask].copy() for key, value in self._site_properties.items()
        }
        self.atomic_species, self.atomic_coords = species, coords
        self._site_properties, self._selected_atoms = properties, selection
        if self.num_atoms:
            self.wrap_positions()
        self._log_history("delete_atoms", {"indices": ids.tolist()})
        return self

    def translate_atoms(
        self: StructureProtocol,
        vector: List[float],
        wrap: bool = True,
        indices: List[int] = None,
    ) -> "StructureProtocol":
        """Translate explicit zero-based sites by a fractional vector.

        A fractional displacement is undefined for a zero-cell molecule and is
        rejected before changing coordinate storage. Empty indices are a no-op.

        Function:
            Translate explicit zero-based sites by a fractional vector.
        Args:
            vector: Finite fractional translation vector.
            wrap: Whether to fold resulting periodic coordinates into the home cell.
            indices: Zero-based indices; None targets the active selection or all sites
                as documented.
        Returns:
            The receiver, supporting chained editing operations.
        Usage:
            Run with python -m unittest backend.tests.structures.test_editor_regressions -v.
        """
        shift = self._vector(vector)
        if not self.is_crystal:
            raise ValueError(
                "Fractional translation requires a nonsingular periodic cell; use"
                " Cartesian move_selected_atoms for molecules."
            )
        if not isinstance(wrap, (bool, np.bool_)):
            raise ValueError("wrap must be a boolean.")
        ids = (
            np.arange(self.num_atoms)
            if indices is None
            else self._indices(indices, self.num_atoms)
        )
        was_cartesian = self._cartesian
        positions = self.frac_coords.copy()
        positions[ids] += shift
        self.frac_coords = positions
        if wrap:
            self.wrap_positions()
        if was_cartesian:
            self.to_cartesian()
        self._log_history(
            "translate_atoms", {"vector": vector, "wrap": wrap, "indices": indices}
        )
        return self

    def sort_atoms(
        self: StructureProtocol,
        by: Union[str, List[str]] = "element",
        reverse: bool = False,
        coord_system: str = "fractional",
        in_place: bool = False,
    ) -> Optional["StructureProtocol"]:
        """Sort stable element blocks with last-geometric-key priority.

        Element blocks always remain primary. Sorting never wraps positions, and
        copy and in-place modes use the same geometry and property permutation.

        Function:
            Sort stable element blocks with last-geometric-key priority.
        Args:
            by: Element-block and geometric sort keys; the last geometric key has
                highest within-block priority.
            reverse: Whether to reverse geometric order and explicitly requested element
                order.
            coord_system: Fractional/Direct or Cartesian coordinate system for geometric
                sort keys.
            in_place: If True modify the receiver; otherwise return an independent
                edited copy.
        Returns:
            Edited copy if in_place is False; otherwise None.
        Usage:
            copy = structure.sort_atoms(by=['element', 'z'])
        """
        coordinate_mode = self._coordinate_mode(coord_system)
        target = self._edit_target(in_place)
        if isinstance(by, str):
            by = [by]

        if not by or any(
            not isinstance(key, str) or key.lower() not in ("element", "x", "y", "z")
            for key in by
        ):
            raise ValueError("Sort keys must be element, x, y or z.")
        if target.num_atoms <= 1:
            return None if in_place else target

        # Step 1: Identify the species sequence.
        unique_species = list(dict.fromkeys(target.atomic_species))

        # If 'element' is explicitly requested, we follow alphabetical order.
        by_lower = [c.lower() for c in by]
        if "element" in by_lower:
            unique_species = sorted(unique_species)
            if reverse:
                unique_species = unique_species[::-1]

        # Step 2: Construct the Primary Key (Element Block Index).
        species_map = {sp: i for i, sp in enumerate(unique_species)}
        macro_group_keys = np.array([species_map[sp] for sp in target.atomic_species])

        # Step 3: Build lexicographical keys.
        keys = []
        for c in by:
            cl = c.lower()
            if cl == "element":
                continue
            elif cl in ("x", "y", "z"):
                axis = "xyz".index(cl)
                coords = (
                    target.frac_coords
                    if coordinate_mode == "fractional"
                    else target.cart_coords
                )
                arr = coords[:, axis]

                # Mathematical negation handles reverse sorting without
                # destroying the stability of np.lexsort blocks.
                if reverse:
                    arr = -arr
                keys.append(arr)
            else:
                raise ValueError(f"Invalid sort axis: {c}")

        # The element block index is always the primary priority (veto power).
        keys.append(macro_group_keys)

        # Step 4: Execute Lexicographical Sort.
        order = np.lexsort(tuple(keys))

        # Step 5: Permute all data arrays.
        target.atomic_species = [target.atomic_species[i] for i in order]
        target.atomic_coords = target.atomic_coords[order]
        target._selected_atoms = target._selected_atoms[order]
        target._filter_site_properties(order)

        target._log_history(
            "sort_atoms",
            {
                "by": by,
                "reverse": reverse,
                "coord_system": coord_system,
                "in_place": in_place,
            },
        )

        if not in_place:
            return target

        return None

    def sort_by_species(self: StructureProtocol, species_order: List[str]) -> None:
        """Reorder site arrays and selection by an explicit element-block sequence.

        Function:
            Reorder site arrays and selection by an explicit element-block sequence.
        Args:
            species_order: Desired element-block order; unlisted species follow
                alphabetically.
        Returns:
            None. The documented state update or regression assertions are applied.
        Usage:
            Run with python -m unittest backend.tests.structures.test_editor_regressions -v.
        """
        if self.num_atoms <= 1:
            return

        # Create a priority map; atoms not in the list get a 'max' index penalty
        m = {s: i for i, s in enumerate(species_order)}
        mx = len(species_order)

        # Generate composite keys for stable sorting
        keys = [(m.get(s, mx), s) for s in self.atomic_species]
        order = sorted(range(self.num_atoms), key=lambda i: keys[i])

        # Apply permutation
        self.atomic_species = [self.atomic_species[i] for i in order]
        self.atomic_coords = self.atomic_coords[order]
        self._selected_atoms = self._selected_atoms[order]
        self._filter_site_properties(order)

        self._log_history("sort_by_species", {"species_order": species_order})

    def permute_axes(
        self: StructureProtocol, order: Union[List[int], List[str]]
    ) -> "StructureProtocol":
        """Permute crystallographic basis labels while preserving Cartesian vectors.

        Directional fixed-atom flags follow the relabeled crystallographic
        axes. Cartesian force, velocity and magnetic vectors remain unchanged.

        Function:
            Permute crystallographic basis labels while preserving Cartesian vectors.
        Args:
            order: Permutation of 0/1/2 or a/b/c lattice labels.
        Returns:
            The receiver, supporting chained editing operations.
        Usage:
            structure.permute_axes([1, 0, 2])
        """
        labels = {"a": 0, "b": 1, "c": 2}
        try:
            raw = [
                labels[value.lower()] if isinstance(value, str) else value
                for value in order
            ]
        except KeyError as error:
            raise ValueError("Axis labels must be a, b or c.") from error
        if any(
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))
            for value in raw
        ) or sorted(raw) != [0, 1, 2]:
            raise ValueError("Permutation must contain 0, 1 and 2 exactly once.")
        if not self.is_crystal:
            raise ValueError("Lattice permutation requires a nonsingular cell.")
        positions = self.frac_coords[:, raw]
        mask = self._fixed_mask()[:, raw] if self.fixed_atoms is not None else None
        self.lattice_vectors = self.lattice_vectors[raw].copy()
        if hasattr(self, 'pbc'):
            self.pbc = self.pbc[raw].copy()
        self.frac_coords = positions
        # Cartesian force/velocity components do not change under a basis relabeling.
        if mask is not None:
            self.fixed_atoms = mask
        self.wrap_positions()
        self._log_history("permute_axes", {"order": order})
        return self

    def swap_axes(self, axis1: str, axis2: str) -> None:
        """Swap two lattice basis labels without rotating Cartesian site vectors.

        Function:
            Swap two lattice basis labels without rotating Cartesian site vectors.
        Args:
            axis1: First lattice-axis label a/b/c or x/y/z.
            axis2: Second lattice-axis label a/b/c or x/y/z.
        Returns:
            None. The documented state update or regression assertions are applied.
        Usage:
            structure.swap_axes('a', 'b')
        """
        labels = {"a": 0, "b": 1, "c": 2, "x": 0, "y": 1, "z": 2}
        try:
            first, second = (
                labels[str(axis1).strip().lower()],
                labels[str(axis2).strip().lower()],
            )
        except KeyError as error:
            raise ValueError("Axis labels must be a/b/c or x/y/z.") from error
        if first == second:
            return
        order = [0, 1, 2]
        order[first], order[second] = order[second], order[first]
        self.permute_axes(order)
        self._log_history("swap_axes", {"axis1": axis1, "axis2": axis2})

    def modify_lattice(
        self,
        a: float = None,
        b: float = None,
        c: float = None,
        alpha: float = None,
        beta: float = None,
        gamma: float = None,
        fix_atoms_in: str = "fractional",
    ) -> None:
        """Validate requested cell parameters before preserving fractional or Cartesian
        sites.

        Function:
            Validate requested cell parameters before preserving fractional or Cartesian
            sites.
        Args:
            a: Positive first lattice-vector length in angstroms.
            b: Positive second lattice-vector length in angstroms.
            c: Positive third lattice-vector length in angstroms.
            alpha: Angle between the second and third lattice rows in degrees.
            beta: Angle between the first and third lattice rows in degrees.
            gamma: Angle between the first and second lattice rows in degrees.
            fix_atoms_in: Fractional or Cartesian position-locking/storage policy
                described above.
        Returns:
            None. The documented state update or regression assertions are applied.
        Usage:
            structure.modify_lattice(a=5.0)
        """
        mode = self._coordinate_mode(fix_atoms_in)
        if not self.is_crystal:
            raise ValueError(
                "Lattice modification requires a nonsingular initial cell."
            )
        from canvas.geometry.modeling.api.builder import StructureBuilder
        current = self.lattice_parameters()
        values = [
            current[key] if value is None else float(value)
            for key, value in zip(
                ("a", "b", "c", "alpha", "beta", "gamma"), (a, b, c, alpha, beta, gamma)
            )
        ]
        canonical = StructureBuilder._from_parameters_to_matrix(*values)
        old_canonical = StructureBuilder._from_parameters_to_matrix(
            *(current[key] for key in ("a", "b", "c", "alpha", "beta", "gamma"))
        )
        orientation = np.linalg.solve(old_canonical, self.lattice_vectors)
        new_cell = canonical @ orientation
        positions = self.cart_coords if mode == "cartesian" else self.frac_coords
        self.lattice_vectors = new_cell
        if mode == "cartesian":
            self.cart_coords = positions
        else:
            self.frac_coords = positions
        self._log_history(
            "modify_lattice",
            {
                "a": a,
                "b": b,
                "c": c,
                "alpha": alpha,
                "beta": beta,
                "gamma": gamma,
                "fix_atoms_in": fix_atoms_in,
            },
        )

    def mirror_lattice(
        self: StructureProtocol,
        normal: Sequence[float],
        point_on_plane: Sequence[float] = (0, 0, 0),
        coord_type: str = "Cartesian",
    ) -> "StructureProtocol":
        """Reflect the cell and all sites without wrapping or mutating the source.

        Function:
            Apply the Cartesian reflection H = I - 2 nn^T with unit normal n.
            Row lattice vectors transform as A H and sites as (r - p) H + p.
        Args:
            normal: Finite nonzero Cartesian plane normal.
            point_on_plane: Plane point in the requested coordinate convention.
            coord_type: Cartesian or fractional coordinates for the point only.
        Returns:
            Reflected independent structure, including polar/axial site vectors.
            Reflection reverses cell handedness and preserves atom identities.
        Usage:
            mirrored = structure.mirror_lattice([0, 0, 1])
        """
        direction = self._vector(normal, "normal", True)
        direction = direction / np.linalg.norm(direction)
        point = self._vector(point_on_plane, "point_on_plane")
        mode = self._coordinate_mode(coord_type)
        if mode == "fractional":
            if not self.is_crystal:
                raise ValueError("A fractional plane point requires a nonsingular cell.")
            point = point @ self.lattice_vectors
        reflection = np.eye(3) - 2 * np.outer(direction, direction)
        result = self._editor_copy()
        result.lattice_vectors = self.lattice_vectors @ reflection
        result.cart_coords = (self.cart_coords - point) @ reflection + point
        if not self._cartesian and result.is_crystal:
            result.to_direct()
        result._rotate_site_vectors(np.arange(result.num_atoms), reflection)
        result._log_history("mirror_lattice", {
            "normal": normal, "point_on_plane": point_on_plane,
            "coord_type": coord_type,
        })
        return result

    def rotate_lattice(
        self: StructureProtocol,
        axis: List[float],
        angle: float,
        center: List[float] = None,
        center_coord_type: str = "Cartesian",
        fix_atoms_in: str = "fractional",
    ) -> "StructureProtocol":
        """Rotate the lattice basis while preserving the chosen site coordinates.

        Cartesian mode holds physical sites and their vectors stationary.
        Fractional mode preserves f in r = f A and rotates site vectors with A.
        The lattice has no translated origin: center is retained for interface
        compatibility/axis guides and never adds a translation to the sites.

        Function:
            Rotate row lattice A to A R^T, preserving Cartesian or fractional sites.
        Args:
            axis: Rotation direction or centering axes, as described above.
            angle: Finite right-handed rotation angle in degrees.
            center: Optional axis-guide origin; not a translation of the cell origin.
            center_coord_type: Coordinate convention of the supplied guide origin.
            fix_atoms_in: Coordinate system whose site positions remain unchanged.
        Returns:
            The validated result described above; invalid input raises before mutation.
        Usage:
            copy = structure.rotate_lattice([0, 0, 1], 30.0)
        """
        rotation = self._rotation_matrix(axis, angle)
        mode = self._coordinate_mode(fix_atoms_in)
        center_mode = self._coordinate_mode(center_coord_type)
        if center is not None:
            self._vector(center, "center")
            if center_mode == "fractional" and not self.is_crystal:
                raise ValueError("A fractional center requires a nonsingular cell.")
        if mode == "fractional" and not self.is_crystal:
            raise ValueError("Fractional coordinate preservation requires a nonsingular cell.")
        positions = self.cart_coords if mode == "cartesian" else self.frac_coords
        result = self._editor_copy()
        result.lattice_vectors = self.lattice_vectors @ rotation.T
        if mode == "cartesian":
            result.cart_coords = positions
        else:
            result.frac_coords = positions
            result._rotate_site_vectors(np.arange(result.num_atoms), rotation.T)
        result._log_history(
            "rotate_lattice",
            {
                "axis": axis,
                "angle": angle,
                "center": center,
                "center_coord_type": center_coord_type,
                "fix_atoms_in": fix_atoms_in,
            },
        )
        return result

    # =========================================================================
    # --- Atom Selection ---
    # =========================================================================

    def _parse_criteria_string(self, criteria_str: str) -> Dict:
        """Parse chemical symbols and bounded one-based identifier ranges.

        Function:
            Parse chemical symbols and bounded one-based identifier ranges.
        Args:
            criteria_str: Element symbols and one-based IDs/ranges, or all.
        Returns:
            The validated result described above; invalid input raises before mutation.
        Usage:
            Run with python -m unittest backend.tests.structures.test_editor_regressions -v.
        """
        s = criteria_str.replace(",", " ").strip().lower()
        if s == "all":
            return {}
        parts = s.split()
        syms, inds = [], []
        for p in parts:
            if p.isalpha():
                try:
                    syms.append(periodictable.elements.symbol(p.capitalize()).symbol)
                except ValueError:
                    raise ValueError(f"Invalid symbol: {p}")
            elif p.replace("-", "").isdigit():
                inds.append(p)
            else:
                raise ValueError(f"Unknown criteria: {p}")

        p_inds = []
        for i in inds:
            if "-" in i:
                start, end = map(int, i.split("-"))
                if min(start, end) < 1 or max(start, end) > self.num_atoms:
                    raise IndexError("Selection identifier is outside the structure.")
                p_inds.extend(range(min(start, end), max(start, end) + 1))
            else:
                p_inds.append(int(i))

        res = {}
        if syms:
            res["atom_symbols"] = sorted(list(set(syms)))
        if p_inds:
            res["atom_indices"] = sorted(list(set(p_inds)))
        if not res:
            raise ValueError("No valid criteria")
        return res

    def _get_selection_mask(self: StructureProtocol, **kwargs) -> np.ndarray:
        """Select the union of validated criteria, preserving the legacy union policy.

        atom_indices and target_ids are one-based; target_indices is zero-based.
        target_species and x/y/z_frac_range remain supported aliases. Explicit
        empty criteria select nothing; unknown keywords raise rather than select all.

        Function:
            Select the union of validated criteria, preserving the legacy union policy.
        Args:
            **kwargs: Legacy selection criteria, aliases or perturbation amplitude
                options.
        Returns:
            The validated result described above; invalid input raises before mutation.
        Usage:
            Run with python -m unittest backend.tests.structures.test_editor_regressions -v.
        """
        options = dict(kwargs)
        aliases = {"target_ids": "atom_indices", "target_species": "atom_symbols"}
        for alias, canonical in aliases.items():
            if alias in options:
                if canonical in options and options[canonical] is not None:
                    raise ValueError(f"Provide only one of {alias} and {canonical}.")
                options[canonical] = options.pop(alias)
        if "target_indices" in options:
            values = options.pop("target_indices")
            if values is not None:
                if options.get("atom_indices") is not None:
                    raise ValueError(
                        "Do not mix zero-based and one-based selection identifiers."
                    )
                options["atom_indices"] = (
                    self._indices(values, self.num_atoms) + 1
                ).tolist()
        ranges = dict(options.get("coord_range") or {})
        for axis in "xyz":
            alias = axis + "_frac_range"
            if alias in options:
                value = options.pop(alias)
                if value is not None:
                    if (
                        self._coordinate_mode(options.get("coord_range_type", "Direct"))
                        != "fractional"
                    ):
                        raise ValueError(
                            "Fractional range aliases cannot be combined with Cartesian"
                            " ranges."
                        )
                    ranges[axis] = value
                    options["coord_range_type"] = "Direct"
        if ranges:
            options["coord_range"] = ranges
        allowed = {
            "atom_indices",
            "atom_symbols",
            "coord_range",
            "coord_range_type",
            "sphere_selection",
        }
        unknown = set(options) - allowed
        if unknown:
            raise ValueError(f"Unknown selection options: {sorted(unknown)}")
        mask = np.zeros(self.num_atoms, dtype=bool)
        criteria = False
        if options.get("atom_indices") is not None:
            criteria = True
            ids = self._indices(options["atom_indices"], self.num_atoms, one_based=True)
            mask[ids] = True
        if options.get("atom_symbols") is not None:
            criteria = True
            symbols = options["atom_symbols"]
            symbols = [symbols] if isinstance(symbols, str) else list(symbols)
            for symbol in symbols:
                periodictable.elements.symbol(symbol)
            mask |= np.isin(self.atomic_species, symbols)
        if options.get("coord_range") is not None:
            criteria = True
            mode = self._coordinate_mode(options.get("coord_range_type", "Direct"))
            if mode == "fractional" and not self.is_crystal:
                raise ValueError("Fractional ranges require a nonsingular cell.")
            coords = self.cart_coords if mode == "cartesian" else self.frac_coords
            inside = np.ones(self.num_atoms, dtype=bool)
            for axis, interval in options["coord_range"].items():
                if axis.lower() not in ("x", "y", "z"):
                    raise ValueError("Range axes must be x, y or z.")
                bounds = np.asarray(interval, dtype=float)
                if bounds.shape != (2,) or not np.all(np.isfinite(bounds)):
                    raise ValueError("A coordinate range requires two finite bounds.")
                values = coords[:, "xyz".index(axis.lower())]
                if bounds[0] > bounds[1]:
                    if mode != "fractional" or not getattr(self, 'pbc', [True]*3)["xyz".index(axis.lower())]:
                        raise ValueError("Open-axis and Cartesian range bounds must be increasing.")
                    inside &= (values % 1 >= bounds[0]) | (values % 1 <= bounds[1])
                else:
                    inside &= (values >= bounds[0]) & (values <= bounds[1])
            mask |= inside
        if options.get("sphere_selection") is not None:
            criteria = True
            sphere = options["sphere_selection"]
            center = self._vector(sphere["center"], "sphere center")
            radius = float(sphere["radius"])
            if not np.isfinite(radius) or radius < 0:
                raise ValueError("Sphere radius must be finite and nonnegative.")
            mode = self._coordinate_mode(sphere.get("coord_type", "Cartesian"))
            if mode == "fractional":
                if not self.is_crystal:
                    raise ValueError("A fractional center requires a nonsingular cell.")
                center = center @ self.lattice_vectors
            difference = self.cart_coords - center
            if self.is_crystal:
                from canvas.geometry.geometry.periodic_geometry import minimum_image
                periodic = np.asarray(getattr(self, 'pbc', [True]*3), dtype=bool)
                if periodic.any():
                    difference = minimum_image(difference, self.lattice_vectors[periodic])
            mask |= np.linalg.norm(difference, axis=1) <= radius
        return mask if criteria else np.ones(self.num_atoms, dtype=bool)

    @property
    def selected_atoms(self: StructureProtocol) -> np.ndarray:
        """Access or assign the validated site-selection state.

        Function:
            Access or assign the validated site-selection state.
        Args:
            None.
        Returns:
            The validated result described above; invalid input raises before mutation.
        Usage:
            structure.selected_atoms = [1]
        """
        if len(self._selected_atoms) != self.num_atoms:
            self._selected_atoms = np.zeros(self.num_atoms, dtype=bool)
        return self._selected_atoms

    @selected_atoms.setter
    def selected_atoms(
        self: StructureProtocol, value: Union[dict, list, np.ndarray]
    ) -> None:
        """Access or assign the validated site-selection state.

        Function:
            Access or assign the validated site-selection state.
        Args:
            value: Validated selection mask, one-based identifier list, or criteria
                dictionary.
        Returns:
            The validated result described above; invalid input raises before mutation.
        Usage:
            structure.selected_atoms = [1]
        """
        if isinstance(value, dict):
            mask = self._get_selection_mask(**value)
        elif isinstance(value, list):
            values = np.asarray(value)
            if values.dtype.kind == "b":
                if values.shape != (self.num_atoms,):
                    raise ValueError("Boolean mask length must equal the atom count.")
                mask = values.copy()
            else:
                mask = np.zeros(self.num_atoms, dtype=bool)
                mask[self._indices(value, self.num_atoms, one_based=True)] = True
        elif isinstance(value, np.ndarray):
            if value.dtype.kind != "b" or value.shape != (self.num_atoms,):
                raise ValueError("Array selections must be boolean with shape (N,).")
            mask = value.copy()
        else:
            raise TypeError(
                "Selection must be a criteria dictionary, ID list or boolean mask."
            )
        self._selected_atoms = mask

    def select_atoms(
        self: StructureProtocol,
        criteria_str: Optional[str] = None,
        **kwargs,
    ) -> None:
        """Updates the internal state to select specific atomic regions or elements.

        Function:
            Updates the internal state to select specific atomic regions or elements.
        Args:
            criteria_str: Element symbols and one-based IDs/ranges, or all.
            **kwargs: Legacy selection criteria, aliases or perturbation amplitude
                options.
        Returns:
            None. The documented state update or regression assertions are applied.
        Usage:
            structure.select_atoms(target_species=['O'])
        """
        method = kwargs.pop("method", "set").lower()
        mask = None
        if criteria_str:
            if criteria_str.strip().lower() == "all":
                self._get_selection_mask(**kwargs)
                mask = np.ones(self.num_atoms, dtype=bool)
            else:
                parsed = self._parse_criteria_string(criteria_str)
                if set(parsed) & set(kwargs):
                    raise ValueError("Selection criteria were specified twice.")
                mask = self._get_selection_mask(**dict(parsed, **kwargs))
        else:
            mask = (
                self._get_selection_mask(**kwargs)
                if kwargs
                else np.ones(self.num_atoms, dtype=bool)
            )

        if len(self._selected_atoms) != self.num_atoms:
            self._selected_atoms = np.zeros(self.num_atoms, dtype=bool)

        if method == "set":
            self._selected_atoms = mask
        elif method == "add":
            self._selected_atoms |= mask
        elif method == "unselect":
            self._selected_atoms &= ~mask
        elif method == "invert":
            self._selected_atoms = (
                ~self._selected_atoms if not criteria_str and not kwargs else ~mask
            )
        elif method == "toggle":
            self._selected_atoms ^= mask
        else:
            raise ValueError(f"Invalid method: {method}")

        self._log_history(
            "select_atoms", {"criteria_str": criteria_str, "kwargs": kwargs}
        )

    # =========================================================================
    # --- Selection Actions ---
    # =========================================================================

    def move_selected_atoms(
        self: StructureProtocol,
        translation_vector: Union[List[float], np.ndarray],
        coord_type: str = "Direct",
        wrap: bool = True,
        in_place: bool = True,
    ) -> Optional["StructureProtocol"]:
        """Move selected sites, wrapping only those sites in either input mode.

        Function:
            Move selected sites and apply the same wrapping policy for either input
            mode.
        Args:
            translation_vector: Input value for the operation described above.
            coord_type: Direct/Fractional or Cartesian label for the documented input
                quantity.
            wrap: Whether to fold resulting periodic coordinates into the home cell.
            in_place: If True modify the receiver; otherwise return an independent
                edited copy.
        Returns:
            Edited copy if in_place is False; otherwise None.
        Usage:
            copy = structure.move_selected_atoms([1, 0, 0], 'Cartesian', in_place=False)
        """
        vector = self._vector(translation_vector, "translation_vector")
        mode = self._coordinate_mode(coord_type)
        if mode == "fractional" and not self.is_crystal:
            raise ValueError("Fractional movement requires a nonsingular cell.")
        if not isinstance(wrap, (bool, np.bool_)):
            raise ValueError("wrap must be a boolean.")
        t = self._edit_target(in_place)
        indices = np.flatnonzero(t.selected_atoms)
        if not len(indices):
            return None if in_place else t
        was_cartesian = t._cartesian
        periodic = np.asarray(getattr(t, 'pbc', [True]*3), dtype=bool)
        if mode == "fractional":
            positions = t.frac_coords.copy()
            positions[indices] += vector
            if wrap:
                positions[np.ix_(indices, periodic)] %= 1.0
            t.frac_coords = positions
            if was_cartesian:
                t.to_cartesian()
        else:
            positions = t.cart_coords
            positions[indices] += vector
            if wrap and t.is_crystal:
                fractional = positions[indices] @ np.linalg.inv(t.lattice_vectors)
                fractional[:, periodic] %= 1.0
                positions[indices] = fractional @ t.lattice_vectors
            t.cart_coords = positions
            if not was_cartesian and t.is_crystal:
                t.to_direct()

        t._log_history(
            "move_selected_atoms",
            {
                "translation_vector": translation_vector,
                "coord_type": coord_type,
                "wrap": wrap,
                "in_place": in_place,
            },
        )
        return None if in_place else t

    def substitute_selected_atoms(self: StructureProtocol, new_symbol: str) -> None:
        """Replace selected chemical symbols after validating the replacement element.

        Function:
            Replace selected chemical symbols after validating the replacement element.
        Args:
            new_symbol: Replacement chemical element symbol.
        Returns:
            None. The documented state update or regression assertions are applied.
        Usage:
            Run with python -m unittest backend.tests.structures.test_editor_regressions -v.
        """
        # Validate the elemental symbol
        try:
            # Requires the 'periodictable' package or a similar internal registry
            from periodictable import elements

            elements.symbol(new_symbol)
        except (ValueError, ImportError):
            # Fallback validation if the library is missing or symbol is invalid
            valid_symbols = [
                "H",
                "He",
                "Li",
                "Be",
                "B",
                "C",
                "N",
                "O",
                "F",
                "Ne",
            ]  # ... simplified list
            if new_symbol not in valid_symbols:
                raise ValueError(
                    f"'{new_symbol}' is not a valid periodic element symbol."
                )

        # Resolve indices of atoms currently marked as 'Selected'
        idx = np.where(self.selected_atoms)[0]
        if not len(idx):
            return

        # Perform the elemental substitution
        for i in idx:
            self.atomic_species[i] = new_symbol

        self._log_history("substitute_selected_atoms", {"new_symbol": new_symbol})

    def rotate_selected_atoms(
        self: StructureProtocol,
        axis: Union[List[float], np.ndarray],
        angle: float,
        center: Optional[Union[List[float], np.ndarray]] = None,
        coord_type: str = "Cartesian",
        in_place: bool = True,
    ) -> Optional["StructureProtocol"]:
        """Rotate selected positions and recognized Cartesian site vectors.

        An omitted center is the arithmetic Cartesian mean of the supplied
        selected coordinates; a split molecule should be unwrapped first.

        Function:
            Rotate selected positions and recognized Cartesian site vectors.
        Args:
            axis: Rotation direction or centering axes, as described above.
            angle: Finite right-handed rotation angle in degrees.
            center: Optional pivot or centering flag, as described above.
            coord_type: Direct/Fractional or Cartesian label for the documented input
                quantity.
            in_place: If True modify the receiver; otherwise return an independent
                edited copy.
        Returns:
            Edited copy if in_place is False; otherwise None.
        Usage:
            structure.rotate_selected_atoms([0, 0, 1], 30.0)
        """
        rotation = self._rotation_matrix(axis, angle)
        mode = self._coordinate_mode(coord_type)
        pivot = None if center is None else self._vector(center, "center")
        if pivot is not None and mode == "fractional":
            if not self.is_crystal:
                raise ValueError("A fractional center requires a nonsingular cell.")
            pivot = pivot @ self.lattice_vectors
        t = self._edit_target(in_place)
        indices = np.flatnonzero(t.selected_atoms)
        if not len(indices):
            return None if in_place else t
        positions = t.cart_coords
        pivot = positions[indices].mean(axis=0) if pivot is None else pivot
        positions[indices] = (positions[indices] - pivot) @ rotation.T + pivot
        was_cartesian = t._cartesian
        t.cart_coords = positions
        t._rotate_site_vectors(indices, rotation.T)
        if not was_cartesian and t.is_crystal:
            t.to_direct()
        t.wrap_positions()
        t._log_history(
            "rotate_selected_atoms",
            {
                "axis": axis,
                "angle": angle,
                "center": center,
                "coord_type": coord_type,
                "in_place": in_place,
            },
        )
        return None if in_place else t

    def perturb_selected_atoms(
        self: StructureProtocol,
        distance: Union[float, Dict[str, Any]] = 0.02,
        directions: Sequence[bool] = (True, True, True),
        mass_weighted: bool = False,
        preserve_com: bool = True,
        in_place: bool = True,
        **kwargs: Any,
    ) -> Optional["StructureProtocol"]:
        """Perturb selected sites with the legacy random-noise and mass-weighting
        scheme.

        Dictionary options are resolved before the mutation target is chosen.
        The global NumPy RNG, normalized uniform-cube noise, mass scaling and
        center-of-mass correction retain their existing numerical conventions.

        Function:
            Perturb selected sites with the legacy random-noise and mass-weighting
            scheme.
        Args:
            distance: Nonnegative perturbation amplitude in angstroms or a legacy
                parameter dictionary.
            directions: Enabled Cartesian noise axes or constraint labels, as documented
                above.
            mass_weighted: Whether to scale noise amplitudes inversely with square-root
                mass.
            preserve_com: Whether to remove mass-weighted center-of-mass drift from the
                perturbation.
            in_place: If True modify the receiver; otherwise return an independent
                edited copy.
            **kwargs: Legacy selection criteria, aliases or perturbation amplitude
                options.
        Returns:
            Edited copy if in_place is False; otherwise None.
        Usage:
            structure.perturb_selected_atoms(0.02, in_place=False)
        """
        # Determine whether to modify in-place or operate on a cloned object

        # Parse parameter dictionary or keyword argument fallbacks (resolving distance
        # vs amplitude)
        amplitude_val = 0.02
        if isinstance(distance, dict):
            amplitude_val = float(
                distance.get("distance", distance.get("amplitude", 0.02))
            )
            directions = distance.get("directions", directions)
            mass_weighted = distance.get("mass_weighted", mass_weighted)
            preserve_com = distance.get("preserve_com", preserve_com)
            in_place = distance.get("in_place", in_place)
        else:
            amplitude_val = float(kwargs.get("amplitude", distance))

        if not np.isfinite(amplitude_val) or amplitude_val < 0:
            raise ValueError("Perturbation amplitude must be finite and nonnegative.")
        direction_array = np.asarray(directions)
        if direction_array.shape != (3,) or direction_array.dtype.kind != "b":
            raise ValueError("directions must be three booleans.")
        if not isinstance(mass_weighted, (bool, np.bool_)) or not isinstance(
            preserve_com, (bool, np.bool_)
        ):
            raise ValueError("mass_weighted and preserve_com must be booleans.")
        t = self._edit_target(in_place)

        # Resolve targeted atomic indices using the internal boolean selection mask
        idx = np.where(t.selected_atoms)[0]
        if not len(idx):
            return None if in_place else t

        num_selected = len(idx)

        # Preserve the original coordinate state (Direct/Cartesian) before
        # transformation
        orig_is_direct = not t._cartesian
        t.to_cartesian()

        # Copy Cartesian coordinate array to enforce setter synchronization
        new_coords = t.atomic_coords.copy()
        selected_coords = new_coords[idx]

        # Generate 3D uniform random noise vectors within range [-1.0, 1.0]
        random_noise = np.random.uniform(-1.0, 1.0, size=(num_selected, 3))

        # Apply anisotropic directional masking across Cartesian axes (x, y, z)
        dir_mask = np.array(directions, dtype=float)
        random_noise *= dir_mask

        # Normalize displacement vectors and scale to the target amplitude (Å)
        norms = np.linalg.norm(random_noise, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        displacement = (random_noise / norms) * amplitude_val

        # Extract atomic relative masses for mass-weighting and COM drift correction
        atomic_masses = np.ones(num_selected, dtype=float)
        try:
            import periodictable

            for i, atom_idx in enumerate(idx):
                symbol = t.atomic_species[atom_idx]
                atomic_masses[i] = getattr(periodictable.elements, symbol).mass
        except (ImportError, AttributeError):
            pass

        # Apply mass-weighted perturbation scaling: Δr_i ∝ 1 / \sqrt{m_i}
        if mass_weighted:
            mass_factors = 1.0 / np.sqrt(atomic_masses)
            mass_factors /= np.mean(mass_factors)
            displacement *= mass_factors[:, np.newaxis]

        # Apply initial randomized perturbations to selected atomic coordinates
        selected_coords += displacement

        # Enforce Center of Mass (COM) drift cancellation to prevent net translation
        if preserve_com:
            net_com_shift = np.sum(
                displacement * atomic_masses[:, np.newaxis], axis=0
            ) / np.sum(atomic_masses)
            selected_coords -= net_com_shift

        # Synchronize updated atomic coordinates back to the structure instance
        new_coords[idx] = selected_coords
        t.atomic_coords = new_coords

        # Restore original coordinate system state and apply periodic boundary wrapping
        if orig_is_direct:
            t.to_direct()

        t.wrap_positions()

        # Append execution record to history for ATOMKIT Studio timeline tracking
        t._log_history(
            "perturb_selected_atoms",
            {
                "distance": amplitude_val,
                "directions": list(directions),
                "mass_weighted": mass_weighted,
                "preserve_com": preserve_com,
                "in_place": in_place,
            },
        )

        return None if in_place else t

    def fix_selected_atoms(
        self: StructureProtocol, directions: Optional[List[str]] = None
    ) -> None:
        """Update selected directional constraints from validated whole-atom or axis
        masks.

        Function:
            Update selected directional constraints from validated whole-atom or axis
            masks.
        Args:
            directions: Enabled Cartesian noise axes or constraint labels, as documented
                above.
        Returns:
            None. The documented state update or regression assertions are applied.
        Usage:
            Run with python -m unittest backend.tests.structures.test_editor_regressions -v.
        """
        axes = [0, 1, 2] if directions is None else []
        if directions is not None:
            for direction in directions:
                if not isinstance(direction, str) or direction.lower() not in (
                    "x",
                    "y",
                    "z",
                ):
                    raise ValueError("Constraint directions must be x, y or z.")
                axes.append("xyz".index(direction.lower()))
        indices = np.flatnonzero(self.selected_atoms)
        mask = self._fixed_mask()
        if len(indices) and len(axes):
            mask[np.ix_(indices, axes)] = True
            self.fixed_atoms = mask
        self._log_history("fix_selected_atoms", {"directions": directions})

    def free_selected_atoms(
        self: StructureProtocol, directions: Optional[List[str]] = None
    ) -> None:
        """Update selected directional constraints from validated whole-atom or axis
        masks.

        Function:
            Update selected directional constraints from validated whole-atom or axis
            masks.
        Args:
            directions: Enabled Cartesian noise axes or constraint labels, as documented
                above.
        Returns:
            None. The documented state update or regression assertions are applied.
        Usage:
            Run with python -m unittest backend.tests.structures.test_editor_regressions -v.
        """
        axes = [0, 1, 2] if directions is None else []
        if directions is not None:
            for direction in directions:
                if not isinstance(direction, str) or direction.lower() not in (
                    "x",
                    "y",
                    "z",
                ):
                    raise ValueError("Constraint directions must be x, y or z.")
                axes.append("xyz".index(direction.lower()))
        indices = np.flatnonzero(self.selected_atoms)
        mask = self._fixed_mask()
        if len(indices) and len(axes):
            mask[np.ix_(indices, axes)] = False
            self.fixed_atoms = mask
        self._log_history("free_selected_atoms", {"directions": directions})

    def mirror_selected_atoms(
        self: StructureProtocol,
        normal: Sequence[float],
        point_on_plane: Sequence[float] = (0, 0, 0),
        coord_type: str = "Cartesian",
        in_place: bool = True,
    ) -> Optional["StructureProtocol"]:
        """Validate the reflection plane before duplicating and reflecting selected
        sites.

        normal is Cartesian; coord_type applies to point_on_plane. Polar
        vectors reflect with the positions, while vector magnetic moments
        transform as axial vectors. Invalid input cannot partially append atoms.

        Function:
            Validate the reflection plane before duplicating and reflecting selected
            sites.
        Args:
            normal: Finite nonzero Cartesian normal of the mirror plane.
            point_on_plane: Finite point on the mirror plane in the requested coordinate
                convention.
            coord_type: Direct/Fractional or Cartesian label for the documented input
                quantity.
            in_place: If True modify the receiver; otherwise return an independent
                edited copy.
        Returns:
            Edited copy if in_place is False; otherwise None.
        Usage:
            copy = structure.mirror_selected_atoms([0, 0, 1], in_place=False)
        """
        normal_vector = self._vector(normal, "normal", True)
        normal_vector = normal_vector / np.linalg.norm(normal_vector)
        point = self._vector(point_on_plane, "point_on_plane")
        mode = self._coordinate_mode(coord_type)
        if mode == "fractional":
            if not self.is_crystal:
                raise ValueError(
                    "A fractional plane point requires a nonsingular cell."
                )
            point = point @ self.lattice_vectors
        reflection = np.eye(3) - 2 * np.outer(normal_vector, normal_vector)
        t = self._edit_target(in_place)
        indices = np.flatnonzero(t.selected_atoms)
        if not len(indices):
            return None if in_place else t
        positions = t.cart_coords
        mirrored = (positions[indices] - point) @ reflection + point
        properties = {
            key: np.concatenate((value, value[indices]), axis=0)
            for key, value in t._site_properties.items()
        }
        was_cartesian = t._cartesian
        old_count = t.num_atoms
        t.atomic_species = list(t.atomic_species) + [
            t.atomic_species[index] for index in indices
        ]
        t.cart_coords = np.vstack((positions, mirrored))
        t._site_properties = properties
        new_indices = np.arange(old_count, t.num_atoms)
        t._rotate_site_vectors(new_indices, reflection)
        t._selected_atoms = np.zeros(t.num_atoms, dtype=bool)
        t._selected_atoms[new_indices] = True
        if not was_cartesian and t.is_crystal:
            t.to_direct()
        t.wrap_positions()
        t._log_history(
            "mirror_selected_atoms",
            {
                "normal": normal,
                "point_on_plane": point_on_plane,
                "coord_type": coord_type,
                "in_place": in_place,
            },
        )
        return None if in_place else t

    def duplicate_selected_atoms(
        self: StructureProtocol, in_place: bool = True
    ) -> Optional["StructureProtocol"]:
        """Append copies of selected sites and all indexed properties, selecting only
        clones.

        Function:
            Append copies of selected sites and all indexed properties, selecting only
            clones.
        Args:
            in_place: If True modify the receiver; otherwise return an independent
                edited copy.
        Returns:
            Edited copy if in_place is False; otherwise None.
        Usage:
            Run with python -m unittest backend.tests.structures.test_editor_regressions -v.
        """
        # Determine whether to operate on self or a deep copy
        t = self._edit_target(in_place)

        # Identify the 0-based indices of the currently selected atoms
        idx = np.where(t.selected_atoms)[0]

        # Guard clause: If no atoms are selected, no duplication occurs
        if not len(idx):
            return None if in_place else t

        # Phase 1: Species and Coordinate Duplication
        # Append species strings to the list
        t.atomic_species.extend([t.atomic_species[i] for i in idx])

        # Append coordinates to the (N, 3) matrix (triggers setter synchronization)
        t.atomic_coords = np.vstack([t.atomic_coords, t.atomic_coords[idx]])

        # Phase 2: Site Properties Synchronization
        # Ensure that metadata like 'fixed_atoms' or 'magmom' is cloned for the new
        # atoms
        for k, v in t._site_properties.items():
            t._site_properties[k] = np.concatenate([v, v[idx]], axis=0)

        # Phase 3: Selection State Migration
        # Create a new boolean mask of length N_new
        m = np.zeros(t.num_atoms, dtype=bool)

        # Set the mask to True only for the newly appended indices
        new_atom_range = range(t.num_atoms - len(idx), t.num_atoms)
        m[list(new_atom_range)] = True

        # Update the structure's selection state
        t.selected_atoms = m

        # Apply periodic boundary constraints to ensure all atoms are in-cell
        t.wrap_positions()

        t._log_history("duplicate_selected_atoms", {"in_place": in_place})

        return None if in_place else t

    def merge_overlapping_atoms(
        self: StructureProtocol,
        tolerance: float = 0.1,
        in_place: bool = True,
    ) -> Optional["StructureProtocol"]:
        """Merge same-species connected overlap clusters using exact periodic distances.

        Exact duplicates are included. Molecules remain in Cartesian space.
        Periodic clusters are unwrapped along their neighbor graph before
        averaging. Boolean properties retain the legacy logical-AND policy;
        other properties come from the lowest-index representative. Different
        chemical species are never deleted merely because positions overlap.

        Function:
            Merge same-species connected overlap clusters using exact periodic
            distances.
        Args:
            tolerance: Nonnegative Cartesian distance tolerance in angstroms.
            in_place: If True modify the receiver; otherwise return an independent
                edited copy.
        Returns:
            Edited copy if in_place is False; otherwise None.
        Usage:
            copy = structure.merge_overlapping_atoms(0.1, in_place=False)
        """
        if not np.isfinite(tolerance) or tolerance < 0:
            raise ValueError("tolerance must be finite and nonnegative.")
        t = self._edit_target(in_place)
        if t.num_atoms < 2:
            return None if in_place else t
        positions = t.cart_coords
        parent = np.arange(t.num_atoms)
        edges = [[] for _ in range(t.num_atoms)]

        def find(index):
            """Find a cluster root with iterative path compression.

            Function:
                Find a cluster root with iterative path compression.
            Args:
                index: Zero-based site or cluster index.
            Returns:
                The validated result described above; invalid input raises before
                mutation.
            Usage:
                Run with python -m unittest backend.tests.structures.test_editor_regressions -v.
            """
            while parent[index] != index:
                parent[index] = parent[parent[index]]
                index = parent[index]
            return int(index)

        for first in range(t.num_atoms - 1):
            displacement = positions[first + 1 :] - positions[first]
            if t.is_crystal:
                from canvas.geometry.geometry.periodic_geometry import minimum_image
                periodic = np.asarray(getattr(t, 'pbc', [True]*3), dtype=bool)
                if periodic.any():
                    displacement = minimum_image(displacement, t.lattice_vectors[periodic])
            neighbors = np.flatnonzero(
                np.linalg.norm(displacement, axis=1) <= tolerance
            )
            for offset in neighbors:
                second = first + 1 + int(offset)
                if t.atomic_species[first] != t.atomic_species[second]:
                    continue
                vector = displacement[offset]
                edges[first].append((second, vector))
                edges[second].append((first, -vector))
                left, right = find(first), find(second)
                parent[max(left, right)] = min(left, right)
        groups = {}
        for index in range(t.num_atoms):
            groups.setdefault(find(index), []).append(index)
        coordinates, symbols = [], []
        properties = {key: [] for key in t._site_properties}
        for root, indices in sorted(groups.items()):
            unwrapped = {root: positions[root]}
            queue = [root]
            for index in queue:
                for neighbor, vector in edges[index]:
                    if neighbor not in unwrapped:
                        unwrapped[neighbor] = unwrapped[index] + vector
                        queue.append(neighbor)
            coordinates.append(np.mean([unwrapped[index] for index in indices], axis=0))
            symbols.append(t.atomic_species[root])
            for key, value in t._site_properties.items():
                properties[key].append(
                    np.all(value[indices], axis=0)
                    if value.dtype.kind == "b"
                    else value[root]
                )
        was_cartesian = t._cartesian
        t.atomic_species = symbols
        t.cart_coords = np.asarray(coordinates).reshape(-1, 3)
        t._site_properties = {
            key: np.asarray(value, dtype=self._site_properties[key].dtype)
            for key, value in properties.items()
        }
        t._selected_atoms = np.zeros(t.num_atoms, dtype=bool)
        if not was_cartesian and t.is_crystal:
            t.to_direct()
        t.wrap_positions()
        t._log_history(
            "merge_overlapping_atoms", {"tolerance": tolerance, "in_place": in_place}
        )
        return None if in_place else t

    def center_atoms(
        self: StructureProtocol,
        axis: Union[int, Sequence] = (True, True, True),
        in_place: bool = True,
    ) -> Optional["StructureProtocol"]:
        """Center selected axes using a periodic empty-gap cut or molecular Cartesian
        bounds.

        For a zero-cell molecule, the selected Cartesian bounding-box centers
        are moved to the origin. Boolean axes must have exactly three entries.

        Function:
            Center selected axes using a periodic empty-gap cut or molecular Cartesian
            bounds.
        Args:
            axis: Rotation direction or centering axes, as described above.
            in_place: If True modify the receiver; otherwise return an independent
                edited copy.
        Returns:
            Edited copy if in_place is False; otherwise None.
        Usage:
            structure.center_atoms(axis=(False, False, True))
        """
        axes = self._axes(axis)
        t = self._edit_target(in_place)
        if not t.num_atoms or not len(axes):
            return None if in_place else t
        was_cartesian = t._cartesian
        if t.is_crystal:
            positions = t.frac_coords.copy()
            for coordinate in axes:
                if not getattr(t, 'pbc', [True]*3)[coordinate]:
                    values = positions[:, coordinate]
                    positions[:, coordinate] += .5 - (values.min() + values.max()) / 2
                    continue
                values = positions[:, coordinate] % 1.0
                ordered = np.sort(values)
                gaps = np.diff(np.r_[ordered, ordered[0] + 1])
                # Put the boundary through the largest empty interval, not at 0.5.
                start = ordered[(int(np.argmax(gaps)) + 1) % len(ordered)]
                unwrapped = (values - start) % 1.0 + start
                shift = 0.5 - (unwrapped.min() + unwrapped.max()) / 2
                positions[:, coordinate] = (values + shift) % 1.0
            t.frac_coords = positions
            if was_cartesian:
                t.to_cartesian()
        else:
            positions = t.cart_coords.reshape(t.num_atoms, 3)
            for coordinate in axes:
                values = positions[:, coordinate]
                positions[:, coordinate] -= (values.min() + values.max()) / 2
            t.cart_coords = positions
        t._log_history("center_atoms", {"axis": axis, "in_place": in_place})
        return None if in_place else t

    @staticmethod
    def _minimum_image(displacements, lattice):
        """

        Function:

        Args:
            displacements: Cartesian row displacements with a trailing spatial axis.
            lattice: Independent periodic basis rows in the displacement coordinate
                space.
        Returns:
            The validated result described above; invalid input raises before mutation.
        Usage:
            closest = structure._minimum_image(displacements, lattice)
        """
        vectors = np.asarray(displacements, dtype=float)
        basis = np.asarray(lattice, dtype=float)
        metric = basis @ basis.T
        diagonal = np.diag(metric)
        if np.all(diagonal > 1e-24) and np.array_equal(metric, np.diag(diagonal)):
            coefficients = (vectors @ basis.T) / diagonal
            return vectors - np.rint(coefficients) @ basis
        q_matrix, r_matrix = np.linalg.qr(basis.T, mode="reduced")
        rank = len(basis)
        if np.any(np.abs(np.diag(r_matrix)) < 1e-12):
            raise ValueError("Periodic lattice vectors must be independent.")
        output = []
        for vector in vectors.reshape(-1, basis.shape[1]):
            projected = vector @ q_matrix
            nearest = np.zeros(rank, dtype=int)
            for level in range(rank - 1, -1, -1):
                remaining = projected[level] - r_matrix[level] @ nearest
                nearest[level] = int(np.rint(remaining / r_matrix[level, level]))
            residual = projected - r_matrix @ nearest
            best = [float(residual @ residual), nearest.copy()]
            candidate = np.zeros(rank, dtype=int)

            def search(level, squared):
                """

                Function:

                Args:
                    level: Current triangular-system level during closest-vector search.
                    squared: Accumulated squared residual in the closest-vector search.
                Returns:
                    The validated result described above; invalid input raises before
                    mutation.
                Usage:
                    Run with python -m unittest backend.tests.structures.test_editor_regressions -v.
                """
                if level < 0:
                    if squared < best[0] - 1e-24:
                        best[:] = [squared, candidate.copy()]
                    return
                remaining = projected[level] - (
                    r_matrix[level, level + 1 :] @ candidate[level + 1 :]
                )
                center = remaining / r_matrix[level, level]
                radius = np.sqrt(max(0.0, best[0] - squared) + 1e-24)
                radius /= abs(r_matrix[level, level])
                lower = int(np.ceil(center - radius - 1e-12))
                upper = int(np.floor(center + radius + 1e-12))
                values = sorted(range(lower, upper + 1), key=lambda n: abs(n - center))
                for value in values:
                    error = remaining - r_matrix[level, level] * value
                    if squared + error * error <= best[0] + 1e-22:
                        candidate[level] = value
                        search(level - 1, squared + error * error)

            search(rank - 1, 0.0)
            output.append(vector - best[1] @ basis)
        return np.asarray(output).reshape(vectors.shape)

    def _editor_copy(self):
        """Copy geometry, indexed properties, selection and provenance.

        Function:
            Copy geometry, indexed properties, selection and provenance.
        Args:
            None.
        Returns:
            The validated result described above; invalid input raises before mutation.
        Usage:
            Run with python -m unittest backend.tests.structures.test_editor_regressions -v.
        """
        target = self.copy()
        target.history = copy.deepcopy(getattr(self, "history", []))
        if np.asarray(target.atomic_coords).size == 0:
            target.atomic_coords = np.empty((0, 3), dtype=float)
        return target

    def _edit_target(self, in_place):
        """Resolve an explicitly boolean in-place policy before editing.

        Function:
            Resolve an explicitly boolean in-place policy before editing.
        Args:
            in_place: If True modify the receiver; otherwise return an independent
                edited copy.
        Returns:
            Edited copy if in_place is False; otherwise None.
        Usage:
            Run with python -m unittest backend.tests.structures.test_editor_regressions -v.
        """
        if not isinstance(in_place, (bool, np.bool_)):
            raise ValueError("in_place must be a boolean.")
        return self if in_place else self._editor_copy()

    @staticmethod
    def _vector(value, name="vector", nonzero=False):
        """Validate a finite three-dimensional Cartesian or fractional vector.

        Function:
            Validate a finite three-dimensional Cartesian or fractional vector.
        Args:
            value: Validated selection mask, one-based identifier list, or criteria
                dictionary.
            name: Parameter label included in validation errors.
            nonzero: Whether to reject a zero vector.
        Returns:
            The validated result described above; invalid input raises before mutation.
        Usage:
            Run with python -m unittest backend.tests.structures.test_editor_regressions -v.
        """
        vector = np.asarray(value, dtype=float)
        if vector.shape != (3,) or not np.all(np.isfinite(vector)):
            raise ValueError(f"{name} must be a finite three-component vector.")
        if nonzero and np.linalg.norm(vector) <= 1e-15:
            raise ValueError(f"{name} must be nonzero.")
        return vector

    @staticmethod
    def _coordinate_mode(value):
        """Normalize supported coordinate labels without accepting typos.

        Function:
            Normalize supported coordinate labels without accepting typos.
        Args:
            value: Validated selection mask, one-based identifier list, or criteria
                dictionary.
        Returns:
            The validated result described above; invalid input raises before mutation.
        Usage:
            Run with python -m unittest backend.tests.structures.test_editor_regressions -v.
        """
        key = str(value).strip().lower()
        if key in ("direct", "fractional"):
            return "fractional"
        if key == "cartesian":
            return "cartesian"
        raise ValueError("Coordinate mode must be Direct, Fractional or Cartesian.")

    def _rotation_matrix(self, axis, angle):
        """Construct a validated right-handed Rodrigues rotation matrix.

        Function:
            Construct a validated right-handed Rodrigues rotation matrix.
        Args:
            axis: Rotation direction or centering axes, as described above.
            angle: Finite right-handed rotation angle in degrees.
        Returns:
            The validated result described above; invalid input raises before mutation.
        Usage:
            Run with python -m unittest backend.tests.structures.test_editor_regressions -v.
        """
        unit = self._vector(axis, "axis", True)
        unit = unit / np.linalg.norm(unit)
        if not np.isscalar(angle) or not np.isfinite(angle):
            raise ValueError("angle must be a finite scalar in degrees.")
        x, y, z = unit
        radians = np.deg2rad(angle)
        cosine, sine = np.cos(radians), np.sin(radians)
        return np.array([
            [
                cosine + x**2 * (1 - cosine),
                x * y * (1 - cosine) - z * sine,
                x * z * (1 - cosine) + y * sine,
            ],
            [
                y * x * (1 - cosine) + z * sine,
                cosine + y**2 * (1 - cosine),
                y * z * (1 - cosine) - x * sine,
            ],
            [
                z * x * (1 - cosine) - y * sine,
                z * y * (1 - cosine) + x * sine,
                cosine + z**2 * (1 - cosine),
            ],
        ])

    def _rotate_site_vectors(self, indices, rotation):
        """Transform recognized Cartesian vectors and tensors on indexed sites.

        Function:
            Transform recognized Cartesian vectors and tensors on indexed sites.
        Args:
            indices: Zero-based indices; None targets the active selection or all sites
                as documented.
            rotation: Row-vector Cartesian transformation matrix.
        Returns:
            None. The documented state update or regression assertions are applied.
        Usage:
            Run with python -m unittest backend.tests.structures.test_editor_regressions -v.
        """
        for name, value in list(self._site_properties.items()):
            if name in (
                "forces",
                "force",
                "velocities",
                "velocity",
                "mag_moments",
                "magmom",
                "magmoms",
            ) and value.shape == (self.num_atoms, 3):
                updated = value.astype(np.result_type(value.dtype, float), copy=True)
                axial = name in ("mag_moments", "magmom", "magmoms")
                updated[indices] = (
                    value[indices]
                    @ rotation
                    * (np.linalg.det(rotation) if axial else 1.0)
                )
                self._site_properties[name] = updated
            elif name in (
                "stress",
                "stresses",
                "virial",
                "virials",
            ) and value.shape == (self.num_atoms, 3, 3):
                updated = value.astype(np.result_type(value.dtype, float), copy=True)
                updated[indices] = np.einsum(
                    "ij,njk,kl->nil", rotation.T, value[indices], rotation
                )
                self._site_properties[name] = updated

    def _fixed_mask(self):
        """Normalize whole-atom and directional constraints without mutating input.

        Function:
            Normalize whole-atom and directional constraints without mutating input.
        Args:
            None.
        Returns:
            The validated result described above; invalid input raises before mutation.
        Usage:
            Run with python -m unittest backend.tests.structures.test_editor_regressions -v.
        """
        if self.fixed_atoms is None:
            return np.zeros((self.num_atoms, 3), dtype=bool)
        mask = np.asarray(self.fixed_atoms, dtype=bool)
        if mask.shape == (self.num_atoms,):
            mask = np.repeat(mask[:, None], 3, axis=1)
        if mask.shape != (self.num_atoms, 3):
            raise ValueError("fixed_atoms must have shape (N,) or (N,3).")
        return mask.copy()

    @staticmethod
    def _axes(value):
        """Validate integer axis indices or a three-component boolean mask.

        Function:
            Validate integer axis indices or a three-component boolean mask.
        Args:
            value: Validated selection mask, one-based identifier list, or criteria
                dictionary.
        Returns:
            The validated result described above; invalid input raises before mutation.
        Usage:
            Run with python -m unittest backend.tests.structures.test_editor_regressions -v.
        """
        array = np.asarray(value)
        if array.ndim == 0:
            if array.dtype.kind not in "iu":
                raise ValueError(
                    "axis must be an integer, integer indices, or boolean triple."
                )
            array = array.reshape(1)
        if array.dtype.kind == "b":
            if array.shape != (3,):
                raise ValueError("Boolean axes must have length three.")
            return np.flatnonzero(array)
        if (
            array.ndim != 1
            or (array.size and array.dtype.kind not in "iu")
            or np.any((array < 0) | (array > 2))
        ):
            raise ValueError("Axis indices must be 0, 1 or 2.")
        return np.unique(array.astype(int))

    @staticmethod
    def _indices(value, count, one_based=False):
        """Validate atom identifiers before indexing or mutating any array.

        Function:
            Validate atom identifiers before indexing or mutating any array.
        Args:
            value: Validated selection mask, one-based identifier list, or criteria
                dictionary.
            count: Number of valid atom indices.
            one_based: Whether input identifiers start at one.
        Returns:
            The validated result described above; invalid input raises before mutation.
        Usage:
            Run with python -m unittest backend.tests.structures.test_editor_regressions -v.
        """
        values = np.asarray(list(value))
        if values.ndim != 1 or (values.size and values.dtype.kind not in "iu"):
            raise ValueError("Atom indices must be a one-dimensional integer sequence.")
        values = values.astype(int) - int(one_based)
        if np.any((values < 0) | (values >= count)):
            raise IndexError("Atom index is outside the structure.")
        return values


    def set_distance(self, i, j, distance, moving_indices=None, in_place=True):
        """Set raw Cartesian i-j distance in angstroms, moving j or an explicit subset.

        moving_indices includes j and excludes i. The subset translates rigidly;
        coordinates are not wrapped. Return None in place, otherwise a Structure.
        """
        from canvas.geometry.geometry.internal_coordinates import edit_internal_coordinate
        return edit_internal_coordinate(self, 'distance', [i, j], distance, moving_indices, in_place)

    def set_angle(self, i, j, k, angle, moving_indices=None, in_place=True):
        """Set raw Cartesian i-j-k angle in degrees by rotating k or a subset.

        moving_indices includes k and excludes i and j. Angles range from 0 to
        180; a linear input uses a deterministic plane. Recognized Cartesian
        site vectors rotate with the subset; fixed-axis masks retain their axes.
        Return None in place, otherwise a Structure; coordinates are not wrapped.
        """
        from canvas.geometry.geometry.internal_coordinates import edit_internal_coordinate
        return edit_internal_coordinate(self, 'angle', [i, j, k], angle, moving_indices, in_place)

    def set_dihedral(self, i, j, k, l, angle, moving_indices=None, in_place=True):
        """Set raw i-j-k-l torsion in degrees, rotating l or an explicit subset.

        moving_indices includes l and excludes i, j and k. All finite angles
        are accepted modulo 360. Positive rotation around j-to-k increases the
        ASE-convention torsion; geometry.internal_coordinates.signed_dihedral
        measures it in [-180, 180]. Collinear planes raise ValueError. Site
        vectors rotate with the subset, fixed-axis masks retain their axes.
        Return None in place, otherwise a Structure; coordinates are not wrapped.
        """
        from canvas.geometry.geometry.internal_coordinates import edit_internal_coordinate
        return edit_internal_coordinate(self, 'dihedral', [i, j, k, l], angle, moving_indices, in_place)

    def select_connected_atoms(self, index, cutoff=None, scale=1.2) -> None:
        """Replace selection with the distance-graph component of zero-based index.

        Edges use cutoff in angstroms or scale times summed covalent radii, with
        exact MIC for crystal cells. This does not infer bond order or cut rings.
        """
        from canvas.geometry.geometry.connectivity import connected_indices
        indices = connected_indices(self, index, cutoff=cutoff, scale=scale)
        mask = np.zeros(self.num_atoms, dtype=bool)
        mask[indices] = True
        self._selected_atoms = mask
        self._log_history('select_connected_atoms', {
            'index': int(index), 'cutoff': cutoff, 'scale': scale,
        })
