"""PyStrukit structure interoperability without a simulation dependency."""

from copy import deepcopy
from functools import lru_cache
import re

import numpy as np


@lru_cache(maxsize=1)
def pystrukit_class():
    """Load the canonical Structure from the standalone atomkit-core package."""
    try:
        from backend.core.structures import Structure
    except ModuleNotFoundError as exc:
        if exc.name not in ("backend", "backend.core", "backend.core.structures"):
            raise
        raise ImportError(
            "PyStrukit structure operations require atomkit-core. Install it in "
            "the CANVAS Python environment or use the native structure operations."
        ) from exc
    return Structure


def bundled_structure_class():
    """Load the private structure implementation shipped with CANVAS."""
    from canvas.geometry.structures import Structure

    return Structure


class StructureCompatibility:
    """Share PyStrukit methods while keeping its state outside CANVAS solvers."""

    @classmethod
    def from_pystrukit(cls, structure):
        """Import an independent structure, with distances in Å and velocities in Å/fs."""
        if not isinstance(structure, pystrukit_class()):
            raise TypeError("Expected a PyStrukit Structure.")
        return cls._from_reference(structure, backend="pystrukit")

    @classmethod
    def _from_reference(cls, structure, backend="bundled"):
        metadata = deepcopy(getattr(structure, "io_metadata", {}))
        canvas = metadata.pop("__canvas_structure__", {})
        properties = deepcopy(structure.site_properties)
        fixed = properties.pop("fixed_atoms", None)
        velocities = properties.pop("velocities", None)
        for name in ("vel", "velo"):
            candidate = properties.pop(name, None)
            if candidate is not None:
                if velocities is not None and not np.array_equal(velocities, candidate):
                    raise ValueError("Conflicting structure velocity columns.")
                velocities = candidate
        if velocities is not None:
            # Some reference readers retain nonstandard XYZ tags only in the
            # raw comment. Recover the declared unit before importing velocities.
            match = re.search(
                r"(?:^|\s)velocity_unit=(?:\"([^\"]*)\"|'([^']*)'|(\S+))",
                str(getattr(structure, "comment", "")),
            )
            declared = next((x for x in match.groups() if x is not None), None) \
                if match else None
            unit = metadata.get("velocity_unit", declared or "angstrom/fs")
            if unit == "ase":
                from canvas.geometry.io.physical import fs

                velocities = velocities * fs
            elif unit == "m/s":
                velocities = np.asarray(velocities) * 1e-5
            elif unit != "angstrom/fs":
                raise ValueError(f"Unsupported PyStrukit velocity unit {unit!r}.")
            if declared is not None or "velocity_unit" in metadata:
                metadata["velocity_unit"] = "angstrom/fs"
                if "extxyz_header" in metadata:
                    metadata["extxyz_header"]["velocity_unit"] = "angstrom/fs"
        allowed = properties.pop("selective_mask", None)
        if allowed is not None and fixed is not None:
            mask = np.asarray(fixed, dtype=bool)
            if mask.ndim == 1:
                mask = np.repeat(mask[:, None], 3, axis=1)
            if not np.array_equal(~mask, allowed):
                raise ValueError("PyStrukit fixed_atoms and selective_mask disagree.")
        flags = getattr(structure, "pbc", None)
        boundary = (
            {"pbc_dimension": 3 if structure.is_crystal else 0}
            if flags is None
            else {"pbc": flags}
        )
        result = cls(
            structure.lattice_vectors,
            structure.atomic_species,
            structure.atomic_coords,
            structure._cartesian,
            fixed_atoms=fixed,
            selective_mask=allowed,
            velocities=velocities,
            site_properties=properties,
            comment=structure.comment,
            info=canvas.get("info", {}),
            atom_counts=canvas.get("atom_counts"),
            backend=backend,
            **boundary,
        )
        if metadata or hasattr(structure, "io_metadata"):
            result.io_metadata = metadata
        result._selected_atoms = structure.selected_atoms.copy()
        for name in ("history", "dislocation_metadata"):
            if hasattr(structure, name):
                setattr(result, name, deepcopy(getattr(structure, name)))
        return result

    def to_pystrukit(self):
        """Export an independent instance of the canonical PyStrukit class."""
        return self._export_structure(pystrukit_class())

    def _reference_class(self):
        if self._structure_backend == "pystrukit":
            return pystrukit_class()
        return bundled_structure_class()

    def _as_reference(self):
        return self._export_structure(self._reference_class())

    def _export_structure(self, provider):
        metadata = deepcopy(getattr(self, "io_metadata", {}))
        velocities = getattr(self, "velocities", None)
        if velocities is not None and "velocity_unit" in metadata:
            metadata["velocity_unit"] = "angstrom/fs"
        if self.info or self.atom_counts is not None:
            metadata["__canvas_structure__"] = deepcopy(
                {
                    "info": self.info,
                    "atom_counts": self.atom_counts,
                }
            )
        optional = {}
        if not self._pystrukit_api or hasattr(self, "_pbc"):
            optional["pbc"] = self.pbc
        if metadata or hasattr(self, "io_metadata"):
            optional["io_metadata"] = metadata
        result = provider(
            self.lattice,
            self.elements,
            self.atomic_coords,
            self._cartesian_storage,
            fixed_atoms=self.fixed_atoms,
            velocities=velocities,
            site_properties={
                key: deepcopy(value)
                for key, value in self._site_properties.items()
                if key != "velocities"
            },
            comment=self.comment,
            **optional,
        )
        result.selected_atoms = self.selected_atoms.copy()
        for name in ("history", "dislocation_metadata"):
            if hasattr(self, name):
                setattr(result, name, deepcopy(getattr(self, name)))
        return result

    @classmethod
    def coerce(cls, structure):
        """Accept either public structure type at a CANVAS calculation boundary."""
        if not isinstance(structure, cls):
            structure = cls.from_pystrukit(structure)
        if structure._pystrukit_api or (
            structure._cartesian_storage and structure.volume >= 1e-9
        ):
            structure = structure.copy()
            if structure.volume >= 1e-9:
                structure.to_direct()
            flags = structure.pbc
            mobility = structure.selective_mask
            structure._pystrukit_api = False
            structure._structure_backend = "native"
            structure.pbc = flags
            structure.selective_mask = mobility
            structure._reference_fixed_atoms = None
        return structure

    def _call_pystrukit(self, name, *args, edit=False, **kwargs):
        """Run reference operations on a snapshot and commit successful edits."""
        reference = self._as_reference()
        value = getattr(reference, name)(*args, **kwargs)
        if edit:
            updated = type(self)._from_reference(reference, self._structure_backend)
            if not self._pystrukit_api:
                updated = type(self).coerce(updated)
            if updated.elements != self.elements:
                updated.atom_counts = None
            controller = self._calculate
            self.__dict__.update(updated.__dict__)
            self._calculate = controller
        if value is reference:
            return self
        if isinstance(value, type(reference)):
            return type(self)._from_reference(
                value, "pystrukit" if self._structure_backend == "pystrukit" else "bundled"
            )
        return value

    @classmethod
    def from_dict(cls, data):
        """Restore the public structure payload."""
        return cls._from_reference(bundled_structure_class().from_dict(data))

    @classmethod
    def from_materialsproject(cls, material_id, api_key):
        """Load a Materials Project structure through PyStrukit's reader."""
        try:
            from mp_api.client import MPRester
        except ImportError as exc:
            raise ImportError("mp-api required.") from exc
        with MPRester(api_key=api_key) as client:
            structure = client.get_structure_by_material_id(material_id)
            return cls(
                structure.lattice.matrix,
                [site.symbol for site in structure.species],
                structure.frac_coords,
                comment="",
            )

    def to_dict(self):
        """Serialize with the standard structure payload schema."""
        return self._as_reference().to_dict()

    @property
    def selected_atoms(self):
        """Return the current per-site Boolean selection."""
        if len(self._selected_atoms) != self.num_atoms:
            self._selected_atoms = np.zeros(self.num_atoms, dtype=bool)
        return self._selected_atoms

    @selected_atoms.setter
    def selected_atoms(self, value):
        reference = self._as_reference()
        reference.selected_atoms = value
        self._selected_atoms = reference.selected_atoms.copy()

    @property
    def lattice_lengths(self):
        """Return the three cell-vector lengths in Å."""
        return np.linalg.norm(self.lattice, axis=1).tolist()

    @property
    def lattice_angles(self):
        """Return alpha, beta and gamma in degrees."""
        parameters = self.lattice_parameters()
        return [parameters[key] for key in ("alpha", "beta", "gamma")]

    @property
    def reciprocal(self):
        """Access PyStrukit's reciprocal-lattice analysis."""
        return self._as_reference().reciprocal

    @property
    def wigner_seitz(self):
        """Access PyStrukit's Wigner–Seitz analysis."""
        return self._as_reference().wigner_seitz

    def to_cartesian(self):
        """Switch to Cartesian storage, preserving positions."""
        if not self._cartesian_storage:
            self.atomic_coords = self.cart_coords
            self._cartesian_storage = True

    def to_direct(self):
        """Switch to fractional storage, following the singular-cell fallback."""
        if self._cartesian_storage:
            self.frac_coords = self.frac_coords.copy()

    def add_adsorbate(self, adsorbate, height, position, rotation_angles=None):
        """Place an adsorbate with the reference placement conventions."""
        if isinstance(adsorbate, StructureCompatibility):
            adsorbate = adsorbate._export_structure(self._reference_class())
        return self._call_pystrukit(
            "add_adsorbate",
            adsorbate,
            height,
            position,
            rotation_angles=rotation_angles,
        )

    def record_history(self, action, params):
        """Run the PyStrukit record_history operation."""
        return self._call_pystrukit("record_history", action, params, edit=True)

    def lattice_parameters(self):
        """Return cell lengths in Å and lattice angles in degrees."""
        return self._call_pystrukit("lattice_parameters")

    def density(self):
        """Return the density with the public structure convention."""
        return self._call_pystrukit("density")

    def symmetry_dataset(self, symprec=1e-05):
        """Return the crystallographic symmetry dataset."""
        return self._call_pystrukit("symmetry_dataset", symprec)

    def get_angle(self, index1, index2, index3, mic=True):
        """Run the PyStrukit get_angle operation."""
        return self._call_pystrukit("get_angle", index1, index2, index3, mic)

    def get_dihedral(self, index1, index2, index3, index4, mic=True):
        """Run the PyStrukit get_dihedral operation."""
        return self._call_pystrukit("get_dihedral", index1, index2, index3, index4, mic)

    def get_neighbors(self, index, radius):
        """Run the PyStrukit get_neighbors operation."""
        return self._call_pystrukit("get_neighbors", index, radius)

    def print(self, atoms=True, digits=6, group_by_element=False):
        """Prints structure summary."""
        return self._call_pystrukit("print", atoms, digits, group_by_element)

    def make_supercell(
        self, scaling_factors, target_mode="factors", use_conventional=False
    ):
        """Run the PyStrukit make_supercell operation."""
        return self._call_pystrukit(
            "make_supercell", scaling_factors, target_mode, use_conventional
        )

    def make_slab(
        self,
        miller_index,
        nlayer,
        vacuum,
        from_conventional=True,
        orthogonalize=True,
        shiftz=0.0,
    ):
        """Run the PyStrukit make_slab operation."""
        return self._call_pystrukit(
            "make_slab",
            miller_index,
            nlayer,
            vacuum,
            from_conventional,
            orthogonalize,
            shiftz,
        )

    def apply_strain(self, strain):
        """Run the PyStrukit apply_strain operation."""
        return self._call_pystrukit("apply_strain", strain)

    def add_vacuum(self, axis, vacuum_size):
        """Run the PyStrukit add_vacuum operation."""
        return self._call_pystrukit("add_vacuum", axis, vacuum_size)

    def apply_transformation(self, transformation_matrix):
        """Run the PyStrukit apply_transformation operation."""
        return self._call_pystrukit("apply_transformation", transformation_matrix)

    def orthogonalize(self):
        """Run the PyStrukit orthogonalize operation."""
        return self._call_pystrukit("orthogonalize")

    def add_atom(self, symbol, position, coord_type="Direct"):
        """Run the PyStrukit add_atom operation."""
        return self._call_pystrukit("add_atom", symbol, position, coord_type, edit=True)

    def delete_selected_atoms(self, indices=None):
        """Run the PyStrukit delete_selected_atoms operation."""
        return self._call_pystrukit("delete_selected_atoms", indices, edit=True)

    def translate_atoms(self, vector, wrap=True, indices=None):
        """Translate explicit zero-based sites by a fractional vector."""
        return self._call_pystrukit("translate_atoms", vector, wrap, indices, edit=True)

    def sort_atoms(
        self, by="element", reverse=False, coord_system="fractional", in_place=False
    ):
        """Sort stable element blocks with last-geometric-key priority."""
        return self._call_pystrukit(
            "sort_atoms", by, reverse, coord_system, in_place, edit=in_place
        )

    def sort_by_species(self, species_order):
        """Run the PyStrukit sort_by_species operation."""
        return self._call_pystrukit("sort_by_species", species_order, edit=True)

    def permute_axes(self, order):
        """Run the PyStrukit permute_axes operation."""
        return self._call_pystrukit("permute_axes", order, edit=True)

    def swap_axes(self, axis1, axis2):
        """Swap two lattice basis labels without rotating Cartesian site vectors."""
        return self._call_pystrukit("swap_axes", axis1, axis2, edit=True)

    def modify_lattice(
        self,
        a=None,
        b=None,
        c=None,
        alpha=None,
        beta=None,
        gamma=None,
        fix_atoms_in="fractional",
    ):
        """Run the PyStrukit modify_lattice operation."""
        return self._call_pystrukit(
            "modify_lattice", a, b, c, alpha, beta, gamma, fix_atoms_in, edit=True
        )

    def mirror_lattice(self, normal, point_on_plane=(0, 0, 0), coord_type="Cartesian"):
        """Run the PyStrukit mirror_lattice operation."""
        return self._call_pystrukit(
            "mirror_lattice", normal, point_on_plane, coord_type, edit=True
        )

    def rotate_lattice(
        self,
        axis,
        angle,
        center=None,
        center_coord_type="Cartesian",
        fix_atoms_in="fractional",
    ):
        """Rotate the lattice basis while preserving the chosen site coordinates."""
        return self._call_pystrukit(
            "rotate_lattice",
            axis,
            angle,
            center,
            center_coord_type,
            fix_atoms_in,
            edit=True,
        )

    def select_atoms(self, criteria_str=None, **kwargs):
        """Run the PyStrukit select_atoms operation."""
        return self._call_pystrukit("select_atoms", criteria_str, edit=True, **kwargs)

    def move_selected_atoms(
        self, translation_vector, coord_type="Direct", wrap=True, in_place=True
    ):
        """Move selected sites, wrapping only those sites in either input mode."""
        return self._call_pystrukit(
            "move_selected_atoms",
            translation_vector,
            coord_type,
            wrap,
            in_place,
            edit=in_place,
        )

    def substitute_selected_atoms(self, new_symbol):
        """Run the PyStrukit substitute_selected_atoms operation."""
        return self._call_pystrukit("substitute_selected_atoms", new_symbol, edit=True)

    def rotate_selected_atoms(
        self, axis, angle, center=None, coord_type="Cartesian", in_place=True
    ):
        """Rotate selected positions and recognized Cartesian site vectors."""
        return self._call_pystrukit(
            "rotate_selected_atoms",
            axis,
            angle,
            center,
            coord_type,
            in_place,
            edit=in_place,
        )

    def perturb_selected_atoms(
        self,
        distance=0.02,
        directions=(True, True, True),
        mass_weighted=False,
        preserve_com=True,
        in_place=True,
        **kwargs,
    ):
        """Perturb selected sites with the legacy random-noise and mass-weighting"""
        return self._call_pystrukit(
            "perturb_selected_atoms",
            distance,
            directions,
            mass_weighted,
            preserve_com,
            in_place,
            edit=in_place,
            **kwargs,
        )

    def fix_selected_atoms(self, directions=None):
        """Run the PyStrukit fix_selected_atoms operation."""
        return self._call_pystrukit("fix_selected_atoms", directions, edit=True)

    def free_selected_atoms(self, directions=None):
        """Run the PyStrukit free_selected_atoms operation."""
        return self._call_pystrukit("free_selected_atoms", directions, edit=True)

    def mirror_selected_atoms(
        self, normal, point_on_plane=(0, 0, 0), coord_type="Cartesian", in_place=True
    ):
        """Run the PyStrukit mirror_selected_atoms operation."""
        return self._call_pystrukit(
            "mirror_selected_atoms",
            normal,
            point_on_plane,
            coord_type,
            in_place,
            edit=in_place,
        )

    def duplicate_selected_atoms(self, in_place=True):
        """Run the PyStrukit duplicate_selected_atoms operation."""
        return self._call_pystrukit("duplicate_selected_atoms", in_place, edit=in_place)

    def merge_overlapping_atoms(self, tolerance=0.1, in_place=True):
        """Run the PyStrukit merge_overlapping_atoms operation."""
        return self._call_pystrukit(
            "merge_overlapping_atoms", tolerance, in_place, edit=in_place
        )

    def center_atoms(self, axis=(True, True, True), in_place=True):
        """Run the PyStrukit center_atoms operation."""
        return self._call_pystrukit("center_atoms", axis, in_place, edit=in_place)

    def set_distance(self, i, j, distance, moving_indices=None, in_place=True):
        """Run the PyStrukit set_distance operation."""
        return self._call_pystrukit(
            "set_distance", i, j, distance, moving_indices, in_place, edit=in_place
        )

    def set_angle(self, i, j, k, angle, moving_indices=None, in_place=True):
        """Set raw Cartesian i-j-k angle in degrees by rotating k or a subset."""
        return self._call_pystrukit(
            "set_angle", i, j, k, angle, moving_indices, in_place, edit=in_place
        )

    def set_dihedral(self, i, j, k, l, angle, moving_indices=None, in_place=True):
        """Set raw i-j-k-l torsion in degrees, rotating l or an explicit subset."""
        return self._call_pystrukit(
            "set_dihedral", i, j, k, l, angle, moving_indices, in_place, edit=in_place
        )

    def select_connected_atoms(self, index, cutoff=None, scale=1.2):
        """Run the PyStrukit select_connected_atoms operation."""
        return self._call_pystrukit(
            "select_connected_atoms", index, cutoff, scale, edit=True
        )
