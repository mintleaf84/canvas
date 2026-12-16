"""
structure.py

This module defines the core Structure class, representing a crystal structure.
It serves as the central data container, integrating lattice definitions,
atomic coordinates, and site-specific physical properties.
"""

from __future__ import annotations

import copy
import os
import sys
import warnings
from functools import cached_property
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import periodictable
import spglib


# =========================================================================
# 1. 静态类型检查区 (IDE 提示用，运行时不执行，彻底断开死锁)
# =========================================================================
if TYPE_CHECKING:
    from canvas.geometry.modeling.api.builder import StructureBuilder
    from canvas.geometry.structures.editor import StructureEditorMixin

# =========================================================================
# 2. 运行时必备导入 (Mixin 必须在头部导入以供类继承)
# =========================================================================
from canvas.geometry.structures.editor import StructureEditorMixin
from canvas.geometry.structures._coordinate_arithmetic import row_map as _row_map

# =========================================================================
# 3. 单例延迟加载器 (Builder 代理方法的核心)
# =========================================================================
def _get_builder():
    """
    延迟加载器：仅在方法被调用时才抓取 Builder。
    """
    from canvas.geometry.modeling.api.builder import StructureBuilder
    return StructureBuilder

def vacuum_axes_for_frames(fractional: np.ndarray, lattice: np.ndarray) -> np.ndarray:
    """Detect vacuum from periodic gaps in one or more (..., atom, 3) frames."""
    if fractional.shape[-2] == 0:
        return np.zeros(fractional.shape[:-2] + (3,), dtype=bool)
    lengths = np.linalg.norm(lattice, axis=1)
    ordered = np.sort(fractional, axis=-2)
    internal = np.max(np.diff(ordered, axis=-2), axis=-2, initial=0.0)
    periodic = 1.0 - ordered[..., -1, :] + ordered[..., 0, :]
    return (lengths < 1e-6) | (np.maximum(internal, periodic) * lengths > 9.0)


class Structure(StructureEditorMixin):
    r"""
    Represents a periodic crystal structure or a molecule.
    """

    def __init__(
        self,
        lattice: Union[List[List[float]], np.ndarray],
        species: List[str],
        coords: Union[List[List[float]], np.ndarray],
        coords_are_cartesian: bool = False,
        fixed_atoms: Optional[Union[List[bool], np.ndarray]] = None,
        mag_moments: Optional[Union[List[float], np.ndarray]] = None,
        velocities: Optional[Union[List[List[float]], np.ndarray]] = None,
        site_properties: Optional[Dict[str, Any]] = None,
        **kwargs,
    ):
        self.lattice_vectors = np.array(lattice, dtype=float)
        self.atomic_species = list(species)
        self._cartesian = coords_are_cartesian
        self.atomic_coords = np.array(coords, dtype=float)
        self.comment = kwargs.get("comment", "")
        if "pbc" in kwargs:
            pbc = np.asarray(kwargs["pbc"])
            if pbc.ndim == 0:
                pbc = np.repeat(pbc, 3)
            if pbc.shape != (3,) or not np.all(np.isin(pbc, [False, True])):
                raise ValueError("pbc must contain three boolean flags.")
            self.pbc = pbc.astype(bool)
        if "io_metadata" in kwargs:
            if not isinstance(kwargs["io_metadata"], dict):
                raise TypeError("io_metadata must be a dictionary.")
            self.io_metadata = copy.deepcopy(kwargs["io_metadata"])

        # --- Internal Unified Storage for Site Properties ---
        self._site_properties: Dict[str, np.ndarray] = {}

        # Validate basic consistency
        if len(self.atomic_species) != len(self.atomic_coords):
            raise ValueError(
                f"Species count ({len(self.atomic_species)}) must match "
                f"coordinate count ({len(self.atomic_coords)})."
            )

        # --- Populate Properties ---
        if fixed_atoms is not None:
            self.fixed_atoms = fixed_atoms

        if mag_moments is not None:
            self.mag_moments = mag_moments

        if velocities is not None:
            self.velocities = velocities

        if site_properties:
            for key, val in site_properties.items():
                self.add_site_property(key, val)

        # Internal state for selection
        self._selected_atoms = np.zeros(self.num_atoms, dtype=bool)

        # Caches
        self._reciprocal_lattice: Optional[Any] = None

    # =========================================================================
    # --- Site Property Management (Registry) ---
    # =========================================================================

    def add_site_property(self, name: str, values: Any) -> None:
        if values is None:
            return
        arr = np.array(values)
        if arr.ndim == 0:
            arr = np.atleast_1d(arr)
        if len(arr) != self.num_atoms:
            raise ValueError(
                f"Property '{name}' length ({len(arr)}) does not match "
                f"number of atoms ({self.num_atoms})."
            )
        self._site_properties[name] = arr

    def get_site_property(self, name: str) -> Optional[np.ndarray]:
        return self._site_properties.get(name)

    def remove_site_property(self, name: str) -> None:
        if name in self._site_properties:
            del self._site_properties[name]

    @property
    def site_properties(self) -> Dict[str, np.ndarray]:
        return self._site_properties.copy()

    # --- Backward Compatibility Properties ---

    @property
    def fixed_atoms(self) -> Optional[np.ndarray]:
        return self.get_site_property("fixed_atoms")

    @fixed_atoms.setter
    def fixed_atoms(self, value: Optional[Union[List[bool], np.ndarray]]):
        if value is None:
            self.remove_site_property("fixed_atoms")
        else:
            self.add_site_property("fixed_atoms", np.array(value, dtype=bool))

    @property
    def mag_moments(self) -> Optional[np.ndarray]:
        return self.get_site_property("mag_moments")

    @mag_moments.setter
    def mag_moments(self, value: Optional[Union[List[float], np.ndarray]]):
        if value is None:
            self.remove_site_property("mag_moments")
        else:
            self.add_site_property("mag_moments", np.array(value, dtype=float))

    @property
    def velocities(self) -> Optional[np.ndarray]:
        return self.get_site_property("velocities")

    @velocities.setter
    def velocities(self, value: Optional[Union[List[float], np.ndarray]]):
        if value is None:
            self.remove_site_property("velocities")
        else:
            self.add_site_property("velocities", np.array(value, dtype=float))

    # =========================================================================
    # --- Core Properties & Coordinates ---
    # =========================================================================

    @property
    def num_atoms(self) -> int:
        return len(self.atomic_species)

    @property
    def atomic_numbers(self) -> List[int]:
        return [
            periodictable.elements.symbol(s).number for s in self.atomic_species
        ]

    @property
    def formula(self) -> str:
        from collections import Counter
        counts = Counter(self.atomic_species)
        return "".join(
            [f"{e}{c}" if c > 1 else e for e, c in sorted(counts.items())]
        )

    @property
    def cart_coords(self) -> np.ndarray:
        """Owned Cartesian angstrom rows, using the fixed binary64 multiply/FMA map.

        Fractional input is retained unchanged; r=fA never wraps or sorts atoms.
        Example: positions = structure.cart_coords.
        """
        if self._cartesian:
            return self.atomic_coords.copy()
        return _row_map(self.atomic_coords, self.lattice_vectors)

    @cart_coords.setter
    def cart_coords(self, coords: np.ndarray):
        self.atomic_coords = np.array(coords, dtype=float)
        self._cartesian = True

    @property
    def frac_coords(self) -> np.ndarray:
        """Owned fractional rows from r*A^-1 with the fixed multiply/FMA map.

        Direct input and volume<1e-9 fallback are copied without arithmetic. The
        existing NumPy inverse and its failures remain unchanged; no wrapping occurs.
        Example: fractions = structure.frac_coords.
        """
        if not self._cartesian:
            return self.atomic_coords.copy()
        if self.volume < 1e-9:
            return self.atomic_coords.copy()
        return _row_map(self.atomic_coords, np.linalg.inv(self.lattice_vectors))

    @frac_coords.setter
    def frac_coords(self, coords: np.ndarray):
        self.atomic_coords = np.array(coords, dtype=float)
        self._cartesian = False

    @property
    def volume(self) -> float:
        return abs(np.linalg.det(self.lattice_vectors))

    @property
    def is_crystal(self) -> bool:
        return self.volume > 1e-6
            
    # =========================================================================
    # --- Copy & Dict (IMPLEMENTED FOR PROTOCOL) ---
    # =========================================================================

    def copy(self) -> "Structure":
        """Returns a deep copy of the Structure object."""
        new_props = {k: v.copy() for k, v in self._site_properties.items()}
        new_structure = Structure(
            lattice=self.lattice_vectors.copy(),
            species=list(self.atomic_species),
            coords=self.atomic_coords.copy(),
            coords_are_cartesian=self._cartesian,
            site_properties=new_props,
            comment=self.comment,
        )
        new_structure._selected_atoms = self._selected_atoms.copy()
        for name in ("pbc", "io_metadata", "dislocation_metadata", "history"):
            if hasattr(self, name):
                setattr(new_structure, name, copy.deepcopy(getattr(self, name)))
        return new_structure

    def record_history(self, action: str, params: dict) -> None:
        """
        Records a provenance step in the structure's history for ATOMKIT Studio 
        frontend timeline rendering and dynamic script generation.
        """
        import datetime
        import numpy as np
        
        if not hasattr(self, 'history'):
            self.history = []
        
        safe_params = {}
        for k, v in params.items():
            if isinstance(v, np.ndarray):
                safe_params[k] = v.tolist()
            elif hasattr(v, '__class__') and v.__class__.__name__ == 'Structure':
                safe_params[k] = "StructureObject" 
            else:
                safe_params[k] = v

        entry = {
            "step": len(self.history) + 1,
            "action": action,
            "params": safe_params,
            "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        self.history.append(entry)
        self._mark_dislocation_geometry_edited(action)

    def _mark_dislocation_geometry_edited(self, action):
        """Function: Keep build checks historical after a geometry operation.

        Args: action: Recorded editing or modeling operation name.
        Returns: None; annotate the detached dislocation report when applicable.
        Usage: structure._mark_dislocation_geometry_edited('translate_atoms').
        """
        geometry_actions = {
            'wrap_positions', 'add_atom', 'delete_atoms', 'translate_atoms',
            'permute_axes', 'swap_axes', 'modify_lattice', 'rotate_lattice',
            'move_selected_atoms', 'substitute_selected_atoms', 'rotate_selected_atoms',
            'perturb_selected_atoms', 'mirror_selected_atoms', 'duplicate_selected_atoms',
            'merge_overlapping_atoms', 'center_atoms', 'set_distance', 'set_angle',
            'set_dihedral', 'apply_transformation', 'create_supercell', 'redefine_cell',
            'apply_strain', 'orthogonalize', 'add_vacuum', 'separate_fragments',
        }
        if hasattr(self, 'dislocation_metadata') and action in geometry_actions:
            self.dislocation_metadata['current_geometry_validation'] = {
                'status': 'not_revalidated', 'reason': 'geometry_edited',
                'original_validation_scope': 'build_geometry', 'last_action': action,
            }
        
        
    def to_dict(self) -> Dict[str, Any]:
        """Serializes the structure to a dictionary."""
        data = {
            "lattice_vectors": self.lattice_vectors.tolist(),
            "elements": self.atomic_species,
            "fractional_positions": self.frac_coords.tolist(),
            "cartesian_positions": self.cart_coords.tolist(),
            "lattice_parameters": self.lattice_parameters(),
            "site_properties": {
                k: v.tolist() for k, v in self._site_properties.items()
            },
        }
        if self.fixed_atoms is not None:
            data["fixed_atoms"] = self.fixed_atoms.tolist()
        if self.mag_moments is not None:
            data["mag_moments"] = self.mag_moments.tolist()
        if self.velocities is not None:
            data["velocities"] = self.velocities.tolist()
        if hasattr(self, "pbc"):
            data["pbc"] = self.pbc.tolist()
        if hasattr(self, "io_metadata"):
            data["io_metadata"] = copy.deepcopy(self.io_metadata)
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "Structure":
        """Creates a Structure object from a dictionary."""
        lattice = data["lattice_vectors"]
        species = data.get("elements", data.get("species"))

        if species is None:
            raise KeyError("Missing elements/species data in dictionary.")

        cartesian_key = next((key for key in ('cartesian_positions', 'positions', 'cart_coords')
                              if key in data), None)
        if cartesian_key is not None and abs(np.linalg.det(np.asarray(lattice))) < 1e-9:
            coords = data[cartesian_key]
            is_cart = True
        elif "fractional_positions" in data:
            coords = data["fractional_positions"]
            is_cart = False
        elif "cartesian_positions" in data or "positions" in data:
            coords = data.get("cartesian_positions", data.get("positions"))
            is_cart = True
        else:
            raise KeyError("Missing position data in dictionary.")

        raw_props = data.get("site_properties")
        site_props = dict(raw_props) if raw_props is not None else {}

        legacy_keys = ["fixed_atoms", "mag_moments", "velocities"]
        for key in legacy_keys:
            val = data.get(key)
            if val is not None and key not in site_props:
                site_props[key] = val

        return cls(
            lattice=lattice,
            species=species,
            coords=coords,
            coords_are_cartesian=is_cart,
            site_properties=site_props,
            comment=data.get("comment", ""),
            **{key: data[key] for key in ("pbc", "io_metadata") if key in data},
        )

    # =========================================================================
    # --- Analysis & Dimensions (IMPLEMENTED FOR PROTOCOL) ---
    # =========================================================================

    @property
    def lattice_lengths(self) -> List[float]:
        return np.linalg.norm(self.lattice_vectors, axis=1).tolist()

    @property
    def lattice_angles(self) -> List[float]:
        p = self.lattice_parameters()
        return [p["alpha"], p["beta"], p["gamma"]]

    @property
    def vacuum_axes(self) -> Tuple[bool, bool, bool]:
        if self.num_atoms == 0:
            return (False, False, False)
        x, y, z = vacuum_axes_for_frames(self.frac_coords, self.lattice_vectors)
        return bool(x), bool(y), bool(z)

    @property
    def dimension(self) -> int:
        """
        Returns the topological dimensionality of the structure (0, 1, 2, or 3).
        """
        if hasattr(self, 'dislocation_metadata') and not np.all(getattr(self, 'pbc', [True]*3)):
            return int(np.count_nonzero(self.pbc))
        if self.num_atoms == 0 or self.volume < 1e-9:
            return int(np.linalg.matrix_rank(self.lattice_vectors, tol=1e-6))
            
        try:
            # Trigger fractional coords generation check
            _ = self.frac_coords
        except ValueError:
            return 0

        # Reuse the robust vacuum_axes property to determine dimensionality
        # 3D = 0 vacuum axes, 2D = 1 vacuum axis, 1D = 2 vacuum axes, 0D = 3 vacuum axes
        num_vacuum = sum(self.vacuum_axes)
        return max(0, 3 - num_vacuum)

    def lattice_parameters(self) -> dict:
        v = self.lattice_vectors
        a, b, c = (
            np.linalg.norm(v[0]),
            np.linalg.norm(v[1]),
            np.linalg.norm(v[2]),
        )
        if a * b * c < 1e-9:
            return {
                "a": a,
                "b": b,
                "c": c,
                "alpha": 0,
                "beta": 0,
                "gamma": 0,
            }

        def get_angle(v1, v2, len1, len2):
            val = np.dot(v1, v2) / (len1 * len2)
            return np.rad2deg(np.arccos(np.clip(val, -1, 1)))

        return {
            "a": float(a),
            "b": float(b),
            "c": float(c),
            "alpha": float(get_angle(v[1], v[2], b, c)),
            "beta": float(get_angle(v[0], v[2], a, c)),
            "gamma": float(get_angle(v[0], v[1], a, b)),
        }

    def density(self) -> float:
        mass = float(sum(
            periodictable.elements.symbol(s).mass for s in self.atomic_species
        ))
        volume_angstrom3 = float(self.volume)
        if volume_angstrom3 > 1e-12:
            return mass / (6.02214076e23 * 1e-24 * volume_angstrom3)
        return 0.0

    def symmetry_dataset(self, symprec: float = 1e-5) -> dict:
        r"""
        Function:
            Retrieves the comprehensive symmetry dataset from spglib. 
            Dynamically re-evaluates the symmetry operations if the 
            provided symprec diverges from the internally cached tolerance.
            Provides a robust anti-corruption layer to handle spglib >= 2.0 
            attribute interfaces and legacy dictionary interfaces.

        Args:
            symprec (float): Cartesian tolerance (in Angstroms) for 
                identifying symmetry operations. Default is 1e-5.

        Returns:
            dict: Owned crystallographic data fields, including scalar identifiers,
                strings and nested lists converted from NumPy arrays. Mapping methods
                are excluded. Atom maps are zero-based; lattice vectors are rows in
                Angstroms. The geometry and atom ordering are not changed.

        Raises:
            ValueError: spglib cannot identify a dataset for the supplied cell.

        Usage:
            dataset = structure.symmetry_dataset()
            import json
            json.dumps(dataset)
        """
        import numpy as np

        # Ensure we always get a fresh dataset based on requested precision
        cell = self.get_spglib_cell()
        dataset = spglib.get_symmetry_dataset(cell, symprec=symprec)
        
        if dataset is None:
            raise ValueError("spglib failed to find symmetry dataset.")

        # --- Anti-Corruption Layer for Spglib >= 2.0 ---
        # Converts the SpglibDataset object into a pure standard dictionary 
        # to avoid DeprecationWarnings and JSON serialization crashes.
        result_dict = {}
        # Iterate mapping keys, not dir(): modern datasets also expose get/items/keys/values.
        # Those bound methods are transport helpers, not crystallographic data. Convert arrays
        # on both modern and legacy interfaces so the returned object remains JSON serializable.
        for key in dataset:
            val = dataset[key] if isinstance(dataset, dict) else getattr(dataset, key)
            result_dict[key] = val.tolist() if isinstance(val, np.ndarray) else val

        # Update cache safely
        if hasattr(self, 'symmetry'):
            self.symmetry.spglib_dataset = result_dict
            self.symmetry.symprec = symprec

        return result_dict

    def get_spglib_cell(self) -> Tuple[np.ndarray, np.ndarray, List[int]]:
        if hasattr(self, 'dislocation_metadata') and not np.all(getattr(self, 'pbc', [True]*3)):
            raise ValueError('3D crystallographic symmetry requires the fully periodic reference; keep the Single open cell for editing or a manual 1D k-path.')
        return (self.lattice_vectors, self.frac_coords, self.atomic_numbers)

    def conventional_cell(self, symprec: float = 1e-5) -> "Structure":
        r"""
        Function:
            Transforms the current lattice into a standardized conventional 
            unit cell based on space group symmetry. Delegates the core 
            standardization algorithm to the spglib backend.

        Args:
            symprec (float): Tolerance parameter for symmetry operations 
                and coordinate matching. Default is 1e-5 Angstroms.

        Returns:
            Structure: A new Structure instance representing the standardized 
                conventional cell with fractional coordinates.

        Usage:
            >>> conv_struct = active_structure.conventional_cell(symprec=1e-5)
            >>> print(conv_struct.lattice_vectors)
        """
        cell = (self.lattice_vectors, self.frac_coords, self.atomic_numbers)
        if hasattr(self, 'dislocation_metadata') and not np.all(getattr(self, 'pbc', [True]*3)):
            raise ValueError('Conventional-cell symmetry requires fully periodic input; keep the open cell or use geometry edits.')
        conv_latt, conv_coords, conv_nums = spglib.standardize_cell(
            cell, to_primitive=False, symprec=symprec
        )
        conv_species = [periodictable.elements[n].symbol for n in conv_nums]
        return Structure(
            conv_latt, conv_species, conv_coords, coords_are_cartesian=False
        )

    def primitive_cell(self, symprec: float = 1e-5) -> "Structure":
        r"""
        Function:
            Reduces the current crystal structure to its minimum volume 
            primitive unit cell by removing centering translations, 
            leveraging the spglib symmetry finder.

        Args:
            symprec (float): Precision tolerance for spatial symmetry 
                evaluation. Default is 1e-5 Angstroms.

        Returns:
            Structure: A newly constructed primitive cell Structure 
                instance with updated fractional coordinates.

        Usage:
            >>> prim_struct = active_structure.primitive_cell()
            >>> print(len(prim_struct.atomic_species))
        """
        cell = (self.lattice_vectors, self.frac_coords, self.atomic_numbers)
        if hasattr(self, 'dislocation_metadata') and not np.all(getattr(self, 'pbc', [True]*3)):
            raise ValueError('Primitive-cell symmetry requires fully periodic input; keep the open cell or use geometry edits.')
        prim_latt, prim_coords, prim_nums = spglib.find_primitive(
            cell, symprec=symprec
        )
        prim_species = [periodictable.elements[n].symbol for n in prim_nums]
        return Structure(
            prim_latt, prim_species, prim_coords, coords_are_cartesian=False
        )

    def _get_spglib_dataset(self, symprec_list=[1e-5, 1e-4, 1e-3, 5e-3, 1e-2]):
        """
        [Private] Helper method to robustly get spglib dataset using dynamic tolerances.
        """
        import spglib
        try:
            cell = self.get_spglib_cell()
            
            for prec in symprec_list:
                dataset = spglib.get_symmetry_dataset(cell, symprec=prec)
                if dataset is not None:
                    num = dataset.get('number', 0) if isinstance(dataset, dict) else getattr(dataset, 'number', 0)
                    if int(num) > 0:
                        return dataset
        except Exception as e:
            print(f"[Symmetry Error] Failed to get dataset: {e}")
        return None

    def get_spacegroup_info(self, symprec=1e-5):
        single_open = (hasattr(self, 'dislocation_metadata') and
                       not np.all(getattr(self, 'pbc', [True]*3)))
        dataset = None if single_open else self._get_spglib_dataset([symprec, 1e-4, 1e-3, 5e-3, 1e-2])
        if not dataset:
            return {
                "crystal_system": "Not applicable" if single_open else "Unknown",
                "space_group": "Not applicable" if single_open else "Unknown", "international_number": 0,
                "hall_number": 0, "point_group": "Not applicable" if single_open else "Unknown", "centering": "Unknown",
                "symmetry_operations_count": None
            }
            
        is_dict = isinstance(dataset, dict)
        sg_num = dataset.get('number', 0) if is_dict else getattr(dataset, 'number', 0)
        sg_sym = dataset.get('international', 'Unknown') if is_dict else getattr(dataset, 'international', 'Unknown')
        hall = dataset.get('hall_number', 0) if is_dict else getattr(dataset, 'hall_number', 0)
        pg = dataset.get('pointgroup', 'Unknown') if is_dict else getattr(dataset, 'pointgroup', 'Unknown')
        rotations = dataset.get('rotations') if is_dict else getattr(dataset, 'rotations', None)
        
        # 1. Crystal System Mapping
        if 1 <= sg_num <= 2: c_sys = "Triclinic"
        elif 3 <= sg_num <= 15: c_sys = "Monoclinic"
        elif 16 <= sg_num <= 74: c_sys = "Orthorhombic"
        elif 75 <= sg_num <= 142: c_sys = "Tetragonal"
        elif 143 <= sg_num <= 167: c_sys = "Trigonal"
        elif 168 <= sg_num <= 194: c_sys = "Hexagonal"
        elif 195 <= sg_num <= 230: c_sys = "Cubic"
        else: c_sys = "Unknown"
        
        # 2. Centering Mapping
        centering_char = str(sg_sym)[0].upper() if sg_sym else 'P'
        if centering_char == 'P': centering = "Primitive"
        elif centering_char == 'I': centering = "Body-Centered (BCC)"
        elif centering_char == 'F': centering = "Face-Centered (FCC)"
        elif centering_char in ['A', 'B', 'C']: centering = "Base-Centered"
        elif centering_char == 'R': centering = "Rhombohedral"
        else: centering = "Unknown"
        
        # 3. Combine system name
        if c_sys in ["Triclinic", "Hexagonal"]: 
            combined_sys = c_sys
        elif "Rhombohedral" in centering and c_sys == "Trigonal":
            combined_sys = "Rhombohedral"
        else:
            prefix = centering.split(" (")[0]
            combined_sys = f"{prefix} {c_sys}" 
            
        return {
            "crystal_system": str(combined_sys.strip()),
            "space_group": str(sg_sym),
            "international_number": int(sg_num),
            "hall_number": int(hall),
            "point_group": str(pg),
            "centering": str(centering),
            "symmetry_operations_count": len(rotations) if rotations is not None else None
        }
        
    # =========================================================================
    # --- I/O & Delegates ---
    # =========================================================================

    @classmethod
    def from_file(
        cls, filename: str, format: Optional[str] = None, **kwargs
    ) -> "Structure":
        from canvas.geometry.io.structure_reader import StructureReader
        return StructureReader.from_file(filename, format=format, **kwargs)

    def to_file(
        self, filename: str, format: Optional[str] = None, **kwargs
    ) -> None:
        from canvas.geometry.io.structure_writer import StructureWriter
        StructureWriter(self).write(filename, format=format, **kwargs)

    @classmethod
    def from_materialsproject(
        cls, material_id: str, api_key: str
    ) -> "Structure":
        try:
            from mp_api.client import MPRester
        except ImportError:
            raise ImportError("mp-api required.")
        with MPRester(api_key=api_key) as mpr:
            s = mpr.get_structure_by_material_id(material_id)
            return cls(
                s.lattice.matrix,
                [x.symbol for x in s.species],
                s.frac_coords,
            )

    @property
    def reciprocal(self) -> "ReciprocalLattice":
        if self._reciprocal_lattice is None:
            from canvas.geometry.analysis.structure_reciprocal import ReciprocalLattice
            self._reciprocal_lattice = ReciprocalLattice(self)
        return self._reciprocal_lattice

    @property
    def kpath(self) -> "KPath":
        from canvas.geometry.analysis.structure_kpath import KPath
        return KPath(self)

    @property
    def symmetry(self) -> "StructureSymmetry":
        from canvas.geometry.analysis.structure_symmetry import StructureSymmetry
        return StructureSymmetry(self)

    @property
    def wigner_seitz(self) -> "StructureWignerSeitz":
        """Function: Attach a live lattice Wigner-Seitz analysis to this structure.

        Args:
            None.
        Returns:
            StructureWignerSeitz: Analysis centered at the first original site.
        Usage:
            volume = structure.wigner_seitz.volume
        """
        from canvas.geometry.analysis.structure_voronoi import StructureWignerSeitz
        return StructureWignerSeitz(self)

    # =========================================================================
    # --- Geometric Measurements ---
    # =========================================================================

    def get_distance(self, index1: int, index2: int, mic: bool = True) -> float:
        if index1 == index2:
            return 0.0
        cart = self.cart_coords
        vec = cart[index1] - cart[index2]
        if mic and self.is_crystal and not np.all(getattr(self, 'pbc', [True]*3)):
            from canvas.geometry.geometry.periodic_geometry import minimum_image
            periodic = np.asarray(self.pbc, dtype=bool)
            return float(np.linalg.norm(minimum_image(vec, self.lattice_vectors[periodic]) if periodic.any() else vec))
        if mic and self.is_crystal:
            inv = np.linalg.inv(self.lattice_vectors)
            frac = np.dot(vec, inv)
            frac -= np.round(frac)
            vec = np.dot(frac, self.lattice_vectors)
        return float(np.linalg.norm(vec))

    def get_angle(
        self, index1: int, index2: int, index3: int, mic: bool = True
    ) -> float:
        cart = self.cart_coords
        v1 = cart[index1] - cart[index2]
        v2 = cart[index3] - cart[index2]
        partial = not np.all(getattr(self, 'pbc', [True]*3))
        if mic and self.is_crystal:
            inv = np.linalg.inv(self.lattice_vectors)
            for v in [v1, v2]:
                if partial:
                    from canvas.geometry.geometry.periodic_geometry import minimum_image
                    periodic = np.asarray(self.pbc, dtype=bool)
                    if periodic.any():
                        v[:] = minimum_image(v, self.lattice_vectors[periodic])
                    continue
                vf = np.dot(v, inv)
                v[:] = np.dot(vf - np.round(vf), self.lattice_vectors)
        n1 = np.linalg.norm(v1)
        n2 = np.linalg.norm(v2)
        if n1 < 1e-9 or n2 < 1e-9:
            return 0.0
        return float(
            np.rad2deg(np.arccos(np.clip(np.dot(v1, v2) / (n1 * n2), -1, 1)))
        )

    def get_dihedral(
        self,
        index1: int,
        index2: int,
        index3: int,
        index4: int,
        mic: bool = True,
    ) -> float:
        cart = self.cart_coords
        b1 = cart[index1] - cart[index2]
        b2 = cart[index2] - cart[index3]
        b3 = cart[index3] - cart[index4]
        partial = not np.all(getattr(self, 'pbc', [True]*3))
        if mic and self.is_crystal:
            inv = np.linalg.inv(self.lattice_vectors)
            for v in [b1, b2, b3]:
                if partial:
                    from canvas.geometry.geometry.periodic_geometry import minimum_image
                    periodic = np.asarray(self.pbc, dtype=bool)
                    if periodic.any():
                        v[:] = minimum_image(v, self.lattice_vectors[periodic])
                    continue
                vf = np.dot(v, inv)
                v[:] = np.dot(vf - np.round(vf), self.lattice_vectors)
        n1 = np.cross(b1, b2)
        n2 = np.cross(b2, b3)
        nm1, nm2 = np.linalg.norm(n1), np.linalg.norm(n2)
        if nm1 < 1e-9 or nm2 < 1e-9:
            return 0.0
        cos_a = np.dot(n1, n2) / (nm1 * nm2)
        angle = np.rad2deg(np.arccos(np.clip(cos_a, -1, 1)))
        return float(-angle) if np.dot(n1, b3) < 0 else float(angle)

    def get_neighbors(
        self, index: int, radius: float
    ) -> List[Tuple[int, float, np.ndarray]]:
        """
        Function:
            Finds all neighbor atoms within a specified cutoff radius around a target atom.
            For periodic systems (crystals), this rigorously handles periodic boundary 
            conditions by expanding the search grid across multiple periodic images, 
            ensuring no neighbors are missed even if the radius exceeds the cell dimensions.

        Args:
            index (int): The index of the central atom.
            radius (float): The cutoff radius for the neighbor search in Angstroms.

        Returns:
            List[Tuple[int, float, np.ndarray]]: A list of tuples containing:
                - Target atom index (int).
                - Distance to the neighbor in Angstroms (float).
                - The periodic image translation vector (np.ndarray of shape (3,), 
                  representing [nx, ny, nz]). For non-periodic systems, this is [0, 0, 0].
            The list is sorted in ascending order of distance.
        """
        if not self.is_crystal:
            # For molecules / non-periodic systems
            cart = self.cart_coords
            center_cart = cart[index]
            dists = np.linalg.norm(cart - center_cart, axis=1)
            
            # Mask out the central atom itself (distance > 1e-8) and outside radius
            mask = (dists <= radius) & (dists > 1e-8)
            inds = np.where(mask)[0]
            
            neighbors = [
                (int(i), float(dists[i]), np.zeros(3, dtype=int))
                for i in inds
            ]
            return sorted(neighbors, key=lambda x: x[1])

        # For periodic crystals (Grid Translation Expansion)
        frac = self.frac_coords
        center_frac = frac[index]
        
        # 1. Calculate the required number of periodic image expansions (n_shift)
        # We project the search sphere onto the reciprocal space directions to 
        # find the absolute minimum perpendicular width of the cell boundaries.
        inv_matrix = np.linalg.inv(self.lattice_vectors)
        perpendicular_lengths = 1.0 / np.linalg.norm(inv_matrix, axis=0)
        n_shift = np.ceil(radius / perpendicular_lengths).astype(int)
        periodic = np.asarray(getattr(self, 'pbc', [True]*3), dtype=bool)
        n_shift[~periodic] = 0
        
        # 2. Generate the 3D translation grid [(-nx, -ny, -nz) ... (nx, ny, nz)]
        ix = np.arange(-n_shift[0], n_shift[0] + 1)
        iy = np.arange(-n_shift[1], n_shift[1] + 1)
        iz = np.arange(-n_shift[2], n_shift[2] + 1)
        
        # Create a meshgrid and reshape into a list of 3D translation vectors
        shifts = np.stack(
            np.meshgrid(ix, iy, iz, indexing='ij'), axis=-1
        ).reshape(-1, 3)
        
        neighbors = []
        
        # 3. Iterate over all atoms to find valid periodic images
        for j, target_frac in enumerate(frac):
            atom_shifts = shifts
            if not periodic.all():
                # Open coordinates can lie outside the box; periodic offsets must
                # still be centered on this pair, with no open-axis images.
                offset = np.zeros(3, dtype=int)
                offset[periodic] = -np.rint((target_frac-center_frac)[periodic]).astype(int)
                atom_shifts = shifts + offset
            # Apply all grid translations simultaneously via NumPy broadcasting
            shifted_fracs = target_frac + atom_shifts
            
            # Calculate fractional displacement vectors from the center atom
            disp_frac = shifted_fracs - center_frac
            
            # Convert fractional displacements to Cartesian displacements
            disp_cart = np.dot(disp_frac, self.lattice_vectors)
            
            # Calculate Euclidean distances
            dists = np.linalg.norm(disp_cart, axis=1)
            
            # Find indices of images that fall strictly within the cutoff sphere.
            # (dists > 1e-8 strictly excludes the center atom itself at the home cell)
            valid_indices = np.where((dists <= radius) & (dists > 1e-8))[0]
            
            for v_idx in valid_indices:
                neighbors.append((
                    int(j), 
                    float(dists[v_idx]), 
                    atom_shifts[v_idx].astype(int)
                ))
                
        # 4. Return the results sorted by distance
        return sorted(neighbors, key=lambda x: x[1])

    # =========================================================================
    # --- Basic Manipulations (Delegating to Mixin) ---
    # =========================================================================

    def to_cartesian(self) -> None:
        """Converts atomic coordinates to Cartesian system (in-place)."""
        if not self._cartesian:
            self.atomic_coords, self._cartesian = self.cart_coords, True

    def to_direct(self) -> None:
        """Converts atomic coordinates to fractional system (in-place)."""
        if self._cartesian:
            self.atomic_coords, self._cartesian = self.frac_coords, False

    def print(
        self,
        atoms: bool = True,
        digits: int = 6,
        group_by_element: bool = False,
    ) -> None:
        """Prints structure summary."""
        print("Lattice Vectors (Å):")
        for v in self.lattice_vectors:
            print(
                f"  {v[0]:.{digits}f} {v[1]:.{digits}f} {v[2]:.{digits}f}"
            )
        if not atoms:
            return
        ctype = "Cartesian" if self._cartesian else "Fractional"
        print(f"\nAtomic Coordinates ({ctype}):")
        idx = (
            np.argsort(self.atomic_species)
            if group_by_element
            else range(self.num_atoms)
        )
        for i in idx:
            s, c = self.atomic_species[i], self.atomic_coords[i]
            print(
                f"  Atom {i:3d} ({s}): {c[0]:.{digits}f} {c[1]:.{digits}f} "
                f"{c[2]:.{digits}f}"
            )

    # =========================================================================
    # --- Core Builder Proxies (Delegated safely via _get_builder) ---
    # =========================================================================

    def make_supercell(
        self, scaling_factors: Union[List[int], List[float], int], target_mode: str = 'factors', use_conventional: bool = False
    ) -> "Structure":
        """
        Creates a supercell with enhanced scaling modes and standardization support.
        Usage: bulk_super = struct.make_supercell([2, 2, 2])
        """
        return _get_builder().create_supercell(self, scaling_factors, target_mode, use_conventional)

    def make_slab(
        self, miller_index: List[int], nlayer: int, vacuum: float, from_conventional: bool = True, orthogonalize: bool = True, shiftz: float = 0.0
    ) -> "Structure":
        """
        Creates a slab structure (surface model) from a bulk structure based on Miller indices.
        Usage: slab = struct.make_slab(miller_index=[1, 0, 0], nlayer=4, vacuum=15.0)
        """
        return _get_builder().create_slab(self, miller_index, nlayer, vacuum, from_conventional, orthogonalize, shiftz)

    def apply_strain(self, strain: Union[float, List[float], np.ndarray]) -> "Structure":
        """
        Applies a geometric strain to the structure's lattice and returns a newly deformed model.
        Usage: strained_struct = struct.apply_strain(0.01)
        """
        return _get_builder().apply_strain(self, strain)

    def add_vacuum(self, axis: int, vacuum_size: float) -> "Structure":
        """
        Expands the bounding box by adding a physical vacuum gap along a specified vector.
        Usage: isolated_slab = struct.add_vacuum(axis=2, vacuum_size=20.0)
        """
        return _get_builder().add_vacuum(self, axis, vacuum_size)

    def apply_transformation(self, transformation_matrix: np.ndarray) -> "Structure":
        """
        Applies a 3x3 transformation matrix to redefine the cell and maps all atoms.
        Usage: reconstructed_cell = struct.apply_transformation(trans_matrix)
        """
        return _get_builder().apply_transformation(self, transformation_matrix)

    def orthogonalize(self) -> "Structure":
        """
        Enforces a 90-degree orthogonal mapping geometry if mathematical symmetry permits.
        """
        return _get_builder().orthogonalize(self)
        
    def add_adsorbate(
        self, 
        adsorbate: "Structure", 
        height: float, 
        position: Sequence[float], 
        rotation_angles: Optional[Dict[str, float]] = None
    ) -> "Structure":
        """
        Function:
            Place an independent adsorbate above this structure through StructureModels.

        Args:
            adsorbate (Structure): Guest structure; this host and the guest are unchanged.
            height (float): Finite guest height in Angstroms along the local surface normal.
            position (Sequence[float]): Two in-plane fractional surface coordinates.
            rotation_angles (dict or None): Optional Cartesian rotations in degrees,
                keyed by x, y and z. None applies no additional rotation.

        Returns:
            Structure: Independent merged structure from the adsorption placement owner,
                with its native site ordering and synchronized site properties.

        Raises:
            ValueError: Invalid placement geometry, rotation, height or position.
            TypeError: The adsorption owner rejects incompatible input structures.

        Usage:
            decorated = slab.add_adsorbate(guest, 1.5, [0.25, 0.5])

        Notes:
            Modeling imports are delayed until this call to avoid an import cycle.
        """
        # Resolve the owner at call time to avoid a structures/modeling import cycle.
        from canvas.geometry.modeling.api.models import StructureModels

        return StructureModels.add_adsorbate(
            self, adsorbate, height, position, rotation_angles
        )
