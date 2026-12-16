# -*- coding: utf-8 -*-
# PRESERVED CODE NOTICE - DO NOT DELETE: ATOMKIT Crystallographic Symmetry & Wyckoff Engine
"""
structure_symmetry.py

A Python module for retrieving crystallographic information and analyzing 
site symmetries/Wyckoff positions for all 230 space groups.
"""

from __future__ import annotations
from typing import TYPE_CHECKING, Optional, Dict, List, Any
from dataclasses import dataclass
import inspect
import os
import numpy as np
import spglib
import warnings

if TYPE_CHECKING:
    from canvas.geometry.structures.model import Structure


def _symmetry_dataset(cell, symprec):
    """Resolve a dataset without changing spglib's process-wide error policy.

    Args:
        cell: Spglib row lattice, fractional positions and species identifiers.
        symprec: Cartesian symmetry tolerance in angstrom.
    Returns:
        object | None: Actual dataset, or None for a legacy symmetry failure.
    Raises:
        Exception: Modern spglib failures and unexpected errors propagate unchanged.
    Usage:
        dataset = _symmetry_dataset(structure.get_spglib_cell(), 1e-5)
    """
    get_dataset = spglib.get_symmetry_dataset
    parameter = inspect.signature(get_dataset).parameters.get("_throw")
    options = (
        {"_throw": True}
        if parameter is not None and parameter.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY
        ) else {}
    )
    error_type = getattr(spglib, "SpglibError", ())
    if not isinstance(error_type, type) or not issubclass(error_type, Exception):
        error_type = ()
    try:
        return get_dataset(cell, symprec=symprec, **options)
    except error_type:
        policy = os.environ.get("SPGLIB_OLD_ERROR_HANDLING")
        legacy = (
            policy.lower() not in ("false", "0") if policy is not None
            else getattr(getattr(spglib, "error", None), "OLD_ERROR_HANDLING", False)
        )
        if not legacy:
            raise
        return None


@dataclass
class SpacegroupInfo:
    """Internal data class to hold the static information from the database."""
    entry_index: int; spg_number: int; schoenflies: str; hall_symbol: str
    international_full: str; international_short: str; crystal_system: str
    centering: str; crystal_class: str; laue_class: str; pointgroup_number: int
    pointgroup_symbol: str; has_inversion: bool


def _extract_spglib_dataset_dict(dataset: Any) -> Dict[str, Any]:
    """
    Converts an spglib symmetry dataset into a native JSON-serializable dictionary.
    Supports both modern SpglibDataset objects (spglib >= 2.5) and legacy dictionaries
    without triggering deprecation warnings or leaking class methods.
    """
    if dataset is None:
        return {}
    if hasattr(dataset, "to_dict") and callable(dataset.to_dict):
        try:
            return dataset.to_dict()
        except Exception:
            pass
    if hasattr(dataset, "__dataclass_fields__"):
        try:
            import dataclasses
            return dataclasses.asdict(dataset)
        except Exception:
            pass
    if isinstance(dataset, dict):
        return dict(dataset)

    # Attribute-based extraction fallback for SpglibDataset
    result: Dict[str, Any] = {}
    known_fields = [
        "number", "international", "hall", "hall_number", "choice",
        "transformation_matrix", "origin_shift", "wyckoffs",
        "site_symmetry_symbols", "equivalent_atoms", "crystallographic_orbits",
        "primitive_lattice", "mapping_to_primitive", "rotations",
        "translations", "pointgroup", "std_lattice", "std_types",
        "std_positions", "std_rotation_matrix", "std_mapping_to_primitive"
    ]
    for key in known_fields:
        if hasattr(dataset, key):
            val = getattr(dataset, key)
            if not callable(val):
                result[key] = val
        elif isinstance(dataset, dict) or hasattr(dataset, "__getitem__"):
            try:
                result[key] = dataset[key]
            except Exception:
                pass
    return result


class StructureSymmetry:
    """
    Analyzes and holds spacegroup symmetry and Wyckoff site positions for a Structure object.

    Provides a clean @classmethod API entry point for backend HTTP dispatchers.

    Attributes:
        spacegroup_number (int): International space group number (e.g., 227).
        international_symbol (str): International short symbol (e.g., "Fd-3m").
        schoenflies (str): Schoenflies symbol (e.g., "Oh^7").
        crystal_system (str): Crystal system name (e.g., "Cubic").
        bravais_symbol (str): Pearson Bravais lattice symbol (e.g., "cF").
        pointgroup_symbol (str): Point group symbol (e.g., "Oh").
        wyckoff_letters (list[str]): Wyckoff letter for each atom in the cell.
        equivalent_atoms (list[int]): Symmetry-equivalent atom group mapping array.
        wyckoff_symbols (list[str]): Wyckoff symbols formatted with cell multiplicity (e.g., ['8a', '16d']).
        unique_sites (list[dict]): Extracted symmetry-inequivalent representative sites.
    """

    def __init__(self, structure: 'Structure', symprec: float = 1e-5):
        """
        Initializes the symmetry analysis for a given structure.

        Args:
            structure (Structure): The parent Structure object to analyze.
            symprec (float, optional): Spglib symmetry precision tolerance. Defaults to 1e-5.
        """
        self._structure = structure
        self.symprec = symprec
        self._db_entry: Optional[SpacegroupInfo] = None

        # --- Core Spacegroup Attributes ---
        self.spacegroup_number: Optional[int] = None
        self.international_symbol: Optional[str] = None
        self.schoenflies: Optional[str] = None
        self.crystal_system: Optional[str] = None
        self.bravais_symbol: Optional[str] = None
        self.pointgroup_symbol: Optional[str] = None

        # --- Wyckoff & Site Symmetry Attributes ---
        self.wyckoff_letters: Optional[List[str]] = None
        self.equivalent_atoms: Optional[List[int]] = None
        self.wyckoff_symbols: Optional[List[str]] = None
        self.unique_sites: Optional[List[Dict[str, Any]]] = None

        self.spglib_dataset: Optional[Dict[str, Any]] = None

        self._analyze()

    @classmethod
    def analyze_symmetry(
        cls,
        structure: 'Structure',
        symprec: float = 1e-5,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Unified factory class method providing a clean API entry point.

        Args:
            structure (Structure): Input structure object to analyze.
            symprec (float, optional): Spglib symmetry precision tolerance. Defaults to 1e-5.
            **kwargs: Additional keyword arguments.

        Returns:
            Dict[str, Any]: Comprehensive JSON-serializable dictionary containing spacegroup
                            metadata, Pearson Bravais lattice, Wyckoff symbols, and unique sites.
        """
        instance = cls(structure=structure, symprec=symprec, **kwargs)
        return instance.get_summary()

    def _analyze(self):
        """Performs symmetry & Wyckoff position analysis using spglib and internal database."""
        try:
            # 1. Primary symmetry determination from spglib
            cell = self._structure.get_spglib_cell()
            dataset = _symmetry_dataset(cell, self.symprec)
            if dataset is None:
                warnings.warn("spglib failed to determine symmetry for the given structure.")
                return

            # Attribute-first resolution avoids spglib >= 2.5 DeprecationWarning
            def _get_val(obj: Any, key: str) -> Any:
                if hasattr(obj, key):
                    return getattr(obj, key)
                if isinstance(obj, dict):
                    return obj.get(key)
                if hasattr(obj, "__getitem__"):
                    try:
                        return obj[key]
                    except (KeyError, IndexError, TypeError):
                        pass
                return None

            ds_number = _get_val(dataset, "number")
            ds_international = _get_val(dataset, "international")
            self.spacegroup_number = int(ds_number) if ds_number is not None else None
            self.international_symbol = str(ds_international) if ds_international is not None else None

            # 2. Extract Wyckoff letters & symmetry-equivalent mapping
            wyckoff_raw = _get_val(dataset, "wyckoffs")
            self.wyckoff_letters = (
                wyckoff_raw.tolist() if isinstance(wyckoff_raw, np.ndarray) else list(wyckoff_raw or [])
            )

            eq_raw = _get_val(dataset, "equivalent_atoms")
            self.equivalent_atoms = (
                eq_raw.tolist() if isinstance(eq_raw, np.ndarray) else list(eq_raw or [])
            )

            # 3. Calculate full Wyckoff symbols (e.g., '8a', '16d', '32e')
            eq_arr = np.array(self.equivalent_atoms)
            wyckoff_symbols = []
            for idx, letter in enumerate(self.wyckoff_letters):
                multiplicity = int(np.sum(eq_arr == eq_arr[idx]))
                wyckoff_symbols.append(f"{multiplicity}{letter}")
            self.wyckoff_symbols = wyckoff_symbols

            # 4. Extract symmetry-inequivalent representative sites (Unique Sites)
            unique_indices = np.unique(eq_arr)
            unique_sites = []

            elements = getattr(self._structure, 'elements', None) or getattr(self._structure, 'atomic_species', [])
            frac_coords = getattr(self._structure, 'fractional_positions', None)
            if frac_coords is None and hasattr(self._structure, 'frac_coords'):
                frac_coords = self._structure.frac_coords

            for eq_idx in unique_indices:
                mult = int(np.sum(eq_arr == eq_idx))
                letter = self.wyckoff_letters[eq_idx]
                symbol = f"{mult}{letter}"
                elem = elements[eq_idx] if elements and eq_idx < len(elements) else ""

                site_info = {
                    "representative_index": int(eq_idx),
                    "element": elem,
                    "wyckoff_letter": letter,
                    "wyckoff_symbol": symbol,
                    "multiplicity": mult,
                }
                if frac_coords is not None and eq_idx < len(frac_coords):
                    pos = frac_coords[eq_idx]
                    site_info["fractional_position"] = pos.tolist() if hasattr(pos, 'tolist') else list(pos)

                unique_sites.append(site_info)

            self.unique_sites = unique_sites

            # 5. Query internal database entry
            for entry in SPG_DATABASE:
                if entry.spg_number == self.spacegroup_number:
                    self._db_entry = entry
                    break

            if self._db_entry is None:
                warnings.warn(f"Could not find spacegroup number {self.spacegroup_number} in internal database.")
                return

            # 6. Populate user-facing attributes
            self.schoenflies = self._db_entry.schoenflies
            self.crystal_system = self._db_entry.crystal_system
            self.pointgroup_symbol = self._db_entry.pointgroup_symbol

            # 7. Calculate Pearson Bravais symbol
            self.bravais_symbol = self._calculate_bravais_symbol(
                self._db_entry.crystal_system, self._db_entry.centering
            )

        except Exception as e:
            warnings.warn(f"An error occurred during symmetry analysis: {e}")

    def _calculate_bravais_symbol(self, crystal_system: str, centering: str) -> str:
        """Calculates the Bravais lattice Pearson symbol."""
        system = crystal_system.strip()
        center = centering.strip()

        if system == 'Triclinic': return 'aP'
        if system == 'Monoclinic': return 'mP' if center == 'P' else 'mC'
        if system == 'Orthorhombic':
            if center == 'P': return 'oP'
            if center == 'C': return 'oC'
            if center == 'A': return 'oA'
            if center == 'B': return 'oB'
            if center == 'I': return 'oI'
            if center == 'F': return 'oF'
        if system == 'Tetragonal': return 'tP' if center == 'P' else 'tI'
        if system in ('Hexagonal', 'Trigonal'): return 'hP' if center == 'P' else 'hR'
        if system == 'Cubic':
            if center == 'P': return 'cP'
            if center == 'I': return 'cI'
            if center == 'F': return 'cF'
        return 'Unknown'

    def get_summary(self) -> Dict[str, Any]:
        """
        Exports a consolidated JSON-serializable dictionary of symmetry & Wyckoff properties.

        Returns:
            Dict[str, Any]: Consolidated dictionary ready for REST API delivery.
        """
        return {
            "spacegroup_number": self.spacegroup_number,
            "international_symbol": self.international_symbol,
            "schoenflies": self.schoenflies,
            "crystal_system": self.crystal_system,
            "bravais_symbol": self.bravais_symbol,
            "pointgroup_symbol": self.pointgroup_symbol,
            "wyckoff_letters": self.wyckoff_letters or [],
            "equivalent_atoms": self.equivalent_atoms or [],
            "wyckoff_symbols": self.wyckoff_symbols or [],
            "unique_sites": self.unique_sites or [],
            "spglib_dataset": self.spglib_dataset or {},
        }

    def __repr__(self) -> str:
        if self.spacegroup_number is not None:
            return (
                f"<StructureSymmetry: {self.international_symbol} "
                f"(No. {self.spacegroup_number}), "
                f"System: {self.crystal_system}, "
                f"Unique Sites: {len(self.unique_sites or [])}>"
            )
        return "<StructureSymmetry: Symmetry not found>"

    def __call__(self, **kwargs) -> Dict[str, Any]:
        """Callable wrapper for dynamic API dispatchers."""
        return self.get_summary()

# ==============================================================================
# --- THE COMPLETE DATABASE (SPG_DATABASE remains unchanged below) ---
# ==============================================================================
# This list contains the complete database of 530 space group settings,
# parsed from the original spgdb.txt file.
SPG_DATABASE: List[SpacegroupInfo] = [
   SpacegroupInfo(1, 1, 'C1^1', 'P 1', 'P 1', 'P1', 'Triclinic', 'P', '1', '-1', 1, 'C1', False),
   SpacegroupInfo(2, 2, 'Ci^1', '-P 1', 'P -1', 'P-1', 'Triclinic', 'P', '-1', '-1', 2, 'Ci', True),
   SpacegroupInfo(3, 3, 'C2^1', 'P 2y', 'P 1 2 1', 'P2', 'Monoclinic', 'P', '2', '2/m', 3, 'C2', False),
   SpacegroupInfo(4, 3, 'C2^1', 'P 2', 'P 1 1 2', 'P2', 'Monoclinic', 'P', '2', '2/m', 3, 'C2', False),
   SpacegroupInfo(5, 3, 'C2^1', 'P 2x', 'P 2 1 1', 'P2', 'Monoclinic', 'P', '2', '2/m', 3, 'C2', False),
   SpacegroupInfo(6, 4, 'C2^2', 'P 2yb', 'P 1 2_1 1', 'P2_1', 'Monoclinic', 'P', '2', '2/m', 3, 'C2', False),
   SpacegroupInfo(7, 4, 'C2^2', 'P 2c', 'P 1 1 2_1', 'P2_1', 'Monoclinic', 'P', '2', '2/m', 3, 'C2', False),
   SpacegroupInfo(8, 4, 'C2^2', 'P 2xa', 'P 2_1 1 1', 'P2_1', 'Monoclinic', 'P', '2', '2/m', 3, 'C2', False),
   SpacegroupInfo(9, 5, 'C2^3', 'C 2y', 'C 1 2 1', 'C2', 'Monoclinic', 'C', '2', '2/m', 3, 'C2', False),
   SpacegroupInfo(10, 5, 'C2^3', 'A 2y', 'A 1 2 1', 'C2', 'Monoclinic', 'C', '2', '2/m', 3, 'C2', False),
   SpacegroupInfo(11, 5, 'C2^3', 'I 2y', 'I 1 2 1', 'C2', 'Monoclinic', 'C', '2', '2/m', 3, 'C2', False),
   SpacegroupInfo(12, 5, 'C2^3', 'A 2', 'A 1 1 2', 'C2', 'Monoclinic', 'C', '2', '2/m', 3, 'C2', False),
   SpacegroupInfo(13, 5, 'C2^3', 'B 2', 'B 1 1 2', 'C2', 'Monoclinic', 'C', '2', '2/m', 3, 'C2', False),
   SpacegroupInfo(14, 5, 'C2^3', 'I 2', 'I 1 1 2', 'C2', 'Monoclinic', 'C', '2', '2/m', 3, 'C2', False),
   SpacegroupInfo(15, 5, 'C2^3', 'B 2x', 'B 2 1 1', 'C2', 'Monoclinic', 'C', '2', '2/m', 3, 'C2', False),
   SpacegroupInfo(16, 5, 'C2^3', 'C 2x', 'C 2 1 1', 'C2', 'Monoclinic', 'C', '2', '2/m', 3, 'C2', False),
   SpacegroupInfo(17, 5, 'C2^3', 'I 2x', 'I 2 1 1', 'C2', 'Monoclinic', 'C', '2', '2/m', 3, 'C2', False),
   SpacegroupInfo(18, 6, 'Cs^1', 'P -2y', 'P 1 m 1', 'Pm', 'Monoclinic', 'P', 'm', '2/m', 4, 'Cs', False),
   SpacegroupInfo(19, 6, 'Cs^1', 'P -2', 'P 1 1 m', 'Pm', 'Monoclinic', 'P', 'm', '2/m', 4, 'Cs', False),
   SpacegroupInfo(20, 6, 'Cs^1', 'P -2x', 'P m 1 1', 'Pm', 'Monoclinic', 'P', 'm', '2/m', 4, 'Cs', False),
   SpacegroupInfo(21, 7, 'Cs^2', 'P -2yc', 'P 1 c 1', 'Pc', 'Monoclinic', 'P', 'm', '2/m', 4, 'Cs', False),
   SpacegroupInfo(22, 7, 'Cs^2', 'P -2yac', 'P 1 n 1', 'Pc', 'Monoclinic', 'P', 'm', '2/m', 4, 'Cs', False),
   SpacegroupInfo(23, 7, 'Cs^2', 'P -2ya', 'P 1 a 1', 'Pc', 'Monoclinic', 'P', 'm', '2/m', 4, 'Cs', False),
   SpacegroupInfo(24, 7, 'Cs^2', 'P -2a', 'P 1 1 a', 'Pc', 'Monoclinic', 'P', 'm', '2/m', 4, 'Cs', False),
   SpacegroupInfo(25, 7, 'Cs^2', 'P -2ab', 'P 1 1 n', 'Pc', 'Monoclinic', 'P', 'm', '2/m', 4, 'Cs', False),
   SpacegroupInfo(26, 7, 'Cs^2', 'P -2b', 'P 1 1 b', 'Pc', 'Monoclinic', 'P', 'm', '2/m', 4, 'Cs', False),
   SpacegroupInfo(27, 7, 'Cs^2', 'P -2xb', 'P b 1 1', 'Pc', 'Monoclinic', 'P', 'm', '2/m', 4, 'Cs', False),
   SpacegroupInfo(28, 7, 'Cs^2', 'P -2xbc', 'P n 1 1', 'Pc', 'Monoclinic', 'P', 'm', '2/m', 4, 'Cs', False),
   SpacegroupInfo(29, 7, 'Cs^2', 'P -2xc', 'P c 1 1', 'Pc', 'Monoclinic', 'P', 'm', '2/m', 4, 'Cs', False),
   SpacegroupInfo(30, 8, 'Cs^3', 'C -2y', 'C 1 m 1', 'Cm', 'Monoclinic', 'C', 'm', '2/m', 4, 'Cs', False),
   SpacegroupInfo(31, 8, 'Cs^3', 'A -2y', 'A 1 m 1', 'Cm', 'Monoclinic', 'C', 'm', '2/m', 4, 'Cs', False),
   SpacegroupInfo(32, 8, 'Cs^3', 'I -2y', 'I 1 m 1', 'Cm', 'Monoclinic', 'C', 'm', '2/m', 4, 'Cs', False),
   SpacegroupInfo(33, 8, 'Cs^3', 'A -2', 'A 1 1 m', 'Cm', 'Monoclinic', 'C', 'm', '2/m', 4, 'Cs', False),
   SpacegroupInfo(34, 8, 'Cs^3', 'B -2', 'B 1 1 m', 'Cm', 'Monoclinic', 'C', 'm', '2/m', 4, 'Cs', False),
   SpacegroupInfo(35, 8, 'Cs^3', 'I -2', 'I 1 1 m', 'Cm', 'Monoclinic', 'C', 'm', '2/m', 4, 'Cs', False),
   SpacegroupInfo(36, 8, 'Cs^3', 'B -2x', 'B m 1 1', 'Cm', 'Monoclinic', 'C', 'm', '2/m', 4, 'Cs', False),
   SpacegroupInfo(37, 8, 'Cs^3', 'C -2x', 'C m 1 1', 'Cm', 'Monoclinic', 'C', 'm', '2/m', 4, 'Cs', False),
   SpacegroupInfo(38, 8, 'Cs^3', 'I -2x', 'I m 1 1', 'Cm', 'Monoclinic', 'C', 'm', '2/m', 4, 'Cs', False),
   SpacegroupInfo(39, 9, 'Cs^4', 'C -2yc', 'C 1 c 1', 'Cc', 'Monoclinic', 'C', 'm', '2/m', 4, 'Cs', False),
   SpacegroupInfo(40, 9, 'Cs^4', 'A -2yac', 'A 1 n 1', 'Cc', 'Monoclinic', 'C', 'm', '2/m', 4, 'Cs', False),
   SpacegroupInfo(41, 9, 'Cs^4', 'I -2ya', 'I 1 a 1', 'Cc', 'Monoclinic', 'C', 'm', '2/m', 4, 'Cs', False),
   SpacegroupInfo(42, 9, 'Cs^4', 'A -2ya', 'A 1 a 1', 'Cc', 'Monoclinic', 'C', 'm', '2/m', 4, 'Cs', False),
   SpacegroupInfo(43, 9, 'Cs^4', 'C -2ybc', 'C 1 n 1', 'Cc', 'Monoclinic', 'C', 'm', '2/m', 4, 'Cs', False),
   SpacegroupInfo(44, 9, 'Cs^4', 'I -2yc', 'I 1 c 1', 'Cc', 'Monoclinic', 'C', 'm', '2/m', 4, 'Cs', False),
   SpacegroupInfo(45, 9, 'Cs^4', 'A -2a', 'A 1 1 a', 'Cc', 'Monoclinic', 'C', 'm', '2/m', 4, 'Cs', False),
   SpacegroupInfo(46, 9, 'Cs^4', 'B -2bc', 'B 1 1 n', 'Cc', 'Monoclinic', 'C', 'm', '2/m', 4, 'Cs', False),
   SpacegroupInfo(47, 9, 'Cs^4', 'I -2b', 'I 1 1 b', 'Cc', 'Monoclinic', 'C', 'm', '2/m', 4, 'Cs', False),
   SpacegroupInfo(48, 9, 'Cs^4', 'B -2b', 'B 1 1 b', 'Cc', 'Monoclinic', 'C', 'm', '2/m', 4, 'Cs', False),
   SpacegroupInfo(49, 9, 'Cs^4', 'A -2ac', 'A 1 1 n', 'Cc', 'Monoclinic', 'C', 'm', '2/m', 4, 'Cs', False),
   SpacegroupInfo(50, 9, 'Cs^4', 'I -2a', 'I 1 1 a', 'Cc', 'Monoclinic', 'C', 'm', '2/m', 4, 'Cs', False),
   SpacegroupInfo(51, 9, 'Cs^4', 'B -2xb', 'B b 1 1', 'Cc', 'Monoclinic', 'C', 'm', '2/m', 4, 'Cs', False),
   SpacegroupInfo(52, 9, 'Cs^4', 'C -2xbc', 'C n 1 1', 'Cc', 'Monoclinic', 'C', 'm', '2/m', 4, 'Cs', False),
   SpacegroupInfo(53, 9, 'Cs^4', 'I -2xc', 'I c 1 1', 'Cc', 'Monoclinic', 'C', 'm', '2/m', 4, 'Cs', False),
   SpacegroupInfo(54, 9, 'Cs^4', 'C -2xc', 'C c 1 1', 'Cc', 'Monoclinic', 'C', 'm', '2/m', 4, 'Cs', False),
   SpacegroupInfo(55, 9, 'Cs^4', 'B -2xbc', 'B n 1 1', 'Cc', 'Monoclinic', 'C', 'm', '2/m', 4, 'Cs', False),
   SpacegroupInfo(56, 9, 'Cs^4', 'I -2xb', 'I b 1 1', 'Cc', 'Monoclinic', 'C', 'm', '2/m', 4, 'Cs', False),
   SpacegroupInfo(57, 10, 'C2h^1', '-P 2y', 'P 1 2/m 1', 'P2/m', 'Monoclinic', 'P', '2/m', '2/m', 5, 'C2h', True),
   SpacegroupInfo(58, 10, 'C2h^1', '-P 2', 'P 1 1 2/m', 'P2/m', 'Monoclinic', 'P', '2/m', '2/m', 5, 'C2h', True),
   SpacegroupInfo(59, 10, 'C2h^1', '-P 2x', 'P 2/m 1 1', 'P2/m', 'Monoclinic', 'P', '2/m', '2/m', 5, 'C2h', True),
   SpacegroupInfo(60, 11, 'C2h^2', '-P 2yb', 'P 1 2_1/m 1', 'P2_1/m', 'Monoclinic', 'P', '2/m', '2/m', 5, 'C2h', True),
   SpacegroupInfo(61, 11, 'C2h^2', '-P 2c', 'P 1 1 2_1/m', 'P2_1/m', 'Monoclinic', 'P', '2/m', '2/m', 5, 'C2h', True),
   SpacegroupInfo(62, 11, 'C2h^2', '-P 2xa', 'P 2_1/m 1 1', 'P2_1/m', 'Monoclinic', 'P', '2/m', '2/m', 5, 'C2h', True),
   SpacegroupInfo(63, 12, 'C2h^3', '-C 2y', 'C 1 2/m 1', 'C2/m', 'Monoclinic', 'C', '2/m', '2/m', 5, 'C2h', True),
   SpacegroupInfo(64, 12, 'C2h^3', '-A 2y', 'A 1 2/m 1', 'C2/m', 'Monoclinic', 'C', '2/m', '2/m', 5, 'C2h', True),
   SpacegroupInfo(65, 12, 'C2h^3', '-I 2y', 'I 1 2/m 1', 'C2/m', 'Monoclinic', 'C', '2/m', '2/m', 5, 'C2h', True),
   SpacegroupInfo(66, 12, 'C2h^3', '-A 2', 'A 1 1 2/m', 'C2/m', 'Monoclinic', 'C', '2/m', '2/m', 5, 'C2h', True),
   SpacegroupInfo(67, 12, 'C2h^3', '-B 2', 'B 1 1 2/m', 'C2/m', 'Monoclinic', 'C', '2/m', '2/m', 5, 'C2h', True),
   SpacegroupInfo(68, 12, 'C2h^3', '-I 2', 'I 1 1 2/m', 'C2/m', 'Monoclinic', 'C', '2/m', '2/m', 5, 'C2h', True),
   SpacegroupInfo(69, 12, 'C2h^3', '-B 2x', 'B 2/m 1 1', 'C2/m', 'Monoclinic', 'C', '2/m', '2/m', 5, 'C2h', True),
   SpacegroupInfo(70, 12, 'C2h^3', '-C 2x', 'C 2/m 1 1', 'C2/m', 'Monoclinic', 'C', '2/m', '2/m', 5, 'C2h', True),
   SpacegroupInfo(71, 12, 'C2h^3', '-I 2x', 'I 2/m 1 1', 'C2/m', 'Monoclinic', 'C', '2/m', '2/m', 5, 'C2h', True),
   SpacegroupInfo(72, 13, 'C2h^4', '-P 2yc', 'P 1 2/c 1', 'P2/c', 'Monoclinic', 'P', '2/m', '2/m', 5, 'C2h', True),
   SpacegroupInfo(73, 13, 'C2h^4', '-P 2yac', 'P 1 2/n 1', 'P2/c', 'Monoclinic', 'P', '2/m', '2/m', 5, 'C2h', True),
   SpacegroupInfo(74, 13, 'C2h^4', '-P 2ya', 'P 1 2/a 1', 'P2/c', 'Monoclinic', 'P', '2/m', '2/m', 5, 'C2h', True),
   SpacegroupInfo(75, 13, 'C2h^4', '-P 2a', 'P 1 1 2/a', 'P2/c', 'Monoclinic', 'P', '2/m', '2/m', 5, 'C2h', True),
   SpacegroupInfo(76, 13, 'C2h^4', '-P 2ab', 'P 1 1 2/n', 'P2/c', 'Monoclinic', 'P', '2/m', '2/m', 5, 'C2h', True),
   SpacegroupInfo(77, 13, 'C2h^4', '-P 2b', 'P 1 1 2/b', 'P2/c', 'Monoclinic', 'P', '2/m', '2/m', 5, 'C2h', True),
   SpacegroupInfo(78, 13, 'C2h^4', '-P 2xb', 'P 2/b 1 1', 'P2/c', 'Monoclinic', 'P', '2/m', '2/m', 5, 'C2h', True),
   SpacegroupInfo(79, 13, 'C2h^4', '-P 2xbc', 'P 2/n 1 1', 'P2/c', 'Monoclinic', 'P', '2/m', '2/m', 5, 'C2h', True),
   SpacegroupInfo(80, 13, 'C2h^4', '-P 2xc', 'P 2/c 1 1', 'P2/c', 'Monoclinic', 'P', '2/m', '2/m', 5, 'C2h', True),
   SpacegroupInfo(81, 14, 'C2h^5', '-P 2ybc', 'P 1 2_1/c 1', 'P2_1/c', 'Monoclinic', 'P', '2/m', '2/m', 5, 'C2h', True),
   SpacegroupInfo(82, 14, 'C2h^5', '-P 2yn', 'P 1 2_1/n 1', 'P2_1/c', 'Monoclinic', 'P', '2/m', '2/m', 5, 'C2h', True),
   SpacegroupInfo(83, 14, 'C2h^5', '-P 2yab', 'P 1 2_1/a 1', 'P2_1/c', 'Monoclinic', 'P', '2/m', '2/m', 5, 'C2h', True),
   SpacegroupInfo(84, 14, 'C2h^5', '-P 2ac', 'P 1 1 2_1/a', 'P2_1/c', 'Monoclinic', 'P', '2/m', '2/m', 5, 'C2h', True),
   SpacegroupInfo(85, 14, 'C2h^5', '-P 2n', 'P 1 1 2_1/n', 'P2_1/c', 'Monoclinic', 'P', '2/m', '2/m', 5, 'C2h', True),
   SpacegroupInfo(86, 14, 'C2h^5', '-P 2bc', 'P 1 1 2_1/b', 'P2_1/c', 'Monoclinic', 'P', '2/m', '2/m', 5, 'C2h', True),
   SpacegroupInfo(87, 14, 'C2h^5', '-P 2xab', 'P 2_1/b 1 1', 'P2_1/c', 'Monoclinic', 'P', '2/m', '2/m', 5, 'C2h', True),
   SpacegroupInfo(88, 14, 'C2h^5', '-P 2xn', 'P 2_1/n 1 1', 'P2_1/c', 'Monoclinic', 'P', '2/m', '2/m', 5, 'C2h', True),
   SpacegroupInfo(89, 14, 'C2h^5', '-P 2xac', 'P 2_1/c 1 1', 'P2_1/c', 'Monoclinic', 'P', '2/m', '2/m', 5, 'C2h', True),
   SpacegroupInfo(90, 15, 'C2h^6', '-C 2yc', 'C 1 2/c 1', 'C2/c', 'Monoclinic', 'C', '2/m', '2/m', 5, 'C2h', True),
   SpacegroupInfo(91, 15, 'C2h^6', '-A 2yac', 'A 1 2/n 1', 'C2/c', 'Monoclinic', 'C', '2/m', '2/m', 5, 'C2h', True),
   SpacegroupInfo(92, 15, 'C2h^6', '-I 2ya', 'I 1 2/a 1', 'C2/c', 'Monoclinic', 'C', '2/m', '2/m', 5, 'C2h', True),
   SpacegroupInfo(93, 15, 'C2h^6', '-A 2ya', 'A 1 2/a 1', 'C2/c', 'Monoclinic', 'C', '2/m', '2/m', 5, 'C2h', True),
   SpacegroupInfo(94, 15, 'C2h^6', '-C 2ybc', 'C 1 2/n 1', 'C2/c', 'Monoclinic', 'C', '2/m', '2/m', 5, 'C2h', True),
   SpacegroupInfo(95, 15, 'C2h^6', '-I 2yc', 'I 1 2/c 1', 'C2/c', 'Monoclinic', 'C', '2/m', '2/m', 5, 'C2h', True),
   SpacegroupInfo(96, 15, 'C2h^6', '-A 2a', 'A 1 1 2/a', 'C2/c', 'Monoclinic', 'C', '2/m', '2/m', 5, 'C2h', True),
   SpacegroupInfo(97, 15, 'C2h^6', '-B 2bc', 'B 1 1 2/n', 'C2/c', 'Monoclinic', 'C', '2/m', '2/m', 5, 'C2h', True),
   SpacegroupInfo(98, 15, 'C2h^6', '-I 2b', 'I 1 1 2/b', 'C2/c', 'Monoclinic', 'C', '2/m', '2/m', 5, 'C2h', True),
   SpacegroupInfo(99, 15, 'C2h^6', '-B 2b', 'B 1 1 2/b', 'C2/c', 'Monoclinic', 'C', '2/m', '2/m', 5, 'C2h', True),
   SpacegroupInfo(100, 15, 'C2h^6', '-A 2ac', 'A 1 1 2/n', 'C2/c', 'Monoclinic', 'C', '2/m', '2/m', 5, 'C2h', True),
   SpacegroupInfo(101, 15, 'C2h^6', '-I 2a', 'I 1 1 2/a', 'C2/c', 'Monoclinic', 'C', '2/m', '2/m', 5, 'C2h', True),
   SpacegroupInfo(102, 15, 'C2h^6', '-B 2xb', 'B 2/b 1 1', 'C2/c', 'Monoclinic', 'C', '2/m', '2/m', 5, 'C2h', True),
   SpacegroupInfo(103, 15, 'C2h^6', '-C 2xbc', 'C 2/n 1 1', 'C2/c', 'Monoclinic', 'C', '2/m', '2/m', 5, 'C2h', True),
   SpacegroupInfo(104, 15, 'C2h^6', '-I 2xc', 'I 2/c 1 1', 'C2/c', 'Monoclinic', 'C', '2/m', '2/m', 5, 'C2h', True),
   SpacegroupInfo(105, 15, 'C2h^6', '-C 2xc', 'C 2/c 1 1', 'C2/c', 'Monoclinic', 'C', '2/m', '2/m', 5, 'C2h', True),
   SpacegroupInfo(106, 15, 'C2h^6', '-B 2xbc', 'B 2/n 1 1', 'C2/c', 'Monoclinic', 'C', '2/m', '2/m', 5, 'C2h', True),
   SpacegroupInfo(107, 15, 'C2h^6', '-I 2xb', 'I 2/b 1 1', 'C2/c', 'Monoclinic', 'C', '2/m', '2/m', 5, 'C2h', True),
   SpacegroupInfo(108, 16, 'D2^1', 'P 2 2', 'P 2 2 2', 'P222', 'Orthorhombic', 'P', '222', 'mmm', 6, 'D2', False),
   SpacegroupInfo(109, 17, 'D2^2', 'P 2c 2', 'P 2 2 2_1', 'P222_1', 'Orthorhombic', 'P', '222', 'mmm', 6, 'D2', False),
   SpacegroupInfo(110, 17, 'D2^2', 'P 2a 2a', 'P 2_1 2 2', 'P2_122', 'Orthorhombic', 'P', '222', 'mmm', 6, 'D2', False),
   SpacegroupInfo(111, 17, 'D2^2', 'P 2 2b', 'P 2 2_1 2', 'P22_12', 'Orthorhombic', 'P', '222', 'mmm', 6, 'D2', False),
   SpacegroupInfo(112, 18, 'D2^3', 'P 2 2ab', 'P 2_1 2_1 2', 'P2_12_12', 'Orthorhombic', 'P', '222', 'mmm', 6, 'D2', False),
   SpacegroupInfo(113, 18, 'D2^3', 'P 2bc 2', 'P 2 2_1 2_1', 'P22_12_1', 'Orthorhombic', 'P', '222', 'mmm', 6, 'D2', False),
   SpacegroupInfo(114, 18, 'D2^3', 'P 2ac 2ac', 'P 2_1 2 2_1', 'P2_122_1', 'Orthorhombic', 'P', '222', 'mmm', 6, 'D2', False),
   SpacegroupInfo(115, 19, 'D2^4', 'P 2ac 2ab', 'P 2_1 2_1 2_1', 'P2_12_12_1', 'Orthorhombic', 'P', '222', 'mmm', 6, 'D2', False),
   SpacegroupInfo(116, 20, 'D2^5', 'C 2c 2', 'C 2 2 2_1', 'C222_1', 'Orthorhombic', 'C', '222', 'mmm', 6, 'D2', False),
   SpacegroupInfo(117, 20, 'D2^5', 'A 2a 2a', 'A 2_1 2 2', 'A2_122', 'Orthorhombic', 'A', '222', 'mmm', 6, 'D2', False),
   SpacegroupInfo(118, 20, 'D2^5', 'B 2 2b', 'B 2 2_1 2', 'B22_12', 'Orthorhombic', 'B', '222', 'mmm', 6, 'D2', False),
   SpacegroupInfo(119, 21, 'D2^6', 'C 2 2', 'C 2 2 2', 'C222', 'Orthorhombic', 'C', '222', 'mmm', 6, 'D2', False),
   SpacegroupInfo(120, 21, 'D2^6', 'A 2 2', 'A 2 2 2', 'A222', 'Orthorhombic', 'A', '222', 'mmm', 6, 'D2', False),
   SpacegroupInfo(121, 21, 'D2^6', 'B 2 2', 'B 2 2 2', 'B222', 'Orthorhombic', 'B', '222', 'mmm', 6, 'D2', False),
   SpacegroupInfo(122, 22, 'D2^7', 'F 2 2', 'F 2 2 2', 'F222', 'Orthorhombic', 'F', '222', 'mmm', 6, 'D2', False),
   SpacegroupInfo(123, 23, 'D2^8', 'I 2 2', 'I 2 2 2', 'I222', 'Orthorhombic', 'I', '222', 'mmm', 6, 'D2', False),
   SpacegroupInfo(124, 24, 'D2^9', 'I 2b 2c', 'I 2_1 2_1 2_1', 'I2_12_12_1', 'Orthorhombic', 'I', '222', 'mmm', 6, 'D2', False),
   SpacegroupInfo(125, 25, 'C2v^1', 'P 2 -2', 'P m m 2', 'Pmm2', 'Orthorhombic', 'P', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(126, 25, 'C2v^1', 'P -2 2', 'P 2 m m', 'P2mm', 'Orthorhombic', 'P', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(127, 25, 'C2v^1', 'P -2 -2', 'P m 2 m', 'Pm2m', 'Orthorhombic', 'P', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(128, 26, 'C2v^2', 'P 2c -2', 'P m c 2_1', 'Pmc2_1', 'Orthorhombic', 'P', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(129, 26, 'C2v^2', 'P 2c -2c', 'P c m 2_1', 'Pcm2_1', 'Orthorhombic', 'P', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(130, 26, 'C2v^2', 'P -2a 2a', 'P 2_1 m a', 'P2_1ma', 'Orthorhombic', 'P', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(131, 26, 'C2v^2', 'P -2 2a', 'P 2_1 a m', 'P2_1am', 'Orthorhombic', 'P', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(132, 26, 'C2v^2', 'P -2 -2b', 'P b 2_1 m', 'Pb2_1m', 'Orthorhombic', 'P', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(133, 26, 'C2v^2', 'P -2b -2', 'P m 2_1 b', 'Pm2_1b', 'Orthorhombic', 'P', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(134, 27, 'C2v^3', 'P 2 -2c', 'P c c 2', 'Pcc2', 'Orthorhombic', 'P', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(135, 27, 'C2v^3', 'P -2a 2', 'P 2 a a', 'P2aa', 'Orthorhombic', 'P', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(136, 27, 'C2v^3', 'P -2b -2b', 'P b 2 b', 'Pb2b', 'Orthorhombic', 'P', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(137, 28, 'C2v^4', 'P 2 -2a', 'P m a 2', 'Pma2', 'Orthorhombic', 'P', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(138, 28, 'C2v^4', 'P 2 -2b', 'P b m 2', 'Pbm2', 'Orthorhombic', 'P', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(139, 28, 'C2v^4', 'P -2b 2', 'P 2 m b', 'P2mb', 'Orthorhombic', 'P', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(140, 28, 'C2v^4', 'P -2c 2', 'P 2 c m', 'P2cm', 'Orthorhombic', 'P', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(141, 28, 'C2v^4', 'P -2c -2c', 'P c 2 m', 'Pc2m', 'Orthorhombic', 'P', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(142, 28, 'C2v^4', 'P -2a -2a', 'P m 2 a', 'Pm2a', 'Orthorhombic', 'P', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(143, 29, 'C2v^5', 'P 2c -2ac', 'P c a 2_1', 'Pca2_1', 'Orthorhombic', 'P', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(144, 29, 'C2v^5', 'P 2c -2b', 'P b c 2_1', 'Pbc2_1', 'Orthorhombic', 'P', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(145, 29, 'C2v^5', 'P -2b 2a', 'P 2_1 a b', 'P2_1ab', 'Orthorhombic', 'P', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(146, 29, 'C2v^5', 'P -2ac 2a', 'P 2_1 c a', 'P2_1ca', 'Orthorhombic', 'P', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(147, 29, 'C2v^5', 'P -2bc -2c', 'P c 2_1 b', 'Pc2_1b', 'Orthorhombic', 'P', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(148, 29, 'C2v^5', 'P -2a -2ab', 'P b 2_1 a', 'Pb2_1a', 'Orthorhombic', 'P', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(149, 30, 'C2v^6', 'P 2 -2bc', 'P n c 2', 'Pnc2', 'Orthorhombic', 'P', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(150, 30, 'C2v^6', 'P 2 -2ac', 'P c n 2', 'Pcn2', 'Orthorhombic', 'P', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(151, 30, 'C2v^6', 'P -2ac 2', 'P 2 n a', 'P2na', 'Orthorhombic', 'P', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(152, 30, 'C2v^6', 'P -2ab 2', 'P 2 a n', 'P2an', 'Orthorhombic', 'P', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(153, 30, 'C2v^6', 'P -2ab -2ab', 'P b 2 n', 'Pb2n', 'Orthorhombic', 'P', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(154, 30, 'C2v^6', 'P -2bc -2bc', 'P n 2 b', 'Pn2b', 'Orthorhombic', 'P', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(155, 31, 'C2v^7', 'P 2ac -2', 'P m n 2_1', 'Pmn2_1', 'Orthorhombic', 'P', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(156, 31, 'C2v^7', 'P 2bc -2bc', 'P n m 2_1', 'Pnm2_1', 'Orthorhombic', 'P', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(157, 31, 'C2v^7', 'P -2ab 2ab', 'P 2_1 m n', 'P2_1mn', 'Orthorhombic', 'P', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(158, 31, 'C2v^7', 'P -2 2ac', 'P 2_1 n m', 'P2_1nm', 'Orthorhombic', 'P', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(159, 31, 'C2v^7', 'P -2 -2bc', 'P n 2_1 m', 'Pn2_1m', 'Orthorhombic', 'P', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(160, 31, 'C2v^7', 'P -2ab -2', 'P m 2_1 n', 'Pm2_1n', 'Orthorhombic', 'P', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(161, 32, 'C2v^8', 'P 2 -2ab', 'P b a 2', 'Pba2', 'Orthorhombic', 'P', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(162, 32, 'C2v^8', 'P -2bc 2', 'P 2 c b', 'P2cb', 'Orthorhombic', 'P', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(163, 32, 'C2v^8', 'P -2ac -2ac', 'P c 2 a', 'Pc2a', 'Orthorhombic', 'P', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(164, 33, 'C2v^9', 'P 2c -2n', 'P n a 2_1', 'Pna2_1', 'Orthorhombic', 'P', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(165, 33, 'C2v^9', 'P 2c -2ab', 'P b n 2_1', 'Pbn2_1', 'Orthorhombic', 'P', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(166, 33, 'C2v^9', 'P -2bc 2a', 'P 2_1 n b', 'P2_1nb', 'Orthorhombic', 'P', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(167, 33, 'C2v^9', 'P -2n 2a', 'P 2_1 c n', 'P2_1cn', 'Orthorhombic', 'P', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(168, 33, 'C2v^9', 'P -2n -2ac', 'P c 2_1 n', 'Pc2_1n', 'Orthorhombic', 'P', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(169, 33, 'C2v^9', 'P -2ac -2n', 'P n 2_1 a', 'Pn2_1a', 'Orthorhombic', 'P', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(170, 34, 'C2v^10', 'P 2 -2n', 'P n n 2', 'Pnn2', 'Orthorhombic', 'P', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(171, 34, 'C2v^10', 'P -2n 2', 'P 2 n n', 'P2nn', 'Orthorhombic', 'P', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(172, 34, 'C2v^10', 'P -2n -2n', 'P n 2 n', 'Pn2n', 'Orthorhombic', 'P', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(173, 35, 'C2v^11', 'C 2 -2', 'C m m 2', 'Cmm2', 'Orthorhombic', 'C', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(174, 35, 'C2v^11', 'A -2 2', 'A 2 m m', 'A2mm', 'Orthorhombic', 'A', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(175, 35, 'C2v^11', 'B -2 -2', 'B m 2 m', 'Bm2m', 'Orthorhombic', 'B', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(176, 36, 'C2v^12', 'C 2c -2', 'C m c 2_1', 'Cmc2_1', 'Orthorhombic', 'C', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(177, 36, 'C2v^12', 'C 2c -2c', 'C c m 2_1', 'Ccm2_1', 'Orthorhombic', 'C', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(178, 36, 'C2v^12', 'A -2a 2a', 'A 2_1 m a', 'A2_1ma', 'Orthorhombic', 'A', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(179, 36, 'C2v^12', 'A -2 2a', 'A 2_1 a m', 'A2_1am', 'Orthorhombic', 'A', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(180, 36, 'C2v^12', 'B -2 -2b', 'B b 2_1 m', 'Bb2_1m', 'Orthorhombic', 'B', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(181, 36, 'C2v^12', 'B -2b -2', 'B m 2_1 b', 'Bm2_1b', 'Orthorhombic', 'B', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(182, 37, 'C2v^13', 'C 2 -2c', 'C c c 2', 'Ccc2', 'Orthorhombic', 'C', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(183, 37, 'C2v^13', 'A -2a 2', 'A 2 a a', 'A2aa', 'Orthorhombic', 'A', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(184, 37, 'C2v^13', 'B -2b -2b', 'B b 2 b', 'Bb2b', 'Orthorhombic', 'B', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(185, 38, 'C2v^14', 'A 2 -2', 'A m m 2', 'Amm2', 'Orthorhombic', 'A', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(186, 38, 'C2v^14', 'B 2 -2', 'B m m 2', 'Bmm2', 'Orthorhombic', 'B', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(187, 38, 'C2v^14', 'B -2 2', 'B 2 m m', 'B2mm', 'Orthorhombic', 'B', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(188, 38, 'C2v^14', 'C -2 2', 'C 2 m m', 'C2mm', 'Orthorhombic', 'C', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(189, 38, 'C2v^14', 'C -2 -2', 'C m 2 m', 'Cm2m', 'Orthorhombic', 'C', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(190, 38, 'C2v^14', 'A -2 -2', 'A m 2 m', 'Am2m', 'Orthorhombic', 'A', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(191, 39, 'C2v^15', 'A 2 -2c', 'A e m 2', 'Aem2', 'Orthorhombic', 'A', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(192, 39, 'C2v^15', 'B 2 -2c', 'B m e 2', 'Bme2', 'Orthorhombic', 'B', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(193, 39, 'C2v^15', 'B -2c 2', 'B 2 e m', 'B2em', 'Orthorhombic', 'B', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(194, 39, 'C2v^15', 'C -2b 2', 'C 2 m e', 'C2me', 'Orthorhombic', 'C', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(195, 39, 'C2v^15', 'C -2b -2b', 'C m 2 e', 'Cm2e', 'Orthorhombic', 'C', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(196, 39, 'C2v^15', 'A -2c -2c', 'A e 2 m', 'Ae2m', 'Orthorhombic', 'A', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(197, 40, 'C2v^16', 'A 2 -2a', 'A m a 2', 'Ama2', 'Orthorhombic', 'A', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(198, 40, 'C2v^16', 'B 2 -2b', 'B b m 2', 'Bbm2', 'Orthorhombic', 'B', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(199, 40, 'C2v^16', 'B -2b 2', 'B 2 m b', 'B2mb', 'Orthorhombic', 'B', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(200, 40, 'C2v^16', 'C -2c 2', 'C 2 c m', 'C2cm', 'Orthorhombic', 'C', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(201, 40, 'C2v^16', 'C -2c -2c', 'C c 2 m', 'Cc2m', 'Orthorhombic', 'C', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(202, 40, 'C2v^16', 'A -2a -2a', 'A m 2 a', 'Am2a', 'Orthorhombic', 'A', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(203, 41, 'C2v^17', 'A 2 -2ac', 'A e a 2', 'Aea2', 'Orthorhombic', 'A', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(204, 41, 'C2v^17', 'B 2 -2bc', 'B b e 2', 'Bbe2', 'Orthorhombic', 'B', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(205, 41, 'C2v^17', 'B -2bc 2', 'B 2 e b', 'B2eb', 'Orthorhombic', 'B', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(206, 41, 'C2v^17', 'C -2bc 2', 'C 2 c e', 'C2ce', 'Orthorhombic', 'C', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(207, 41, 'C2v^17', 'C -2bc -2bc', 'C c 2 e', 'Cc2e', 'Orthorhombic', 'C', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(208, 41, 'C2v^17', 'A -2ac -2ac', 'A e 2 a', 'Ae2a', 'Orthorhombic', 'A', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(209, 42, 'C2v^18', 'F 2 -2', 'F m m 2', 'Fmm2', 'Orthorhombic', 'F', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(210, 42, 'C2v^18', 'F -2 2', 'F 2 m m', 'F2mm', 'Orthorhombic', 'F', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(211, 42, 'C2v^18', 'F -2 -2', 'F m 2 m', 'Fm2m', 'Orthorhombic', 'F', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(212, 43, 'C2v^19', 'F 2 -2d', 'F d d 2', 'Fdd2', 'Orthorhombic', 'F', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(213, 43, 'C2v^19', 'F -2d 2', 'F 2 d d', 'F2dd', 'Orthorhombic', 'F', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(214, 43, 'C2v^19', 'F -2d -2d', 'F d 2 d', 'Fd2d', 'Orthorhombic', 'F', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(215, 44, 'C2v^20', 'I 2 -2', 'I m m 2', 'Imm2', 'Orthorhombic', 'I', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(216, 44, 'C2v^20', 'I -2 2', 'I 2 m m', 'I2mm', 'Orthorhombic', 'I', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(217, 44, 'C2v^20', 'I -2 -2', 'I m 2 m', 'Im2m', 'Orthorhombic', 'I', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(218, 45, 'C2v^21', 'I 2 -2c', 'I b a 2', 'Iba2', 'Orthorhombic', 'I', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(219, 45, 'C2v^21', 'I -2a 2', 'I 2 c b', 'I2cb', 'Orthorhombic', 'I', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(220, 45, 'C2v^21', 'I -2b -2b', 'I c 2 a', 'Ic2a', 'Orthorhombic', 'I', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(221, 46, 'C2v^22', 'I 2 -2a', 'I m a 2', 'Ima2', 'Orthorhombic', 'I', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(222, 46, 'C2v^22', 'I 2 -2b', 'I b m 2', 'Ibm2', 'Orthorhombic', 'I', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(223, 46, 'C2v^22', 'I -2b 2', 'I 2 m b', 'I2mb', 'Orthorhombic', 'I', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(224, 46, 'C2v^22', 'I -2c 2', 'I 2 c m', 'I2cm', 'Orthorhombic', 'I', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(225, 46, 'C2v^22', 'I -2c -2c', 'I c 2 m', 'Ic2m', 'Orthorhombic', 'I', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(226, 46, 'C2v^22', 'I -2a -2a', 'I m 2 a', 'Im2a', 'Orthorhombic', 'I', 'mm2', 'mmm', 7, 'C2v', False),
   SpacegroupInfo(227, 47, 'D2h^1', '-P 2 2', 'P 2/m 2/m 2/m', 'Pmmm', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(228, 48, 'D2h^2', 'P 2 2 -1n', 'P 2/n 2/n 2/n', 'Pnnn', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(229, 48, 'D2h^2', '-P 2ab 2bc', 'P 2/n 2/n 2/n', 'Pnnn', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(230, 49, 'D2h^3', '-P 2 2c', 'P 2/c 2/c 2/m', 'Pccm', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(231, 49, 'D2h^3', '-P 2a 2', 'P 2/m 2/a 2/a', 'Pmaa', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(232, 49, 'D2h^3', '-P 2b 2b', 'P 2/b 2/m 2/b', 'Pbmb', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(233, 50, 'D2h^4', 'P 2 2 -1ab', 'P 2/b 2/a 2/n', 'Pban', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(234, 50, 'D2h^4', '-P 2ab 2b', 'P 2/b 2/a 2/n', 'Pban', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(235, 50, 'D2h^4', 'P 2 2 -1bc', 'P 2/n 2/c 2/b', 'Pncb', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(236, 50, 'D2h^4', '-P 2b 2bc', 'P 2/n 2/c 2/b', 'Pncb', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(237, 50, 'D2h^4', 'P 2 2 -1ac', 'P 2/c 2/n 2/a', 'Pcna', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(238, 50, 'D2h^4', '-P 2a 2c', 'P 2/c 2/n 2/a', 'Pcna', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(239, 51, 'D2h^5', '-P 2a 2a', 'P 2_1/m 2/m 2/a', 'Pmma', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(240, 51, 'D2h^5', '-P 2b 2', 'P 2/m 2_1/m 2/b', 'Pmmb', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(241, 51, 'D2h^5', '-P 2 2b', 'P 2/b 2_1/m 2/m', 'Pbmm', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(242, 51, 'D2h^5', '-P 2c 2c', 'P 2/c 2/m 2_1/m', 'Pcmm', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(243, 51, 'D2h^5', '-P 2c 2', 'P 2/m 2/c 2_1/m', 'Pmcm', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(244, 51, 'D2h^5', '-P 2 2a', 'P 2_1/m 2/a 2/m', 'Pmam', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(245, 52, 'D2h^6', '-P 2a 2bc', 'P 2/n 2_1/n 2/a', 'Pnna', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(246, 52, 'D2h^6', '-P 2b 2n', 'P 2_1/n 2/n 2/b', 'Pnnb', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(247, 52, 'D2h^6', '-P 2n 2b', 'P 2/b 2/n 2_1/n', 'Pbnn', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(248, 52, 'D2h^6', '-P 2ab 2c', 'P 2/c 2_1/n 2/n', 'Pcnn', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(249, 52, 'D2h^6', '-P 2ab 2n', 'P 2_1/n 2/c 2/n', 'Pncn', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(250, 52, 'D2h^6', '-P 2n 2bc', 'P 2/n 2/a 2_1/n', 'Pnan', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(251, 53, 'D2h^7', '-P 2ac 2', 'P 2/m 2/n 2_1/a', 'Pmna', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(252, 53, 'D2h^7', '-P 2bc 2bc', 'P 2/n 2/m 2_1/b', 'Pnmb', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(253, 53, 'D2h^7', '-P 2ab 2ab', 'P 2_1/b 2/m 2/n', 'Pbmn', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(254, 53, 'D2h^7', '-P 2 2ac', 'P 2_1/c 2/n 2/m', 'Pcnm', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(255, 53, 'D2h^7', '-P 2 2bc', 'P 2/n 2_1/c 2/m', 'Pncm', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(256, 53, 'D2h^7', '-P 2ab 2', 'P 2/m 2_1/a 2/n', 'Pman', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(257, 54, 'D2h^8', '-P 2a 2ac', 'P 2_1/c 2/c 2/a', 'Pcca', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(258, 54, 'D2h^8', '-P 2b 2c', 'P 2/c 2_1/c 2/b', 'Pccb', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(259, 54, 'D2h^8', '-P 2a 2b', 'P 2/b 2_1/a 2/a', 'Pbaa', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(260, 54, 'D2h^8', '-P 2ac 2c', 'P 2/c 2/a 2_1/a', 'Pcaa', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(261, 54, 'D2h^8', '-P 2bc 2b', 'P 2/b 2/c 2_1/b', 'Pbcb', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(262, 54, 'D2h^8', '-P 2b 2ab', 'P 2_1/b 2/a 2/b', 'Pbab', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(263, 55, 'D2h^9', '-P 2 2ab', 'P 2_1/b 2_1/a 2/m', 'Pbam', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(264, 55, 'D2h^9', '-P 2bc 2', 'P 2/m 2_1/c 2_1/b', 'Pmcb', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(265, 55, 'D2h^9', '-P 2ac 2ac', 'P 2_1/c 2/m 2_1/a', 'Pcma', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(266, 56, 'D2h^10', '-P 2ab 2ac', 'P 2_1/c 2_1/c 2/n', 'Pccn', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(267, 56, 'D2h^10', '-P 2ac 2bc', 'P 2/n 2_1/a 2_1/a', 'Pnaa', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(268, 56, 'D2h^10', '-P 2bc 2ab', 'P 2_1/b 2/n 2_1/b', 'Pbnb', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(269, 57, 'D2h^11', '-P 2c 2b', 'P 2/b 2_1/c 2_1/m', 'Pbcm', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(270, 57, 'D2h^11', '-P 2c 2ac', 'P 2_1/c 2/a 2_1/m', 'Pcam', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(271, 57, 'D2h^11', '-P 2ac 2a', 'P 2_1/m 2/c 2_1/a', 'Pmca', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(272, 57, 'D2h^11', '-P 2b 2a', 'P 2_1/m 2_1/a 2/b', 'Pmab', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(273, 57, 'D2h^11', '-P 2a 2ab', 'P 2_1/b 2_1/m 2/a', 'Pbma', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(274, 57, 'D2h^11', '-P 2bc 2c', 'P 2/c 2_1/m 2_1/b', 'Pcmb', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(275, 58, 'D2h^12', '-P 2 2n', 'P 2_1/n 2_1/n 2/m', 'Pnnm', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(276, 58, 'D2h^12', '-P 2n 2', 'P 2/m 2_1/n 2_1/n', 'Pmnn', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(277, 58, 'D2h^12', '-P 2n 2n', 'P 2_1/n 2/m 2_1/n', 'Pnmn', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(278, 59, 'D2h^13', 'P 2 2ab -1ab', 'P 2_1/m 2_1/m 2/n', 'Pmmn', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(279, 59, 'D2h^13', '-P 2ab 2a', 'P 2_1/m 2_1/m 2/n', 'Pmmn', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(280, 59, 'D2h^13', 'P 2bc 2 -1bc', 'P 2/n 2_1/m 2_1/m', 'Pnmm', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(281, 59, 'D2h^13', '-P 2c 2bc', 'P 2/n 2_1/m 2_1/m', 'Pnmm', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(282, 59, 'D2h^13', 'P 2ac 2ac -1ac', 'P 2_1/m 2/n 2_1/m', 'Pmnm', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(283, 59, 'D2h^13', '-P 2c 2a', 'P 2_1/m 2/n 2_1/m', 'Pmnm', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(284, 60, 'D2h^14', '-P 2n 2ab', 'P 2_1/b 2/c 2_1/n', 'Pbcn', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(285, 60, 'D2h^14', '-P 2n 2c', 'P 2/c 2_1/a 2_1/n', 'Pcan', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(286, 60, 'D2h^14', '-P 2a 2n', 'P 2_1/n 2_1/c 2/a', 'Pnca', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(287, 60, 'D2h^14', '-P 2bc 2n', 'P 2_1/n 2/a 2_1/b', 'Pnab', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(288, 60, 'D2h^14', '-P 2ac 2b', 'P 2/b 2_1/n 2_1/a', 'Pbna', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(289, 60, 'D2h^14', '-P 2b 2ac', 'P 2_1/c 2_1/n 2/b', 'Pcnb', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(290, 61, 'D2h^15', '-P 2ac 2ab', 'P 2_1/b 2_1/c 2_1/a', 'Pbca', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(291, 61, 'D2h^15', '-P 2bc 2ac', 'P 2_1/c 2_1/a 2_1/b', 'Pcab', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(292, 62, 'D2h^16', '-P 2ac 2n', 'P 2_1/n 2_1/m 2_1/a', 'Pnma', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(293, 62, 'D2h^16', '-P 2bc 2a', 'P 2_1/m 2_1/n 2_1/b', 'Pmnb', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(294, 62, 'D2h^16', '-P 2c 2ab', 'P 2_1/b 2_1/n 2_1/m', 'Pbnm', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(295, 62, 'D2h^16', '-P 2n 2ac', 'P 2_1/c 2_1/m 2_1/n', 'Pcmn', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(296, 62, 'D2h^16', '-P 2n 2a', 'P 2_1/m 2_1/c 2_1/n', 'Pmcn', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(297, 62, 'D2h^16', '-P 2c 2n', 'P 2_1/n 2_1/a 2_1/m', 'Pnam', 'Orthorhombic', 'P', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(298, 63, 'D2h^17', '-C 2c 2', 'C 2/m 2/c 2_1/m', 'Cmcm', 'Orthorhombic', 'C', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(299, 63, 'D2h^17', '-C 2c 2c', 'C 2/c 2/m 2_1/m', 'Ccmm', 'Orthorhombic', 'C', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(300, 63, 'D2h^17', '-A 2a 2a', 'A 2_1/m 2/m 2/a', 'Amma', 'Orthorhombic', 'A', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(301, 63, 'D2h^17', '-A 2 2a', 'A 2_1/m 2/a 2/m', 'Amam', 'Orthorhombic', 'A', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(302, 63, 'D2h^17', '-B 2 2b', 'B 2/b 2_1/m 2/m', 'Bbmm', 'Orthorhombic', 'B', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(303, 63, 'D2h^17', '-B 2bc 2', 'B 2/m 2_1/m 2/b', 'Bmmb', 'Orthorhombic', 'B', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(304, 64, 'D2h^18', '-C 2bc 2', 'C 2/m 2/c 2_1/e', 'Cmce', 'Orthorhombic', 'C', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(305, 64, 'D2h^18', '-C 2bc 2bc', 'C 2/c 2/m 2_1/e', 'Ccme', 'Orthorhombic', 'C', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(306, 64, 'D2h^18', '-A 2ac 2ac', 'A 2_1/e 2/m 2/a', 'Aema', 'Orthorhombic', 'A', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(307, 64, 'D2h^18', '-A 2 2ac', 'A 2_1/e 2/a 2/m', 'Aeam', 'Orthorhombic', 'A', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(308, 64, 'D2h^18', '-B 2 2bc', 'B 2/b 2_1/e 2/m', 'Bbem', 'Orthorhombic', 'B', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(309, 64, 'D2h^18', '-B 2bc 2', 'B 2/m 2_1/e 2/b', 'Bmeb', 'Orthorhombic', 'B', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(310, 65, 'D2h^19', '-C 2 2', 'C 2/m 2/m 2/m', 'Cmmm', 'Orthorhombic', 'C', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(311, 65, 'D2h^19', '-A 2 2', 'A 2/m 2/m 2/m', 'Ammm', 'Orthorhombic', 'A', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(312, 65, 'D2h^19', '-B 2 2', 'B 2/m 2/m 2/m', 'Bmmm', 'Orthorhombic', 'B', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(313, 66, 'D2h^20', '-C 2 2c', 'C 2/c 2/c 2/m', 'Cccm', 'Orthorhombic', 'C', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(314, 66, 'D2h^20', '-A 2a 2', 'A 2/m 2/a 2/a', 'Amaa', 'Orthorhombic', 'A', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(315, 66, 'D2h^20', '-B 2b 2b', 'B 2/b 2/m 2/b', 'Bbmb', 'Orthorhombic', 'B', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(316, 67, 'D2h^21', '-C 2b 2', 'C 2/m 2/m 2/e', 'Cmme', 'Orthorhombic', 'C', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(317, 67, 'D2h^21', '-C 2b 2b', 'C 2/m 2/m 2/e', 'Cmme', 'Orthorhombic', 'C', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(318, 67, 'D2h^21', '-A 2c 2c', 'A 2/e 2/m 2/m', 'Aemm', 'Orthorhombic', 'A', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(319, 67, 'D2h^21', '-A 2 2c', 'A 2/e 2/m 2/m', 'Aemm', 'Orthorhombic', 'A', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(320, 67, 'D2h^21', '-B 2 2c', 'B 2/m 2/e 2/m', 'Bmem', 'Orthorhombic', 'B', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(321, 67, 'D2h^21', '-B 2c 2', 'B 2/m 2/e 2/m', 'Bmem', 'Orthorhombic', 'B', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(322, 68, 'D2h^22', 'C 2 2 -1bc', 'C 2/c 2/c 2/e', 'Ccce', 'Orthorhombic', 'C', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(323, 68, 'D2h^22', '-C 2b 2bc', 'C 2/c 2/c 2/e', 'Ccce', 'Orthorhombic', 'C', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(324, 68, 'D2h^22', 'C 2 2 -1bc', 'C 2/c 2/c 2/e', 'Ccce', 'Orthorhombic', 'C', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(325, 68, 'D2h^22', '-C 2b 2c', 'C 2/c 2/c 2/e', 'Ccce', 'Orthorhombic', 'C', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(326, 68, 'D2h^22', 'A 2 2 -1ac', 'A 2/e 2/a 2/a', 'Aeaa', 'Orthorhombic', 'A', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(327, 68, 'D2h^22', '-A 2a 2c', 'A 2/e 2/a 2/a', 'Aeaa', 'Orthorhombic', 'A', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(328, 68, 'D2h^22', 'A 2 2 -1ac', 'A 2/e 2/a 2/a', 'Aeaa', 'Orthorhombic', 'A', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(329, 68, 'D2h^22', '-A 2ac 2c', 'A 2/e 2/a 2/a', 'Aeaa', 'Orthorhombic', 'A', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(330, 68, 'D2h^22', 'B 2 2 -1bc', 'B 2/b 2/e 2/b', 'Bbeb', 'Orthorhombic', 'B', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(331, 68, 'D2h^22', '-B 2bc 2b', 'B 2/b 2/e 2/b', 'Bbcb', 'Orthorhombic', 'B', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(332, 68, 'D2h^22', 'B 2 2 -1bc', 'B 2/b 2/e 2/b', 'Bbeb', 'Orthorhombic', 'B', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(333, 68, 'D2h^22', '-B 2b 2bc', 'B 2/b 2/e 2/b', 'Bbeb', 'Orthorhombic', 'B', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(334, 69, 'D2h^23', '-F 2 2', 'F 2/m 2/m 2/m', 'Fmmm', 'Orthorhombic', 'F', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(335, 70, 'D2h^24', 'F 2 2 -1d', 'F 2/d 2/d 2/d', 'Fddd', 'Orthorhombic', 'F', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(336, 70, 'D2h^24', '-F 2uv 2vw', 'F 2/d 2/d 2/d', 'Fddd', 'Orthorhombic', 'F', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(337, 71, 'D2h^25', '-I 2 2', 'I 2/m 2/m 2/m', 'Immm', 'Orthorhombic', 'I', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(338, 72, 'D2h^26', '-I 2 2c', 'I 2/b 2/a 2/m', 'Ibam', 'Orthorhombic', 'I', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(339, 72, 'D2h^26', '-I 2a 2', 'I 2/m 2/c 2/b', 'Imcb', 'Orthorhombic', 'I', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(340, 72, 'D2h^26', '-I 2b 2b', 'I 2/c 2/m 2/a', 'Icma', 'Orthorhombic', 'I', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(341, 73, 'D2h^27', '-I 2b 2c', 'I 2/b 2/c 2/a', 'Ibca', 'Orthorhombic', 'I', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(342, 73, 'D2h^27', '-I 2a 2b', 'I 2/c 2/a 2/b', 'Icab', 'Orthorhombic', 'I', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(343, 74, 'D2h^28', '-I 2b 2', 'I 2/m 2/m 2/a', 'Imma', 'Orthorhombic', 'I', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(344, 74, 'D2h^28', '-I 2a 2a', 'I 2/m 2/m 2/b', 'Immb', 'Orthorhombic', 'I', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(345, 74, 'D2h^28', '-I 2c 2c', 'I 2/b 2/m 2/m', 'Ibmm', 'Orthorhombic', 'I', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(346, 74, 'D2h^28', '-I 2 2b', 'I 2/c 2/m 2/m', 'Icmm', 'Orthorhombic', 'I', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(347, 74, 'D2h^28', '-I 2 2a', 'I 2/m 2/c 2/m', 'Imcm', 'Orthorhombic', 'I', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(348, 74, 'D2h^28', '-I 2c 2', 'I 2/m 2/a 2/m', 'Imam', 'Orthorhombic', 'I', 'mmm', 'mmm', 8, 'D2h', True),
   SpacegroupInfo(349, 75, 'C4^1', 'P 4', 'P 4', 'P4', 'Tetragonal', 'P', '4', '4/m', 9, 'C4', False),
   SpacegroupInfo(350, 76, 'C4^2', 'P 4w', 'P 4_1', 'P4_1', 'Tetragonal', 'P', '4', '4/m', 9, 'C4', False),
   SpacegroupInfo(351, 77, 'C4^3', 'P 4c', 'P 4_2', 'P4_2', 'Tetragonal', 'P', '4', '4/m', 9, 'C4', False),
   SpacegroupInfo(352, 78, 'C4^4', 'P 4cw', 'P 4_3', 'P4_3', 'Tetragonal', 'P', '4', '4/m', 9, 'C4', False),
   SpacegroupInfo(353, 79, 'C4^5', 'I 4', 'I 4', 'I4', 'Tetragonal', 'I', '4', '4/m', 9, 'C4', False),
   SpacegroupInfo(354, 80, 'C4^6', 'I 4bw', 'I 4_1', 'I4_1', 'Tetragonal', 'I', '4', '4/m', 9, 'C4', False),
   SpacegroupInfo(355, 81, 'S4^1', 'P -4', 'P -4', 'P-4', 'Tetragonal', 'P', '-4', '4/m', 10, 'S4', False),
   SpacegroupInfo(356, 82, 'S4^2', 'I -4', 'I -4', 'I-4', 'Tetragonal', 'I', '-4', '4/m', 10, 'S4', False),
   SpacegroupInfo(357, 83, 'C4h^1', '-P 4', 'P 4/m', 'P4/m', 'Tetragonal', 'P', '4/m', '4/m', 11, 'C4h', True),
   SpacegroupInfo(358, 84, 'C4h^2', '-P 4c', 'P 4_2/m', 'P4_2/m', 'Tetragonal', 'P', '4/m', '4/m', 11, 'C4h', True),
   SpacegroupInfo(359, 85, 'C4h^3', 'P 4ab -1ab', 'P 4/n', 'P4/n', 'Tetragonal', 'P', '4/m', '4/m', 11, 'C4h', True),
   SpacegroupInfo(360, 85, 'C4h^3', '-P 4a', 'P 4/n', 'P4/n', 'Tetragonal', 'P', '4/m', '4/m', 11, 'C4h', True),
   SpacegroupInfo(361, 86, 'C4h^4', 'P 4n -1n', 'P 4_2/n', 'P4_2/n', 'Tetragonal', 'P', '4/m', '4/m', 11, 'C4h', True),
   SpacegroupInfo(362, 86, 'C4h^4', '-P 4bc', 'P 4_2/n', 'P4_2/n', 'Tetragonal', 'P', '4/m', '4/m', 11, 'C4h', True),
   SpacegroupInfo(363, 87, 'C4h^5', '-I 4', 'I 4/m', 'I4/m', 'Tetragonal', 'I', '4/m', '4/m', 11, 'C4h', True),
   SpacegroupInfo(364, 88, 'C4h^6', 'I 4bw -1bw', 'I 4_1/a', 'I4_1/a', 'Tetragonal', 'I', '4/m', '4/m', 11, 'C4h', True),
   SpacegroupInfo(365, 88, 'C4h^6', '-I 4ad', 'I 4_1/a', 'I4_1/a', 'Tetragonal', 'I', '4/m', '4/m', 11, 'C4h', True),
   SpacegroupInfo(366, 89, 'D4^1', 'P 4 2', 'P 4 2 2', 'P422', 'Tetragonal', 'P', '422', '4/mmm', 12, 'D4', False),
   SpacegroupInfo(367, 90, 'D4^2', 'P 4ab 2ab', 'P 4 2_1 2', 'P42_12', 'Tetragonal', 'P', '422', '4/mmm', 12, 'D4', False),
   SpacegroupInfo(368, 91, 'D4^3', 'P 4w 2c', 'P 4_1 2 2', 'P4_122', 'Tetragonal', 'P', '422', '4/mmm', 12, 'D4', False),
   SpacegroupInfo(369, 92, 'D4^4', 'P 4abw 2nw', 'P 4_1 2_1 2', 'P4_12_12', 'Tetragonal', 'P', '422', '4/mmm', 12, 'D4', False),
   SpacegroupInfo(370, 93, 'D4^5', 'P 4c 2', 'P 4_2 2 2', 'P4_222', 'Tetragonal', 'P', '422', '4/mmm', 12, 'D4', False),
   SpacegroupInfo(371, 94, 'D4^6', 'P 4n 2n', 'P 4_2 2_1 2', 'P4_22_12', 'Tetragonal', 'P', '422', '4/mmm', 12, 'D4', False),
   SpacegroupInfo(372, 95, 'D4^7', 'P 4cw 2c', 'P 4_3 2 2', 'P4_322', 'Tetragonal', 'P', '422', '4/mmm', 12, 'D4', False),
   SpacegroupInfo(373, 96, 'D4^8', 'P 4nw 2abw', 'P 4_3 2_1 2', 'P4_32_12', 'Tetragonal', 'P', '422', '4/mmm', 12, 'D4', False),
   SpacegroupInfo(374, 97, 'D4^9', 'I 4 2', 'I 4 2 2', 'I422', 'Tetragonal', 'I', '422', '4/mmm', 12, 'D4', False),
   SpacegroupInfo(375, 98, 'D4^10', 'I 4bw 2bw', 'I 4_1 2 2', 'I4_122', 'Tetragonal', 'I', '422', '4/mmm', 12, 'D4', False),
   SpacegroupInfo(376, 99, 'C4v^1', 'P 4 -2', 'P 4 m m', 'P4mm', 'Tetragonal', 'P', '4mm', '4/mmm', 13, 'C4v', False),
   SpacegroupInfo(377, 100, 'C4v^2', 'P 4 -2ab', 'P 4 b m', 'P4bm', 'Tetragonal', 'P', '4mm', '4/mmm', 13, 'C4v', False),
   SpacegroupInfo(378, 101, 'C4v^3', 'P 4c -2c', 'P 4_2 c m', 'P4_2cm', 'Tetragonal', 'P', '4mm', '4/mmm', 13, 'C4v', False),
   SpacegroupInfo(379, 102, 'C4v^4', 'P 4n -2n', 'P 4_2 n m', 'P4_2nm', 'Tetragonal', 'P', '4mm', '4/mmm', 13, 'C4v', False),
   SpacegroupInfo(380, 103, 'C4v^5', 'P 4 -2c', 'P 4 c c', 'P4cc', 'Tetragonal', 'P', '4mm', '4/mmm', 13, 'C4v', False),
   SpacegroupInfo(381, 104, 'C4v^6', 'P 4 -2n', 'P 4 n c', 'P4nc', 'Tetragonal', 'P', '4mm', '4/mmm', 13, 'C4v', False),
   SpacegroupInfo(382, 105, 'C4v^7', 'P 4c -2', 'P 4_2 m c', 'P4_2mc', 'Tetragonal', 'P', '4mm', '4/mmm', 13, 'C4v', False),
   SpacegroupInfo(383, 106, 'C4v^8', 'P 4c -2ab', 'P 4_2 b c', 'P4_2bc', 'Tetragonal', 'P', '4mm', '4/mmm', 13, 'C4v', False),
   SpacegroupInfo(384, 107, 'C4v^9', 'I 4 -2', 'I 4 m m', 'I4mm', 'Tetragonal', 'I', '4mm', '4/mmm', 13, 'C4v', False),
   SpacegroupInfo(385, 108, 'C4v^10', 'I 4 -2c', 'I 4 c m', 'I4cm', 'Tetragonal', 'I', '4mm', '4/mmm', 13, 'C4v', False),
   SpacegroupInfo(386, 109, 'C4v^11', 'I 4bw -2', 'I 4_1 m d', 'I4_1md', 'Tetragonal', 'I', '4mm', '4/mmm', 13, 'C4v', False),
   SpacegroupInfo(387, 110, 'C4v^12', 'I 4bw -2c', 'I 4_1 c d', 'I4_1cd', 'Tetragonal', 'I', '4mm', '4/mmm', 13, 'C4v', False),
   SpacegroupInfo(388, 111, 'D2d^1', 'P -4 2', 'P -4 2 m', 'P-42m', 'Tetragonal', 'P', '-42m', '4/mmm', 14, 'D2d', False),
   SpacegroupInfo(389, 112, 'D2d^2', 'P -4 2c', 'P -4 2 c', 'P-42c', 'Tetragonal', 'P', '-42m', '4/mmm', 14, 'D2d', False),
   SpacegroupInfo(390, 113, 'D2d^3', 'P -4 2ab', 'P -4 2_1 m', 'P-42_1m', 'Tetragonal', 'P', '-42m', '4/mmm', 14, 'D2d', False),
   SpacegroupInfo(391, 114, 'D2d^4', 'P -4 2n', 'P -4 2_1 c', 'P-42_1c', 'Tetragonal', 'P', '-42m', '4/mmm', 14, 'D2d', False),
   SpacegroupInfo(392, 115, 'D2d^5', 'P -4 -2', 'P -4 m 2', 'P-4m2', 'Tetragonal', 'P', '-42m', '4/mmm', 14, 'D2d', False),
   SpacegroupInfo(393, 116, 'D2d^6', 'P -4 -2c', 'P -4 c 2', 'P-4c2', 'Tetragonal', 'P', '-42m', '4/mmm', 14, 'D2d', False),
   SpacegroupInfo(394, 117, 'D2d^7', 'P -4 -2ab', 'P -4 b 2', 'P-4b2', 'Tetragonal', 'P', '-42m', '4/mmm', 14, 'D2d', False),
   SpacegroupInfo(395, 118, 'D2d^8', 'P -4 -2n', 'P -4 n 2', 'P-4n2', 'Tetragonal', 'P', '-42m', '4/mmm', 14, 'D2d', False),
   SpacegroupInfo(396, 119, 'D2d^9', 'I -4 -2', 'I -4 m 2', 'I-4m2', 'Tetragonal', 'I', '-42m', '4/mmm', 14, 'D2d', False),
   SpacegroupInfo(397, 120, 'D2d^10', 'I -4 -2c', 'I -4 c 2', 'I-4c2', 'Tetragonal', 'I', '-42m', '4/mmm', 14, 'D2d', False),
   SpacegroupInfo(398, 121, 'D2d^11', 'I -4 2', 'I -4 2 m', 'I-42m', 'Tetragonal', 'I', '-42m', '4/mmm', 14, 'D2d', False),
   SpacegroupInfo(399, 122, 'D2d^12', 'I -4 2bw', 'I -4 2 d', 'I-42d', 'Tetragonal', 'I', '-42m', '4/mmm', 14, 'D2d', False),
   SpacegroupInfo(400, 123, 'D4h^1', '-P 4 2', 'P 4/m 2/m 2/m', 'P4/mmm', 'Tetragonal', 'P', '4/mmm', '4/mmm', 15, 'D4h', True),
   SpacegroupInfo(401, 124, 'D4h^2', '-P 4 2c', 'P 4/m 2/c 2/c', 'P4/mcc', 'Tetragonal', 'P', '4/mmm', '4/mmm', 15, 'D4h', True),
   SpacegroupInfo(402, 125, 'D4h^3', 'P 4 2 -1ab', 'P 4/n 2/b 2/m', 'P4/nbm', 'Tetragonal', 'P', '4/mmm', '4/mmm', 15, 'D4h', True),
   SpacegroupInfo(403, 125, 'D4h^3', '-P 4a 2b', 'P 4/n 2/b 2/m', 'P4/nbm', 'Tetragonal', 'P', '4/mmm', '4/mmm', 15, 'D4h', True),
   SpacegroupInfo(404, 126, 'D4h^4', 'P 4 2 -1n', 'P 4/n 2/n 2/c', 'P4/nnc', 'Tetragonal', 'P', '4/mmm', '4/mmm', 15, 'D4h', True),
   SpacegroupInfo(405, 126, 'D4h^4', '-P 4a 2bc', 'P 4/n 2/n 2/c', 'P4/nnc', 'Tetragonal', 'P', '4/mmm', '4/mmm', 15, 'D4h', True),
   SpacegroupInfo(406, 127, 'D4h^5', '-P 4 2ab', 'P 4/m 2_1/b m', 'P4/mbm', 'Tetragonal', 'P', '4/mmm', '4/mmm', 15, 'D4h', True),
   SpacegroupInfo(407, 128, 'D4h^6', '-P 4 2n', 'P 4/m 2_1/n c', 'P4/mnc', 'Tetragonal', 'P', '4/mmm', '4/mmm', 15, 'D4h', True),
   SpacegroupInfo(408, 129, 'D4h^7', 'P 4ab 2ab -1ab', 'P 4/n 2_1/m m', 'P4/nmm', 'Tetragonal', 'P', '4/mmm', '4/mmm', 15, 'D4h', True),
   SpacegroupInfo(409, 129, 'D4h^7', '-P 4a 2a', 'P 4/n 2_1/m m', 'P4/nmm', 'Tetragonal', 'P', '4/mmm', '4/mmm', 15, 'D4h', True),
   SpacegroupInfo(410, 130, 'D4h^8', 'P 4ab 2n -1ab', 'P 4/n 2_1/c c', 'P4/ncc', 'Tetragonal', 'P', '4/mmm', '4/mmm', 15, 'D4h', True),
   SpacegroupInfo(411, 130, 'D4h^8', '-P 4a 2ac', 'P 4/n 2_1/c c', 'P4/ncc', 'Tetragonal', 'P', '4/mmm', '4/mmm', 15, 'D4h', True),
   SpacegroupInfo(412, 131, 'D4h^9', '-P 4c 2', 'P 4_2/m 2/m 2/c', 'P4_2/mmc', 'Tetragonal', 'P', '4/mmm', '4/mmm', 15, 'D4h', True),
   SpacegroupInfo(413, 132, 'D4h^10', '-P 4c 2c', 'P 4_2/m 2/c 2/m', 'P4_2/mcm', 'Tetragonal', 'P', '4/mmm', '4/mmm', 15, 'D4h', True),
   SpacegroupInfo(414, 133, 'D4h^11', 'P 4n 2c -1n', 'P 4_2/n 2/b 2/c', 'P4_2/nbc', 'Tetragonal', 'P', '4/mmm', '4/mmm', 15, 'D4h', True),
   SpacegroupInfo(415, 133, 'D4h^11', '-P 4ac 2b', 'P 4_2/n 2/b 2/c', 'P4_2/nbc', 'Tetragonal', 'P', '4/mmm', '4/mmm', 15, 'D4h', True),
   SpacegroupInfo(416, 134, 'D4h^12', 'P 4n 2 -1n', 'P 4_2/n 2/n 2/m', 'P4_2/nnm', 'Tetragonal', 'P', '4/mmm', '4/mmm', 15, 'D4h', True),
   SpacegroupInfo(417, 134, 'D4h^12', '-P 4ac 2bc', 'P 4_2/n 2/n 2/m', 'P4_2/nnm', 'Tetragonal', 'P', '4/mmm', '4/mmm', 15, 'D4h', True),
   SpacegroupInfo(418, 135, 'D4h^13', '-P 4c 2ab', 'P 4_2/m 2_1/b 2/c', 'P4_2/mbc', 'Tetragonal', 'P', '4/mmm', '4/mmm', 15, 'D4h', True),
   SpacegroupInfo(419, 136, 'D4h^14', '-P 4n 2n', 'P 4_2/m 2_1/n 2/m', 'P4_2/mnm', 'Tetragonal', 'P', '4/mmm', '4/mmm', 15, 'D4h', True),
   SpacegroupInfo(420, 137, 'D4h^15', 'P 4n 2n -1n', 'P 4_2/n 2_1/m 2/c', 'P4_2/nmc', 'Tetragonal', 'P', '4/mmm', '4/mmm', 15, 'D4h', True),
   SpacegroupInfo(421, 137, 'D4h^15', '-P 4ac 2a', 'P 4_2/n 2_1/m 2/c', 'P4_2/nmc', 'Tetragonal', 'P', '4/mmm', '4/mmm', 15, 'D4h', True),
   SpacegroupInfo(422, 138, 'D4h^16', 'P 4n 2ab -1n', 'P 4_2/n 2_1/c 2/m', 'P4_2/ncm', 'Tetragonal', 'P', '4/mmm', '4/mmm', 15, 'D4h', True),
   SpacegroupInfo(423, 138, 'D4h^16', '-P 4ac 2ac', 'P 4_2/n 2_1/c 2/m', 'P4_2/ncm', 'Tetragonal', 'P', '4/mmm', '4/mmm', 15, 'D4h', True),
   SpacegroupInfo(424, 139, 'D4h^17', '-I 4 2', 'I 4/m 2/m 2/m', 'I4/mmm', 'Tetragonal', 'I', '4/mmm', '4/mmm', 15, 'D4h', True),
   SpacegroupInfo(425, 140, 'D4h^18', '-I 4 2c', 'I 4/m 2/c 2/m', 'I4/mcm', 'Tetragonal', 'I', '4/mmm', '4/mmm', 15, 'D4h', True),
   SpacegroupInfo(426, 141, 'D4h^19', 'I 4bw 2bw -1bw', 'I 4_1/a 2/m 2/d', 'I4_1/amd', 'Tetragonal', 'I', '4/mmm', '4/mmm', 15, 'D4h', True),
   SpacegroupInfo(427, 141, 'D4h^19', '-I 4bd 2', 'I 4_1/a 2/m 2/d', 'I4_1/amd', 'Tetragonal', 'I', '4/mmm', '4/mmm', 15, 'D4h', True),
   SpacegroupInfo(428, 142, 'D4h^20', 'I 4bw 2aw -1bw', 'I 4_1/a 2/c 2/d', 'I4_1/acd', 'Tetragonal', 'I', '4/mmm', '4/mmm', 15, 'D4h', True),
   SpacegroupInfo(429, 142, 'D4h^20', '-I 4bd 2c', 'I 4_1/a 2/c 2/d', 'I4_1/acd', 'Tetragonal', 'I', '4/mmm', '4/mmm', 15, 'D4h', True),
   SpacegroupInfo(430, 143, 'C3^1', 'P 3', 'P 3', 'P3', 'Trigonal', 'P', '3', '-3', 16, 'C3', False),
   SpacegroupInfo(431, 144, 'C3^2', 'P 31', 'P 3_1', 'P3_1', 'Trigonal', 'P', '3', '-3', 16, 'C3', False),
   SpacegroupInfo(432, 145, 'C3^3', 'P 32', 'P 3_2', 'P3_2', 'Trigonal', 'P', '3', '-3', 16, 'C3', False),
   SpacegroupInfo(433, 146, 'C3^4', 'R 3', 'R 3', 'R3', 'Trigonal', 'R', '3', '-3', 16, 'C3', False),
   SpacegroupInfo(434, 146, 'C3^4', 'P 3*', 'R 3', 'R3', 'Trigonal', 'R', '3', '-3', 16, 'C3', False),
   SpacegroupInfo(435, 147, 'C3i^1', '-P 3', 'P -3', 'P-3', 'Trigonal', 'P', '-3', '-3', 17, 'C3i', True),
   SpacegroupInfo(436, 148, 'C3i^2', '-R 3', 'R -3', 'R-3', 'Trigonal', 'R', '-3', '-3', 17, 'C3i', True),
   SpacegroupInfo(437, 148, 'C3i^2', '-P 3*', 'R -3', 'R-3', 'Trigonal', 'R', '-3', '-3', 17, 'C3i', True),
   SpacegroupInfo(438, 149, 'D3^1', 'P 3 2', 'P 3 1 2', 'P312', 'Trigonal', 'P', '32', '-3m', 18, 'D3', False),
   SpacegroupInfo(439, 150, 'D3^2', 'P 3 2=', 'P 3 2 1', 'P321', 'Trigonal', 'P', '32', '-3m', 18, 'D3', False),
   SpacegroupInfo(440, 151, 'D3^3', 'P 31 2c (0 0 1)', 'P 3_1 1 2', 'P3_112', 'Trigonal', 'P', '32', '-3m', 18, 'D3', False),
   SpacegroupInfo(441, 152, 'D3^4', 'P 31 2=', 'P 3_1 2 1', 'P3_121', 'Trigonal', 'P', '32', '-3m', 18, 'D3', False),
   SpacegroupInfo(442, 153, 'D3^5', 'P 32 2c (0 0 -1)', 'P 3_2 1 2', 'P3_212', 'Trigonal', 'P', '32', '-3m', 18, 'D3', False),
   SpacegroupInfo(443, 154, 'D3^6', 'P 32 2=', 'P 3_2 2 1', 'P3_221', 'Trigonal', 'P', '32', '-3m', 18, 'D3', False),
   SpacegroupInfo(444, 155, 'D3^7', 'R 3 2=', 'R 3 2', 'R32', 'Trigonal', 'R', '32', '-3m', 18, 'D3', False),
   SpacegroupInfo(445, 155, 'D3^7', 'P 3* 2', 'R 3 2', 'R32', 'Trigonal', 'R', '32', '-3m', 18, 'D3', False),
   SpacegroupInfo(446, 156, 'C3v^1', 'P 3 -2=', 'P 3 m 1', 'P3m1', 'Trigonal', 'P', '3m', '-3m', 19, 'C3v', False),
   SpacegroupInfo(447, 157, 'C3v^2', 'P 3 -2', 'P 3 1 m', 'P31m', 'Trigonal', 'P', '3m', '-3m', 19, 'C3v', False),
   SpacegroupInfo(448, 158, 'C3v^3', 'P 3 -2=c', 'P 3 c 1', 'P3c1', 'Trigonal', 'P', '3m', '-3m', 19, 'C3v', False),
   SpacegroupInfo(449, 159, 'C3v^4', 'P 3 -2c', 'P 3 1 c', 'P31c', 'Trigonal', 'P', '3m', '-3m', 19, 'C3v', False),
   SpacegroupInfo(450, 160, 'C3v^5', 'R 3 -2=', 'R 3 m', 'R3m', 'Trigonal', 'R', '3m', '-3m', 19, 'C3v', False),
   SpacegroupInfo(451, 160, 'C3v^5', 'P 3* -2', 'R 3 m', 'R3m', 'Trigonal', 'R', '3m', '-3m', 19, 'C3v', False),
   SpacegroupInfo(452, 161, 'C3v^6', 'R 3 -2=c', 'R 3 c', 'R3c', 'Trigonal', 'R', '3m', '-3m', 19, 'C3v', False),
   SpacegroupInfo(453, 161, 'C3v^6', 'P 3* -2n', 'R 3 c', 'R3c', 'Trigonal', 'R', '3m', '-3m', 19, 'C3v', False),
   SpacegroupInfo(454, 162, 'D3d^1', '-P 3 2', 'P -3 1 2/m', 'P-31m', 'Trigonal', 'P', '-3m', '-3m', 20, 'D3d', True),
   SpacegroupInfo(455, 163, 'D3d^2', '-P 3 2c', 'P -3 1 2/c', 'P-31c', 'Trigonal', 'P', '-3m', '-3m', 20, 'D3d', True),
   SpacegroupInfo(456, 164, 'D3d^3', '-P 3 2=', 'P -3 2/m 1', 'P-3m1', 'Trigonal', 'P', '-3m', '-3m', 20, 'D3d', True),
   SpacegroupInfo(457, 165, 'D3d^4', '-P 3 2=c', 'P -3 2/c 1', 'P-3c1', 'Trigonal', 'P', '-3m', '-3m', 20, 'D3d', True),
   SpacegroupInfo(458, 166, 'D3d^5', '-R 3 2=', 'R -3 2/m', 'R-3m', 'Trigonal', 'R', '-3m', '-3m', 20, 'D3d', True),
   SpacegroupInfo(459, 166, 'D3d^5', '-P 3* 2', 'R -3 2/m', 'R-3m', 'Trigonal', 'R', '-3m', '-3m', 20, 'D3d', True),
   SpacegroupInfo(460, 167, 'D3d^6', '-R 3 2=c', 'R -3 2/c', 'R-3c', 'Trigonal', 'R', '-3m', '-3m', 20, 'D3d', True),
   SpacegroupInfo(461, 167, 'D3d^6', '-P 3* 2n', 'R -3 2/c', 'R-3c', 'Trigonal', 'R', '-3m', '-3m', 20, 'D3d', True),
   SpacegroupInfo(462, 168, 'C6^1', 'P 6', 'P 6', 'P6', 'Hexagonal', 'P', '6', '6/m', 21, 'C6', False),
   SpacegroupInfo(463, 169, 'C6^2', 'P 61', 'P 6_1', 'P6_1', 'Hexagonal', 'P', '6', '6/m', 21, 'C6', False),
   SpacegroupInfo(464, 170, 'C6^3', 'P 65', 'P 6_5', 'P6_5', 'Hexagonal', 'P', '6', '6/m', 21, 'C6', False),
   SpacegroupInfo(465, 171, 'C6^4', 'P 62', 'P 6_2', 'P6_2', 'Hexagonal', 'P', '6', '6/m', 21, 'C6', False),
   SpacegroupInfo(466, 172, 'C6^5', 'P 64', 'P 6_4', 'P6_4', 'Hexagonal', 'P', '6', '6/m', 21, 'C6', False),
   SpacegroupInfo(467, 173, 'C6^6', 'P 6c', 'P 6_3', 'P6_3', 'Hexagonal', 'P', '6', '6/m', 21, 'C6', False),
   SpacegroupInfo(468, 174, 'C3h^1', 'P -6', 'P -6', 'P-6', 'Hexagonal', 'P', '-6', '6/m', 22, 'C3h', False),
   SpacegroupInfo(469, 175, 'C6h^1', '-P 6', 'P 6/m', 'P6/m', 'Hexagonal', 'P', '6/m', '6/m', 23, 'C6h', True),
   SpacegroupInfo(470, 176, 'C6h^2', '-P 6c', 'P 6_3/m', 'P6_3/m', 'Hexagonal', 'P', '6/m', '6/m', 23, 'C6h', True),
   SpacegroupInfo(471, 177, 'D6^1', 'P 6 2', 'P 6 2 2', 'P622', 'Hexagonal', 'P', '622', '6/mmm', 24, 'D6', False),
   SpacegroupInfo(472, 178, 'D6^2', 'P 61 2 (0 0 -1)', 'P 6_1 2 2', 'P6_122', 'Hexagonal', 'P', '622', '6/mmm', 24, 'D6', False),
   SpacegroupInfo(473, 179, 'D6^3', 'P 65 2 (0 0 1)', 'P 6_5 2 2', 'P6_522', 'Hexagonal', 'P', '622', '6/mmm', 24, 'D6', False),
   SpacegroupInfo(474, 180, 'D6^4', 'P 62 2c (0 0 1)', 'P 6_2 2 2', 'P6_222', 'Hexagonal', 'P', '622', '6/mmm', 24, 'D6', False),
   SpacegroupInfo(475, 181, 'D6^5', 'P 64 2c (0 0 -1)', 'P 6_4 2 2', 'P6_422', 'Hexagonal', 'P', '622', '6/mmm', 24, 'D6', False),
   SpacegroupInfo(476, 182, 'D6^6', 'P 6c 2c', 'P 6_3 2 2', 'P6_322', 'Hexagonal', 'P', '622', '6/mmm', 24, 'D6', False),
   SpacegroupInfo(477, 183, 'C6v^1', 'P 6 -2', 'P 6 m m', 'P6mm', 'Hexagonal', 'P', '6mm', '6/mmm', 25, 'C6v', False),
   SpacegroupInfo(478, 184, 'C6v^2', 'P 6 -2c', 'P 6 c c', 'P6cc', 'Hexagonal', 'P', '6mm', '6/mmm', 25, 'C6v', False),
   SpacegroupInfo(479, 185, 'C6v^3', 'P 6c -2', 'P 6_3 c m', 'P6_3cm', 'Hexagonal', 'P', '6mm', '6/mmm', 25, 'C6v', False),
   SpacegroupInfo(480, 186, 'C6v^4', 'P 6c -2c', 'P 6_3 m c', 'P6_3mc', 'Hexagonal', 'P', '6mm', '6/mmm', 25, 'C6v', False),
   SpacegroupInfo(481, 187, 'D3h^1', 'P -6 2', 'P -6 m 2', 'P-6m2', 'Hexagonal', 'P', '-6m2', '6/mmm', 26, 'D3h', False),
   SpacegroupInfo(482, 188, 'D3h^2', 'P -6c 2', 'P -6 c 2', 'P-6c2', 'Hexagonal', 'P', '-6m2', '6/mmm', 26, 'D3h', False),
   SpacegroupInfo(483, 189, 'D3h^3', 'P -6 -2', 'P -6 2 m', 'P-62m', 'Hexagonal', 'P', '-6m2', '6/mmm', 26, 'D3h', False),
   SpacegroupInfo(484, 190, 'D3h^4', 'P -6c -2c', 'P -6 2 c', 'P-62c', 'Hexagonal', 'P', '-6m2', '6/mmm', 26, 'D3h', False),
   SpacegroupInfo(485, 191, 'D6h^1', '-P 6 2', 'P 6/m 2/m 2/m', 'P6/mmm', 'Hexagonal', 'P', '6/mmm', '6/mmm', 27, 'D6h', True),
   SpacegroupInfo(486, 192, 'D6h^2', '-P 6 2c', 'P 6/m 2/c 2/c', 'P6/mcc', 'Hexagonal', 'P', '6/mmm', '6/mmm', 27, 'D6h', True),
   SpacegroupInfo(487, 193, 'D6h^3', '-P 6c 2', 'P 6_3/m 2/c 2/m', 'P6_3/mcm', 'Hexagonal', 'P', '6/mmm', '6/mmm', 27, 'D6h', True),
   SpacegroupInfo(488, 194, 'D6h^4', '-P 6c 2c', 'P 6_3/m 2/m 2/c', 'P6_3/mmc', 'Hexagonal', 'P', '6/mmm', '6/mmm', 27, 'D6h', True),
   SpacegroupInfo(489, 195, 'T^1', 'P 2 2 3', 'P 2 3', 'P23', 'Cubic', 'P', '23', 'm-3', 28, 'T', False),
   SpacegroupInfo(490, 196, 'T^2', 'F 2 2 3', 'F 2 3', 'F23', 'Cubic', 'F', '23', 'm-3', 28, 'T', False),
   SpacegroupInfo(491, 197, 'T^3', 'I 2 2 3', 'I 2 3', 'I23', 'Cubic', 'I', '23', 'm-3', 28, 'T', False),
   SpacegroupInfo(492, 198, 'T^4', 'P 2ac 2ab 3', 'P 2_1 3', 'P2_13', 'Cubic', 'P', '23', 'm-3', 28, 'T', False),
   SpacegroupInfo(493, 199, 'T^5', 'I 2b 2c 3', 'I 2_1 3', 'I2_13', 'Cubic', 'I', '23', 'm-3', 28, 'T', False),
   SpacegroupInfo(494, 200, 'Th^1', '-P 2 2 3', 'P 2/m -3', 'Pm-3', 'Cubic', 'P', 'm-3', 'm-3', 29, 'Th', True),
   SpacegroupInfo(495, 201, 'Th^2', 'P 2 2 3 -1n', 'P 2/n -3', 'Pn-3', 'Cubic', 'P', 'm-3', 'm-3', 29, 'Th', True),
   SpacegroupInfo(496, 201, 'Th^2', '-P 2ab 2bc 3', 'P 2/n -3', 'Pn-3', 'Cubic', 'P', 'm-3', 'm-3', 29, 'Th', True),
   SpacegroupInfo(497, 202, 'Th^3', '-F 2 2 3', 'F 2/m -3', 'Fm-3', 'Cubic', 'F', 'm-3', 'm-3', 29, 'Th', True),
   SpacegroupInfo(498, 203, 'Th^4', 'F 2 2 3 -1d', 'F 2/d -3', 'Fd-3', 'Cubic', 'F', 'm-3', 'm-3', 29, 'Th', True),
   SpacegroupInfo(499, 203, 'Th^4', '-F 2uv 2vw 3', 'F 2/d -3', 'Fd-3', 'Cubic', 'F', 'm-3', 'm-3', 29, 'Th', True),
   SpacegroupInfo(500, 204, 'Th^5', '-I 2 2 3', 'I 2/m -3', 'Im-3', 'Cubic', 'I', 'm-3', 'm-3', 29, 'Th', True),
   SpacegroupInfo(501, 205, 'Th^6', '-P 2ac 2ab 3', 'P 2_1/a -3', 'Pa-3', 'Cubic', 'P', 'm-3', 'm-3', 29, 'Th', True),
   SpacegroupInfo(502, 206, 'Th^7', '-I 2b 2c 3', 'I 2_1/a -3', 'Ia-3', 'Cubic', 'I', 'm-3', 'm-3', 29, 'Th', True),
   SpacegroupInfo(503, 207, 'O^1', 'P 4 2 3', 'P 4 3 2', 'P432', 'Cubic', 'P', '432', 'm-3m', 30, 'O', False),
   SpacegroupInfo(504, 208, 'O^2', 'P 4n 2 3', 'P 4_2 3 2', 'P4_232', 'Cubic', 'P', '432', 'm-3m', 30, 'O', False),
   SpacegroupInfo(505, 209, 'O^3', 'F 4 2 3', 'F 4 3 2', 'F432', 'Cubic', 'F', '432', 'm-3m', 30, 'O', False),
   SpacegroupInfo(506, 210, 'O^4', 'F 4d 2 3', 'F 4_1 3 2', 'F4_132', 'Cubic', 'F', '432', 'm-3m', 30, 'O', False),
   SpacegroupInfo(507, 211, 'O^5', 'I 4 2 3', 'I 4 3 2', 'I432', 'Cubic', 'I', '432', 'm-3m', 30, 'O', False),
   SpacegroupInfo(508, 212, 'O^6', 'P 4acd 2ab 3', 'P 4_3 3 2', 'P4_332', 'Cubic', 'P', '432', 'm-3m', 30, 'O', False),
   SpacegroupInfo(509, 213, 'O^7', 'P 4bd 2ab 3', 'P 4_1 3 2', 'P4_132', 'Cubic', 'P', '432', 'm-3m', 30, 'O', False),
   SpacegroupInfo(510, 214, 'O^8', 'I 4bd 2c 3', 'I 4_1 3 2', 'I4_132', 'Cubic', 'I', '432', 'm-3m', 30, 'O', False),
   SpacegroupInfo(511, 215, 'Td^1', 'P -4 2 3', 'P -4 3 m', 'P-43m', 'Cubic', 'P', '-43m', 'm-3m', 31, 'Td', False),
   SpacegroupInfo(512, 216, 'Td^2', 'F -4 2 3', 'F -4 3 m', 'F-43m', 'Cubic', 'F', '-43m', 'm-3m', 31, 'Td', False),
   SpacegroupInfo(513, 217, 'Td^3', 'I -4 2 3', 'I -4 3 m', 'I-43m', 'Cubic', 'I', '-43m', 'm-3m', 31, 'Td', False),
   SpacegroupInfo(514, 218, 'Td^4', 'P -4n 2 3', 'P -4 3 n', 'P-43n', 'Cubic', 'P', '-43m', 'm-3m', 31, 'Td', False),
   SpacegroupInfo(515, 219, 'Td^5', 'F -4c 2 3', 'F -4 3 c', 'F-43c', 'Cubic', 'F', '-43m', 'm-3m', 31, 'Td', False),
   SpacegroupInfo(516, 220, 'Td^6', 'I -4bd 2c 3', 'I -4 3 d', 'I-43d', 'Cubic', 'I', '-43m', 'm-3m', 31, 'Td', False),
   SpacegroupInfo(517, 221, 'Oh^1', '-P 4 2 3', 'P 4/m -3 2/m', 'Pm-3m', 'Cubic', 'P', 'm-3m', 'm-3m', 32, 'Oh', True),
   SpacegroupInfo(518, 222, 'Oh^2', 'P 4 2 3 -1n', 'P 4/n -3 2/n', 'Pn-3n', 'Cubic', 'P', 'm-3m', 'm-3m', 32, 'Oh', True),
   SpacegroupInfo(519, 222, 'Oh^2', '-P 4a 2bc 3', 'P 4/n -3 2/n', 'Pn-3n', 'Cubic', 'P', 'm-3m', 'm-3m', 32, 'Oh', True),
   SpacegroupInfo(520, 223, 'Oh^3', '-P 4n 2 3', 'P 4_2/m -3 2/n', 'Pm-3n', 'Cubic', 'P', 'm-3m', 'm-3m', 32, 'Oh', True),
   SpacegroupInfo(521, 224, 'Oh^4', 'P 4n 2 3 -1n', 'P 4_2/n -3 2/m', 'Pn-3m', 'Cubic', 'P', 'm-3m', 'm-3m', 32, 'Oh', True),
   SpacegroupInfo(522, 224, 'Oh^4', '-P 4bc 2bc 3', 'P 4_2/n -3 2/m', 'Pn-3m', 'Cubic', 'P', 'm-3m', 'm-3m', 32, 'Oh', True),
   SpacegroupInfo(523, 225, 'Oh^5', '-F 4 2 3', 'F 4/m -3 2/m', 'Fm-3m', 'Cubic', 'F', 'm-3m', 'm-3m', 32, 'Oh', True),
   SpacegroupInfo(524, 226, 'Oh^6', '-F 4c 2 3', 'F 4/m -3 2/c', 'Fm-3c', 'Cubic', 'F', 'm-3m', 'm-3m', 32, 'Oh', True),
   SpacegroupInfo(525, 227, 'Oh^7', 'F 4d 2 3 -1d', 'F 4_1/d -3 2/m', 'Fd-3m', 'Cubic', 'F', 'm-3m', 'm-3m', 32, 'Oh', True),
   SpacegroupInfo(526, 227, 'Oh^7', '-F 4vw 2vw 3', 'F 4_1/d -3 2/m', 'Fd-3m', 'Cubic', 'F', 'm-3m', 'm-3m', 32, 'Oh', True),
   SpacegroupInfo(527, 228, 'Oh^8', 'F 4d 2 3 -1cd', 'F 4_1/d -3 2/c', 'Fd-3c', 'Cubic', 'F', 'm-3m', 'm-3m', 32, 'Oh', True),
   SpacegroupInfo(528, 228, 'Oh^8', '-F 4cvw 2vw 3', 'F 4_1/d -3 2/c', 'Fd-3c', 'Cubic', 'F', 'm-3m', 'm-3m', 32, 'Oh', True),
   SpacegroupInfo(529, 229, 'Oh^9', '-I 4 2 3', 'I 4/m -3 2/m', 'Im-3m', 'Cubic', 'I', 'm-3m', 'm-3m', 32, 'Oh', True),
   SpacegroupInfo(530, 230, 'Oh^10', '-I 4bd 2c 3', 'I 4_1/a -3 2/d', 'Ia-3d', 'Cubic', 'I', 'm-3m', 'm-3m', 32, 'Oh', True)
]
