"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.crystor.symmetry
Author: CANVAS Core Development Team

File Capabilities & Architecture Overview:
==========================================
Unified algebraic symmetry operation and Wyckoff site domain model across
spatial dimensions:
- 0D Point Groups (1-32, Molecular/Cluster Schoenflies & Hermann-Mauguin)
- 1D Rod Groups (1-75, IUCr ITA Volume E 2010 standard)
- 2D Layer Groups (1-80, IUCr ITA Volume E 2010 standard)
- 3D Space Groups (1-230, IUCr ITA Volume A standard)

Decoupled from heavy external crystallographic packages via pure-Python
sandboxed evaluation. Consumes authoritative JSON metadata dynamically
injected by database patchers without internal hardcoded tables.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Set, Tuple, Union
import numpy as np


class SymmetryOp:
    """
    Dimension-independent symmetry operation operator.
    Evaluates affine formulas ('x, -y, z+1/2') or 4x4 homogeneous transformation matrices.
    """

    def __init__(self, raw_data: Union[str, List[Any], np.ndarray]) -> None:
        self.is_matrix = isinstance(raw_data, (list, np.ndarray))
        if self.is_matrix:
            self.matrix = np.array(raw_data, dtype=float, copy=True)
            if (self.matrix.shape != (4, 4) or not np.all(np.isfinite(self.matrix))
                    or not np.allclose(self.matrix[3,:3], [0, 0, 0])
                    or self.matrix[3,3] not in (0,1)):
                raise ValueError("Symmetry operation must be a finite 4x4 affine matrix.")
            # The point-group table includes projected fixed-site maps with
            # a zero bottom-right entry; only their affine first three rows act.
            self.matrix[3,3] = 1.
            self.expr_string = "4x4 Homogeneous Matrix"
            self.components = []
        else:
            self.expr_string = str(raw_data).strip()
            self.components = [comp.strip() for comp in self.expr_string.split(",")]
            if len(self.components) != 3:
                raise ValueError(f"Invalid symmetry operation: {self.expr_string!r}")
            self.matrix = np.eye(4)
            for i, expression in enumerate(self.components):
                expression = re.sub(r"(?<=\d)(?=[xyz]\b)", "*", expression)
                try:
                    self.matrix[i] = self._affine(ast.parse(expression, mode="eval").body)
                except (SyntaxError, ValueError, ZeroDivisionError) as exc:
                    raise ValueError(f"Invalid affine symmetry expression: {expression!r}") from exc
            if not np.all(np.isfinite(self.matrix)):
                raise ValueError("Non-finite symmetry operation.")

    @staticmethod
    def _affine(node):
        if isinstance(node, ast.Constant) and type(node.value) in (float, int):
            return np.array([0., 0., 0., float(node.value)])
        if isinstance(node, ast.Name) and node.id in ("x", "y", "z"):
            return np.eye(4)["xyz".index(node.id)]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            return SymmetryOp._affine(node.operand) * (-1 if isinstance(node.op, ast.USub) else 1)
        if isinstance(node, ast.BinOp):
            left, right = SymmetryOp._affine(node.left), SymmetryOp._affine(node.right)
            if isinstance(node.op, ast.Add): return left + right
            if isinstance(node.op, ast.Sub): return left - right
            if isinstance(node.op, ast.Mult):
                if not np.any(left[:3]): return left[3] * right
                if not np.any(right[:3]): return right[3] * left
            if isinstance(node.op, ast.Div) and not np.any(right[:3]) and right[3] != 0:
                return left / right[3]
        raise ValueError("Only linear affine expressions in x, y and z are allowed.")

    def apply(self, coord: np.ndarray) -> np.ndarray:
        """Evaluate a validated affine operation without arbitrary expression execution."""
        coord = np.asarray(coord, dtype=float)
        if coord.shape != (3,) or not np.all(np.isfinite(coord)):
            raise ValueError("Symmetry coordinates must be a finite vector of length three.")
        return self.matrix[:3, :3] @ coord + self.matrix[:3, 3]


class WyckoffSite:
    """
    Encapsulates a Wyckoff position entry (e.g., '1a', '2c', '4f') and its symmetry operations.
    Prioritizes 4x4 homogeneous matrices for exact orthogonal transformations while retaining
    algebraic coordinate expressions for continuous degree-of-freedom identification.
    """

    def __init__(self, tag: str, site_dict: Dict[str, Any]) -> None:
        self.tag = tag
        self.multiplicity = int(site_dict.get("multiplicity", 1))
        self.letter = str(site_dict.get("letter", ""))
        self.coordinate_strings: List[str] = site_dict.get("coordinates", [])

        # Prioritize 4x4 homogeneous transformation matrices if present
        if "homogeneous_matrices" in site_dict and site_dict["homogeneous_matrices"]:
            raw_ops = site_dict["homogeneous_matrices"]
        else:
            raw_ops = self.coordinate_strings

        self.operations: List[SymmetryOp] = [SymmetryOp(op) for op in raw_ops]
        if self.multiplicity < 1 or len(self.operations) != self.multiplicity:
            raise ValueError(f"Wyckoff site {tag} has inconsistent multiplicity and operations.")

    def scatter(self, seed_coord: np.ndarray) -> np.ndarray:
        """
        Scatters a candidate seed point into its full set of symmetry-equivalent coordinates.
        Preserves vector norms under orthogonal point group operations.
        """
        return np.array([op.apply(seed_coord) for op in self.operations], dtype=np.float64)

    def get_free_variables(self) -> Set[str]:
        """
        Detects which variables ('x', 'y', 'z') have unconstrained continuous degrees of freedom.
        """
        if not self.operations:
            return set()
        coefficients = self.operations[0].matrix[:3, :3]
        return {var for i, var in enumerate("xyz") if np.any(abs(coefficients[:,i]) > 1e-12)}


def _finite_point_group_name(sites):
    """Derive a Schoenflies label for the additional noncrystallographic groups."""
    if not sites:
        return "Unspecified"
    rotations = [op.matrix[:3,:3] for op in max(sites.values(),key=lambda site:site.multiplicity).operations]
    proper = [r for r in rotations if np.linalg.det(r) > 0]
    def order(r):
        angle = np.arccos(np.clip((np.trace(r)-1)/2,-1,1))
        return 1 if angle < 1e-7 else int(round(2*np.pi/angle))
    main = max(proper,key=order)
    n = order(main)
    count = len(proper)
    if count == 60:
        return 'Ih' if len(rotations)>count else 'I'
    if count == 24 and n == 4:
        return 'Oh' if len(rotations)>count else 'O'
    if count == 12 and n == 3:
        return 'T' if len(rotations)==count else ('Th' if any(np.allclose(r,-np.eye(3),atol=1e-6) for r in rotations) else 'Td')
    if n == 1:
        return 'C1' if len(rotations)==1 else ('Ci' if any(np.allclose(r,-np.eye(3),atol=1e-6) for r in rotations) else 'Cs')
    _,_,vt = np.linalg.svd(main-np.eye(3))
    axis = vt[-1]
    horizontal = np.eye(3)-2*np.outer(axis,axis)
    has_horizontal = any(np.allclose(r,horizontal,atol=1e-6) for r in rotations)
    dihedral = count == 2*n
    stem = f'D{n}' if dihedral else f'C{n}'
    if len(rotations)==count:
        return stem
    if has_horizontal:
        return stem+'h'
    if dihedral:
        return stem+'d'
    if all(np.allclose(r@axis,axis,atol=1e-6) for r in rotations):
        return stem+'v'
    return f'S{2*n}'


class SymmetryGroup:
    """
    Unified symmetry group entity across dimensions (0D, 1D, 2D, 3D).
    Directly extracts standard Hermann-Mauguin, Schoenflies, and structural
    classifications from database JSON assets without internal hardcoding.
    """

    def __init__(self, dimension: str, number: int, group_dict: Dict[str, Any]) -> None:
        self.dimension = dimension.upper()
        self.number = int(number)
        self.asymmetric_bounds = group_dict.get("asymmetric_unit_bounds", {})

        # Standard crystallographic and molecular symmetry tags
        self.hermann_mauguin: str = str(group_dict.get("hermann_mauguin", f"{self.dimension}-{number}"))
        self.schoenflies: str = str(group_dict.get("schoenflies", ""))

        # Dimension-specific morphological classifications
        if self.dimension == "0D":
            self.symmetry_type: str = str(group_dict.get("symmetry_type", "Molecular"))
            self.crystal_system: Optional[str] = None
            self.mesh_system: Optional[str] = None
        elif self.dimension == "2D":
            self.symmetry_type: str = "Layer"
            self.crystal_system: Optional[str] = group_dict.get("crystal_system")
            self.mesh_system: Optional[str] = group_dict.get("mesh_system")
        else:
            self.symmetry_type: str = "Periodic"
            self.crystal_system: Optional[str] = group_dict.get("crystal_system")
            self.mesh_system: Optional[str] = None

        raw_sites = group_dict.get("wyckoff_positions", {})
        self.sites: Dict[str, WyckoffSite] = {
            tag: WyckoffSite(tag, data) for tag, data in raw_sites.items()
        }
        if self.dimension == '0D' and not self.schoenflies:
            self.schoenflies = _finite_point_group_name(self.sites)

    def get_site(self, tag: str) -> WyckoffSite:
        """Retrieves Wyckoff site by tag."""
        if tag not in self.sites:
            raise KeyError(
                f"[Symmetry] Wyckoff tag '{tag}' not found in {self.dimension} Group {self.number}."
            )
        return self.sites[tag]


class SymmetryRepository:
    """
    Central repository manager for pre-compiled multi-dimensional symmetry databases.
    Implements lazy-loading and in-memory object caching, targeting:
        canvas/crystor/data/
    """

    def __init__(self, database_dir: Optional[Union[str, Path]] = None) -> None:
        if database_dir is not None:
            self.database_dir = Path(database_dir).resolve()
        else:
            default_data_dir = Path(__file__).resolve().parent / "data"
            self.database_dir = default_data_dir if default_data_dir.is_dir() else Path.cwd()

        self._file_map = {
            "0D": ["point_groups_0d_db.json", "dim_0d_point_groups_core.json"],
            "1D": ["rod_groups_1d_db.json", "dim_1d_rod_groups_core.json"],
            "2D": ["layer_groups_2d_db.json", "dim_2d_layer_groups_core.json"],
            "3D": ["space_groups_3d_db.json", "dim_3d_space_groups_core.json"],
        }
        self._raw_cache: Dict[str, Dict[str, Any]] = {}
        self._group_cache: Dict[str, Dict[int, SymmetryGroup]] = {
            "0D": {}, "1D": {}, "2D": {}, "3D": {}
        }

    def _load_raw_json(self, dim: str) -> Dict[str, Any]:
        if dim in self._raw_cache:
            return self._raw_cache[dim]

        target_files = self._file_map.get(dim, [])
        resolved_path: Optional[Path] = None

        for fname in target_files:
            candidate = self.database_dir / fname
            if candidate.is_file():
                resolved_path = candidate
                break

        if resolved_path is None:
            for fname in target_files:
                candidate = Path.cwd() / fname
                if candidate.is_file():
                    resolved_path = candidate
                    break

        if resolved_path is None:
            raise FileNotFoundError(
                f"[Symmetry] Missing structural symmetry database for dimension {dim}.\n"
                f"Expected one of: {target_files}\n"
                f"Target Directory: '{self.database_dir}'"
            )

        with open(resolved_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self._raw_cache[dim] = data
        return data

    def get_group(self, dimension: str, number: int) -> SymmetryGroup:
        """
        Retrieves instantiated SymmetryGroup object with memory caching.
        """
        dim_key = dimension.strip().upper()
        if not dim_key.endswith("D"):
            dim_key += "D"

        if number in self._group_cache[dim_key]:
            return self._group_cache[dim_key][number]

        raw_data = self._load_raw_json(dim_key)
        root_key = {
            "0D": "point_groups",
            "1D": "rod_groups",
            "2D": "layer_groups",
            "3D": "space_groups",
        }[dim_key]

        groups_dict = raw_data.get(root_key, {})
        str_num = str(number)

        if str_num not in groups_dict:
            raise KeyError(
                f"[Symmetry] Group index No.{number} not located in {dim_key} database "
                f"at '{self.database_dir}'."
            )

        group_obj = SymmetryGroup(dim_key, number, groups_dict[str_num])
        self._group_cache[dim_key][number] = group_obj
        return group_obj


__all__ = ["SymmetryOp", "WyckoffSite", "SymmetryGroup", "SymmetryRepository"]