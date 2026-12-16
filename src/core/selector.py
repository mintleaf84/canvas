"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Universal Atom Selection and Multi-Channel Partitioning Engine.

This module provides filtering algorithms to resolve zero-based atom indices
and boolean selection masks from declarative criteria including chemical species,
1-based index intervals, mixed symbol/index expressions, and real-space
Cartesian bounding intervals.

Syntax Conventions:
    - Comma  (','): Union operation within a single analysis group.
                    Example 1: 'Mo, S' evaluates to atoms that are either Mo or S.
                    Example 2: '1-3, Zn' evaluates to atom indices 1, 2, 3 UNION all Zn atoms.
    - Semicolon (';'): Partition operation yielding multiple independent channels/groups.
                    Example: '1-3, Zn ; 5-6' partitions into Channel 1 ('1-3, Zn')
                    and Channel 2 ('5-6').
    - Space (' '): Logical intersection when combining disparate selection filters
                   (e.g., spatial bounding box combined with element or index masks).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from canvas.core.structure import Structure


@dataclass(frozen=True)
class AtomGroup:
    """
    Represents an evaluated atom subset or analysis channel, storing its
    descriptive label, zero-based integer indices, and boolean mask.

    Attributes:
        label (str): Human-readable descriptor (e.g., 'Mo', 'Bottom_Slab', '1-3+Zn').
        indices (np.ndarray): 1D array of 0-based integer atom indices.
        mask (np.ndarray): 1D boolean array of length num_atoms.
    """

    label: str
    indices: np.ndarray
    mask: np.ndarray

    def __len__(self) -> int:
        return len(self.indices)

    def __repr__(self) -> str:
        return (
            f"<AtomGroup label='{self.label}' count={len(self.indices)} "
            f"indices={self.indices.tolist()[:5]}{'...' if len(self.indices) > 5 else ''}>"
        )


class AtomSelector:
    """
    Executes unified geometric and chemical filtering queries across a
    Structure instance, supporting single-group intersections and multi-channel
    semicolon-partitioned analysis pipelines.

    Args:
        struct (Structure): Target crystal or molecular structure model.
    """

    def __init__(self, struct: Structure) -> None:
        self.struct = struct

    @staticmethod
    def parse_index_expression(
        expr: str,
        num_atoms: int,
        elements: Optional[Sequence[str]] = None,
    ) -> List[int]:
        """
        Parses comma-delimited tokens containing 1-based integer ranges, explicit
        index literals, and chemical element symbols into a unified, deduplicated,
        and sorted sequence of 0-based integer atom indices.

        Supported token patterns within a comma-separated segment:
            - Range interval (e.g., '1-16', '33-35'): Evaluated as inclusive 1-based bounds.
            - Explicit index literal (e.g., '4', '12'): Evaluated as 1-based integer.
            - Chemical species symbol (e.g., 'Zn', 'fe', 'O'): Resolves all atom positions
              matching the element symbol when `elements` is supplied.

        Args:
            expr (str): User-supplied index syntax string (e.g., '1-3, Zn, 10-12').
            num_atoms (int): Upper bound for integer index boundary validation.
            elements (Optional[Sequence[str]], optional): Sequence of element symbols
                corresponding to structural coordinates. Required for resolving chemical symbols.

        Returns:
            List[int]: Sorted, unique 0-based atom index list.
        """
        cleaned = expr.strip()
        if not cleaned or cleaned.lower() in ("none", "all", "*"):
            return list(range(num_atoms))

        selected: Set[int] = set()
        tokens = [t.strip() for t in cleaned.split(",") if t.strip()]

        for token in tokens:
            token_compact = token.replace(" ", "")

            # 1. Evaluate 1-based integer range intervals (e.g., '1-16')
            if "-" in token_compact:
                parts = token_compact.split("-")
                if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                    start_1 = int(parts[0])
                    end_1 = int(parts[1])
                    low = min(start_1, end_1)
                    high = max(start_1, end_1)
                    # Intersect before iterating: a very large user bound
                    # cannot select more than num_atoms valid sites.
                    for idx_1 in range(max(1, low), min(num_atoms, high) + 1):
                        selected.add(idx_1 - 1)
                    continue

            # 2. Evaluate explicit 1-based integer literals (e.g., '3')
            if token_compact.isdigit():
                idx_0 = int(token_compact) - 1
                if 0 <= idx_0 < num_atoms:
                    selected.add(idx_0)
                continue

            # 3. Evaluate chemical element symbols (e.g., 'Zn', 'O', 'Fe')
            if token_compact.isalpha() and elements is not None:
                query_symbol = token_compact.capitalize()
                for atom_idx, sym in enumerate(elements):
                    if str(sym).strip().capitalize() == query_symbol:
                        selected.add(atom_idx)

        return sorted(list(selected))

    @staticmethod
    def parse_range(range_val: Any) -> Optional[Tuple[float, float]]:
        """
        Normalizes scalar pairs, comma-separated intervals, or sequence
        containers into a validated (min, max) floating-point interval.

        Args:
            range_val (Any): Raw interval configuration value.

        Returns:
            Optional[Tuple[float, float]]: Closed interval or None if unbounded.
        """
        if range_val is None:
            return None

        if isinstance(range_val, (list, tuple)) and len(range_val) >= 2:
            # Convert before ordering: JSON numeric strings otherwise compare
            # lexicographically ("10" < "2") and invert the physical interval.
            values = [float(value) for value in range_val[:2]]
            return min(values), max(values)

        if isinstance(range_val, str):
            cleaned = range_val.strip().lower()
            if cleaned in ("none", "all", "*", ""):
                return None
            parts = [
                float(p.strip())
                for p in cleaned.replace(" ", "").split(",")
                if p.strip()
            ]
            if len(parts) >= 2:
                return min(parts[0], parts[1]), max(parts[0], parts[1])

        return None

    def select(
        self,
        species: Optional[Sequence[str]] = None,
        atoms: Optional[str] = None,
        x_range: Optional[Any] = None,
        y_range: Optional[Any] = None,
        z_range: Optional[Any] = None,
    ) -> np.ndarray:
        """
        Executes logical AND intersection across all supplied filter criteria
        for a single analytical group or channel.

        Args:
            species (Optional[Sequence[str]], optional): Allowed element symbols.
            atoms (Optional[str], optional): Mixed 1-based range and element expression string.
            x_range (Optional[Any], optional): Real-space X Cartesian interval.
            y_range (Optional[Any], optional): Real-space Y Cartesian interval.
            z_range (Optional[Any], optional): Real-space Z Cartesian interval.

        Returns:
            np.ndarray: 1D array of selected 0-based integer atom indices.
        """
        num_atoms = self.struct.num_atoms
        mask = np.ones(num_atoms, dtype=bool)

        # 1. Filter by explicit chemical element identity
        if species is not None:
            allowed = {str(s).strip().capitalize() for s in species if str(s).strip()}
            if allowed:
                species_mask = np.array(
                    [el.capitalize() in allowed for el in self.struct.elements],
                    dtype=bool,
                )
                mask &= species_mask

        # 2. Filter by mixed index and chemical species expression
        if atoms is not None:
            idx_list = self.parse_index_expression(
                expr=atoms,
                num_atoms=num_atoms,
                elements=self.struct.elements,
            )
            idx_mask = np.zeros(num_atoms, dtype=bool)
            idx_mask[idx_list] = True
            mask &= idx_mask

        # 3. Filter by Cartesian spatial bounding intervals [X, Y, Z]
        coords = self.struct.cartesian_coords
        for axis_idx, axis_range in enumerate([x_range, y_range, z_range]):
            interval = self.parse_range(axis_range)
            if interval is not None:
                low, high = interval
                spatial_mask = (coords[:, axis_idx] >= low) & (coords[:, axis_idx] <= high)
                mask &= spatial_mask

        return np.flatnonzero(mask)

    @classmethod
    def resolve_groups(
        cls,
        struct: Structure,
        params: Dict[str, Any],
    ) -> List[AtomGroup]:
        """
        Parses declarative selection parameters from a configuration manifest,
        resolving multi-channel groups partitioned by semicolons (';') and
        unions merged by commas (','). If any criterion defines multiple groups,
        unpartitioned criteria are broadcast across all channels.

        Args:
            struct (Structure): Active structure instance.
            params (Dict[str, Any]): Manifest parameter key-value dictionary.

        Returns:
            List[AtomGroup]: Ordered collection of resolved AtomGroup objects.
        """
        selector = cls(struct)

        # Helper to partition string by semicolon
        def split_param(key: str) -> List[Optional[str]]:
            val = params.get(key, None)
            if val is None:
                return [None]
            val_str = str(val).strip()
            if not val_str or val_str.lower() in ("none", ""):
                return [None]
            tokens = [t.strip() for t in val_str.split(";") if t.strip()]
            return tokens if tokens else [None]

        species_parts = split_param("select_species")
        atoms_parts = split_param("select_atoms")
        x_parts = split_param("select_x_range")
        y_parts = split_param("select_y_range")
        z_parts = split_param("select_z_range")

        # Determine total group count across all partitioned parameters
        num_groups = max(
            len(species_parts),
            len(atoms_parts),
            len(x_parts),
            len(y_parts),
            len(z_parts),
        )

        # Broadcast scalar criteria across partitioned channels
        def broadcast(parts: List[Optional[str]]) -> List[Optional[str]]:
            if len(parts) == 1:
                return parts * num_groups
            if len(parts) < num_groups:
                return parts + [None] * (num_groups - len(parts))
            return parts

        species_seq = broadcast(species_parts)
        atoms_seq = broadcast(atoms_parts)
        x_seq = broadcast(x_parts)
        y_seq = broadcast(y_parts)
        z_seq = broadcast(z_parts)

        groups: List[AtomGroup] = []

        for grp_idx in range(num_groups):
            sp_str = species_seq[grp_idx]
            at_str = atoms_seq[grp_idx]
            xr_val = x_seq[grp_idx]
            yr_val = y_seq[grp_idx]
            zr_val = z_seq[grp_idx]

            # Parse species union within group (comma-delimited)
            species_list: Optional[List[str]] = None
            if sp_str is not None:
                species_list = [s.strip() for s in sp_str.split(",") if s.strip()]

            # Determine human-readable label
            label_components: List[str] = []
            if species_list:
                label_components.append("+".join(species_list))
            if at_str:
                label_components.append(f"Atoms({at_str})")
            if zr_val:
                label_components.append(f"Z({zr_val})")

            if label_components:
                label = "_".join(label_components)
            else:
                label = f"Group_{grp_idx + 1}" if num_groups > 1 else "All"

            # Execute selection query
            indices = selector.select(
                species=species_list,
                atoms=at_str,
                x_range=xr_val,
                y_range=yr_val,
                z_range=zr_val,
            )

            mask = np.zeros(struct.num_atoms, dtype=bool)
            mask[indices] = True

            groups.append(
                AtomGroup(
                    label=label,
                    indices=indices,
                    mask=mask,
                )
            )

        return groups

    @classmethod
    def from_params(
        cls,
        struct: Structure,
        params: Dict[str, Any],
    ) -> np.ndarray:
        """
        Convenience entrypoint returning the 0-based atom indices of the
        primary resolved group.

        Args:
            struct (Structure): Active structure instance.
            params (Dict[str, Any]): Manifest parameter dictionary.

        Returns:
            np.ndarray: 1D array of selected 0-based atom indices.
        """
        groups = cls.resolve_groups(struct, params)
        if not groups:
            return np.arange(struct.num_atoms, dtype=int)
        return groups[0].indices
