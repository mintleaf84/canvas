"""
structure_interface.py

This module defines the abstract interface (Protocol) for the Structure class.
It breaks circular dependencies between the core Structure, the Editor Mixin,
and the Builder, allowing them to type-hint against 'Structure-like' objects
without importing the actual heavy Structure class.
"""

from __future__ import annotations

from typing import Dict, List, Protocol, Tuple

import numpy as np


class StructureProtocol(Protocol):
    """
    Defines the contract that a Structure object must fulfill.

    Any class (like the main Structure class) that implements these attributes
    and methods can be used by the Editor and Builder modules. This Protocol
    ensures structural typing compatibility.
    """

    # --- Core Data Attributes ---
    lattice_vectors: np.ndarray
    atomic_species: List[str]
    atomic_coords: np.ndarray
    _cartesian: bool
    _site_properties: Dict[str, np.ndarray]
    _selected_atoms: np.ndarray

    # --- Essential Properties ---

    @property
    def num_atoms(self) -> int:
        r"""
        Returns the total number of atoms in the structure.

        Args:
            None

        Returns:
            int: The count of atomic species/coordinates.

        Usage:
            >>> n = structure.num_atoms

        Formula:
            $$ N = \text{len}(\text{species}) $$
        """
        ...

    @property
    def cart_coords(self) -> np.ndarray:
        r"""
        Returns atomic coordinates in Cartesian system.

        Args:
            None

        Returns:
            np.ndarray: Nx3 array of coordinates in Angstroms.

        Usage:
            >>> coords = structure.cart_coords

        Formula:
            $$ \mathbf{R}_{cart} = \begin{cases} \mathbf{R} & \text{if cart} \\ \mathbf{R} \cdot \mathbf{L} & \text{if frac} \end{cases} $$
        """
        ...

    @property
    def frac_coords(self) -> np.ndarray:
        r"""
        Returns atomic coordinates in fractional system.

        Args:
            None

        Returns:
            np.ndarray: Nx3 array of fractional coordinates.

        Usage:
            >>> fracs = structure.frac_coords

        Formula:
            $$ \mathbf{R}_{frac} = \begin{cases} \mathbf{R} & \text{if frac} \\ \mathbf{R} \cdot \mathbf{L}^{-1} & \text{if cart} \end{cases} $$
        """
        ...

    @property
    def volume(self) -> float:
        r"""
        Calculates the volume of the unit cell.

        Args:
            None

        Returns:
            float: Volume in Angstroms cubed ($Å^3$).

        Usage:
            >>> vol = structure.volume

        Formula:
            $$ V = |\det(\mathbf{L})| $$
        """
        ...

    @property
    def is_crystal(self) -> bool:
        r"""
        Checks if the structure is a periodic crystal.

        Args:
            None

        Returns:
            bool: True if volume > tolerance, False otherwise.

        Usage:
            >>> if structure.is_crystal: ...

        Formula:
            $$ \text{is\_crystal} \iff V > \epsilon $$
        """
        ...

    @property
    def dimension(self) -> int:
        r"""
        Analyzes the physical dimension (0D, 1D, 2D, 3D) of the structure.

        Args:
            None

        Returns:
            int: The dimensionality (0, 1, 2, or 3).

        Usage:
            >>> dim = structure.dimension

        Formula:
            Based on vacuum gaps along lattice vectors:
            $$ D = 3 - \sum_{i} \mathbb{I}(\text{gap}_i > \text{threshold}) $$
        """
        ...

    @property
    def lattice_lengths(self) -> List[float]:
        r"""
        Returns the lengths of the lattice vectors.

        Args:
            None

        Returns:
            List[float]: [a, b, c] in Angstroms.

        Usage:
            >>> abc = structure.lattice_lengths

        Formula:
            $$ L_i = ||\mathbf{v}_i|| $$
        """
        ...

    @property
    def lattice_angles(self) -> List[float]:
        r"""
        Returns the angles between lattice vectors.

        Args:
            None

        Returns:
            List[float]: [alpha, beta, gamma] in degrees.

        Usage:
            >>> angles = structure.lattice_angles

        Formula:
            $$ \alpha = \arccos(\frac{\mathbf{b} \cdot \mathbf{c}}{b c}) $$
        """
        ...

    # --- Essential Methods ---

    def lattice_parameters(self) -> dict:
        r"""
        Returns a dictionary of lattice parameters.

        Args:
            None

        Returns:
            dict: Dictionary with keys 'a', 'b', 'c', 'alpha', 'beta', 'gamma'.

        Usage:
            >>> params = structure.lattice_parameters()

        Formula:
            Standard crystallographic definitions for lengths and angles.
        """
        ...

    def to_cartesian(self) -> None:
        r"""
        Converts internal coordinates to Cartesian system in-place.

        Args:
            None

        Returns:
            None

        Usage:
            >>> structure.to_cartesian()

        Formula:
            State transition:
            $$ \text{State}_{frac} \to \text{State}_{cart} $$
        """
        ...

    def to_direct(self) -> None:
        r"""
        Converts internal coordinates to fractional system in-place.

        Args:
            None

        Returns:
            None

        Usage:
            >>> structure.to_direct()

        Formula:
            State transition:
            $$ \text{State}_{cart} \to \text{State}_{frac} $$
        """
        ...

    def get_neighbors(
        self, index: int, radius: float
    ) -> List[Tuple[int, float, np.ndarray]]:
        r"""
        Finds all neighbors within a given radius for a specific atom.

        Args:
            index (int): Index of the central atom.
            radius (float): Search cutoff radius in Angstroms.

        Returns:
            List[Tuple]: List of (neighbor_index, distance, image_vector).

        Usage:
            >>> nbrs = structure.get_neighbors(0, 2.5)

        Formula:
            $$ \{ j \mid || \mathbf{r}_j - \mathbf{r}_i || \le R_{cut} \} $$
        """
        ...

    def copy(self) -> "StructureProtocol":
        r"""
        Returns a deep copy of the structure object.

        Args:
            None

        Returns:
            StructureProtocol: A new, independent instance.

        Usage:
            >>> new_s = structure.copy()

        Formula:
            $$ S_{new} \leftarrow \text{DeepCopy}(S_{old}) $$
        """
        ...

