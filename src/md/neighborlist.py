"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
High-Performance Neighbor List Engine for Molecular Dynamics & Structural Topology.

Theoretical & Algorithmic Foundations:
    1. Spatial Domain Decomposition & Periodic Wrapping:
       For a simulation cell lattice H = [a, b, c], atomic Cartesian positions
       are mapped via fractional transformations:
           s = R @ inv(H)
           s_wrapped = mod(s, 1.0)  (for periodic directions)
           R_wrapped = s_wrapped @ H

    2. Periodic KDTree Range Search & Supercell Bounds:
       The minimal integer bounding repetitions N = (n_a, n_b, n_c) containing a
       sphere of radius 2 * r_cut are evaluated from reciprocal dual vectors b_k:
           n_k = ceil(2 * r_cut * ||b_k||)
       The cKDTree accelerates local metric ball queries in O(N log N) / O(N) complexity.

    3. Skin-Distance Displacement Reuse:
       Rebuilding neighbor lists across consecutive MD steps is bypassed if the
       maximum atomic displacement remains below the skin buffer:
           max_i ||R_i(t) - R_i(t_last)||_2 <= skin / 2
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union

import numpy as np
from scipy import sparse as sp
import scipy.sparse.csgraph as csgraph

from canvas.core.neighborlist import half_neighbors

if TYPE_CHECKING:
    from canvas.core.structure import Structure


def natural_cutoffs(structure: Structure, mult: float = 1.0, default_radius: float = 1.5) -> List[float]:
    """
    Generates a radial cutoff list for each atom in the Structure based on covalent radii.
    """
    # Standard elemental covalent radii dictionary (in Ångströms)
    covalent_radii_table: Dict[str, float] = {
        "H": 0.31, "He": 0.28, "Li": 1.28, "Be": 0.96, "B": 0.84, "C": 0.76,
        "N": 0.71, "O": 0.66, "F": 0.57, "Ne": 0.58, "Na": 1.66, "Mg": 1.41,
        "Al": 1.21, "Si": 1.11, "P": 1.07, "S": 1.05, "Cl": 1.02, "Ar": 1.06,
        "K": 2.03, "Ca": 1.76, "Sc": 1.70, "Ti": 1.60, "V": 1.53, "Cr": 1.39,
        "Mn": 1.39, "Fe": 1.32, "Co": 1.26, "Ni": 1.24, "Cu": 1.32, "Zn": 1.22,
        "Ga": 1.22, "Ge": 1.20, "As": 1.19, "Se": 1.20, "Br": 1.20, "Kr": 1.16,
        "Rb": 2.20, "Sr": 1.95, "Y": 1.90, "Zr": 1.75, "Nb": 1.64, "Mo": 1.54,
        "Ru": 1.46, "Rh": 1.42, "Pd": 1.39, "Ag": 1.45, "Cd": 1.44, "In": 1.42,
        "Sn": 1.39, "Sb": 1.39, "Te": 1.38, "I": 1.39, "Xe": 1.40, "Cs": 2.44,
        "Ba": 2.15, "Pt": 1.36, "Au": 1.36, "Pb": 1.46, "Bi": 1.48
    }
    return [covalent_radii_table.get(elem, default_radius) * mult for elem in structure.elements]


def _sort_neighbors(neighbors: List[np.ndarray], offsets: List[np.ndarray]) -> None:
    """Sorts neighbor arrays deterministically by atomic index followed by periodic offsets."""
    for a in range(len(neighbors)):
        if len(neighbors[a]) == 0:
            continue
        keys = (
            offsets[a][:, 2],
            offsets[a][:, 1],
            offsets[a][:, 0],
            neighbors[a]
        )
        mask = np.lexsort(keys)
        neighbors[a] = neighbors[a][mask]
        offsets[a] = offsets[a][mask]


class PrimitiveNeighborList:
    """
    Core vectorized neighbor search engine using cKDTree with periodic lattice expansions.
    """

    def __init__(
        self,
        cutoffs: Union[List[float], np.ndarray],
        skin: float = 0.30,
        sorted: bool = False,
        self_interaction: bool = False,
        bothways: bool = True,
    ) -> None:
        self.cutoffs: np.ndarray = np.asarray(cutoffs, dtype=np.float64) + skin
        self.skin: float = skin
        self.sorted: bool = sorted
        self.self_interaction: bool = self_interaction
        self.bothways: bool = bothways
        self.nupdates: int = 0

        self.pbc: np.ndarray = np.array([True, True, True], dtype=bool)
        self.lattice: np.ndarray = np.eye(3, dtype=np.float64)
        self.coordinates: np.ndarray = np.zeros((0, 3), dtype=np.float64)

        self.neighbors: List[np.ndarray] = []
        self.displacements: List[np.ndarray] = []

    def update(self, pbc: Union[List[bool], np.ndarray], lattice: np.ndarray, coordinates: np.ndarray) -> bool:
        """
        Rebuilds the neighbor list if maximum displacement exceeds the skin threshold.
        """
        pbc_arr = np.asarray(pbc, dtype=bool)
        lat_arr = np.asarray(lattice, dtype=np.float64)
        coords_arr = np.asarray(coordinates, dtype=np.float64)

        if self.nupdates == 0:
            self.build(pbc_arr, lat_arr, coords_arr)
            return True

        if (
            self.coordinates.shape != coords_arr.shape
            or not np.array_equal(self.cutoffs, self._built_cutoffs)
            or (self.pbc != pbc_arr).any()
            or (self.lattice != lat_arr).any()
            or np.max(np.sum((self.coordinates - coords_arr) ** 2, axis=1), initial=0.) > (self.skin ** 2)
        ):
            self.build(pbc_arr, lat_arr, coords_arr)
            return True

        return False

    def build(self, pbc: np.ndarray, lattice: np.ndarray, coordinates: np.ndarray) -> None:
        """
        Constructs neighbor pairs by querying the periodic supercell domain.
        """
        natoms = len(coordinates)
        if len(self.cutoffs) != natoms:
            raise ValueError(f"Cutoff size ({len(self.cutoffs)}) does not match atoms ({natoms}).")

        first, second, disp, _, _ = half_neighbors(
            coordinates, lattice, pbc, self.cutoffs,
            ordered=True, self_interaction=self.self_interaction,
        )

        if self.bothways:
            keep = ~((first == second) & (disp == 0).all(axis=1))
            rev_first, rev_second = second[keep], first[keep]
            first = np.concatenate((first, rev_first))
            second = np.concatenate((second, rev_second))
            disp = np.concatenate((disp, -disp[keep]))

        order = np.argsort(first, kind="stable")
        first, second, disp = first[order], second[order], disp[order]

        splits = np.cumsum(np.bincount(first, minlength=natoms))[:-1]
        neighbors = list(np.split(second, splits)) if natoms else []
        displacements = list(np.split(disp, splits)) if natoms else []

        if self.sorted:
            _sort_neighbors(neighbors, displacements)

        # Commit only a complete list. Failed rebuilds leave the previous snapshot intact.
        self.pbc = np.array(pbc, copy=True)
        self.lattice = np.array(lattice, copy=True)
        self.coordinates = np.array(coordinates, copy=True)
        self._built_cutoffs = self.cutoffs.copy()
        self.neighbors, self.displacements = neighbors, displacements
        self.nupdates += 1

    def get_neighbors(self, atom_idx: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Returns neighbor indices and unit cell integer offsets for a specified atom.
        """
        return self.neighbors[atom_idx], self.displacements[atom_idx]


class NeighborList:
    """
    CANVAS native NeighborList object supporting direct Structure updates.
    """

    def __init__(
        self,
        cutoffs: Union[float, List[float], np.ndarray],
        skin: float = 0.30,
        sorted: bool = False,
        self_interaction: bool = False,
        bothways: bool = True,
    ) -> None:
        self.skin = skin
        self.sorted = sorted
        self.self_interaction = self_interaction
        self.bothways = bothways
        self.raw_cutoffs = cutoffs
        self.nl: Optional[PrimitiveNeighborList] = None

    def update(self, structure: Structure) -> bool:
        """
        Updates neighbor list connectivity using current Structure state.
        """
        natoms = structure.num_atoms
        if np.isscalar(self.raw_cutoffs):
            cutoffs_array = np.full(natoms, float(self.raw_cutoffs) * 0.5)
        else:
            cutoffs_array = np.asarray(self.raw_cutoffs, dtype=np.float64)

        nl = self.nl
        if (nl is None or nl.skin != self.skin
                or not np.array_equal(nl.cutoffs, cutoffs_array + self.skin)):
            nl = PrimitiveNeighborList(
                cutoffs=cutoffs_array,
                skin=self.skin,
                sorted=self.sorted,
                self_interaction=self.self_interaction,
                bothways=self.bothways,
            )

            nl.build(structure.pbc, structure.lattice, structure.cartesian_coords)
            if self.nl is not None:
                nl.nupdates += self.nl.nupdates
            self.nl = nl
            return True

        return nl.update(
            pbc=structure.pbc,
            lattice=structure.lattice,
            coordinates=structure.cartesian_coords,
        )

    def get_neighbors(self, atom_idx: int) -> Tuple[np.ndarray, np.ndarray]:
        """Returns neighbor indices and lattice shift offsets for an atom."""
        if self.nl is None or self.nl.nupdates <= 0:
            raise RuntimeError("NeighborList must be updated with a Structure before querying.")
        return self.nl.get_neighbors(atom_idx)

    def get_connectivity_matrix(self, sparse: bool = True) -> Union[sp.dok_matrix, np.ndarray]:
        """Generates the adjacent adjacency connectivity matrix (N x N)."""
        if self.nl is None or self.nl.nupdates <= 0:
            raise RuntimeError("NeighborList must be updated with a Structure before querying.")

        natoms = len(self.nl.neighbors)
        if sparse:
            matrix = sp.dok_matrix((natoms, natoms), dtype=np.int8)
        else:
            matrix = np.zeros((natoms, natoms), dtype=np.int8)

        for i in range(natoms):
            for idx in self.nl.get_neighbors(i)[0]:
                matrix[i, idx] = 1

        return matrix


def build_neighbor_list(
    structure: Structure,
    cutoffs: Optional[Union[float, List[float]]] = None,
    **kwargs: Any,
) -> NeighborList:
    """
    Utility factory to build and instantly update a NeighborList from a Structure.
    """
    if cutoffs is None:
        cutoffs = natural_cutoffs(structure)

    nl = NeighborList(cutoffs=cutoffs, **kwargs)
    nl.update(structure)
    return nl


def neighbor_list(
    quantities: str,
    structure: Structure,
    cutoff: Union[float, List[float]],
    self_interaction: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, ...]]:
    """
    Evaluates global neighbor list arrays matching requested quantity strings ('ijdDS').
    """
    nl = NeighborList(
        cutoffs=cutoff,
        skin=0.0,
        self_interaction=self_interaction,
        bothways=True,
    )
    nl.update(structure)

    if structure.num_atoms:
        ids = nl.nl.neighbors
        i_arr = np.repeat(np.arange(structure.num_atoms), [len(row) for row in ids])
        j_arr = np.concatenate(ids)
        s_arr = np.concatenate(nl.nl.displacements)
    else:
        i_arr = np.empty(0, dtype=int)
        j_arr = np.empty(0, dtype=int)
        s_arr = np.empty((0, 3), dtype=int)

    # Calculate Cartesian distance vectors: D = R_j - R_i + S @ lattice
    coords = structure.cartesian_coords
    lat = structure.lattice

    if len(i_arr) > 0:
        d_vec = coords[j_arr] - coords[i_arr] + s_arr @ lat
        d_abs = np.linalg.norm(d_vec, axis=1)
    else:
        d_vec = np.zeros((0, 3), dtype=np.float64)
        d_abs = np.zeros(0, dtype=np.float64)

    retvals = []
    for q in quantities:
        if q == "i":
            retvals.append(i_arr)
        elif q == "j":
            retvals.append(j_arr)
        elif q == "d":
            retvals.append(d_abs)
        elif q == "D":
            retvals.append(d_vec)
        elif q == "S":
            retvals.append(s_arr)
        else:
            raise ValueError(f"Unsupported quantity '{q}'. Supported: 'i', 'j', 'd', 'D', 'S'.")

    return retvals[0] if len(retvals) == 1 else tuple(retvals)