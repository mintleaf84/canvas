"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.phonon.anharmonic
Author: CANVAS Core Development Team

Theoretical Foundations & Mathematical Formulations:
===================================================
1. Anharmonic Interatomic Potential Energy Expansion:
   Expanding the Born-Oppenheimer potential energy surface beyond the harmonic
   approximation with respect to nuclear Cartesian displacements u:

       E = E_0 + E_harm + (1 / 6) * sum_{j, k, i} sum_{beta, gamma, alpha}
           Phi_{j beta, k gamma, i alpha} * u_{j beta} * u_{k gamma} * u_{i alpha}

   where the third-order interatomic force constants (IFC3) tensor is defined as:
       Phi_{j beta, k gamma, i alpha} = d^3 E / (d u_{j beta} d u_{k gamma} d u_{i alpha})
                                      = - d^2 F_{i, alpha} / (d u_{j beta} d u_{k gamma})

2. Finite-Difference Numerical Differentiation:
   Forces are evaluated under central-difference atomic perturbations of amplitude h:
   - Diagonal Displacement (j == k, beta == gamma):
         d^2 F_{i, alpha} / d h^2 = [ F_{i, alpha}(+h) - 2 * F_{i, alpha}(0) + F_{i, alpha}(-h) ] / h^2
   - Off-Diagonal Cross Displacement (j != k or beta != gamma):
         d^2 F_{i, alpha} / (d h_1 d h_2) = [ F(++) - F(+-) - F(-+) + F(--) ] / (4 * h^2)

3. Spatial Distance Cutoff & Permutation Symmetries:
   Interacting pairs (j_prim, k_sc) are filtered via the minimum image convention
   subject to a real-space cutoff radius R_cut. Intrinsic index permutation symmetry:
       Phi_{j beta, k gamma, i alpha} == Phi_{k gamma, j beta, i alpha}
   is algebraically applied to reduce redundant potential energy evaluations.

File Output Conventions:
========================
- {prefix}_force_constants_3rd.txt : Formatted sparse 3rd-order force constant blocks.
- {prefix}_force_constants_3rd.npz : Compressed NumPy binary archive for high-dimensional tensors.
"""

from __future__ import annotations

from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np

from canvas.core.builder import StructureBuilder
from canvas.geometry.geometry.periodic_geometry import (
    minimum_image,
)
from canvas.core.structure import Structure
from canvas.potentials.base import BasePotential


class AnharmonicEngine:
    """
    Finite-displacement engine for third-order anharmonic interatomic force constants (IFC3).
    Extracts the rank-6 tensor mapping primitive perturbations to full supercell atomic responses.
    """

    def __init__(
        self,
        struct: Structure,
        potential: BasePotential,
        supercell_matrix: Union[Sequence[int], np.ndarray] = (2, 2, 2),
        cutoff: float = 4.0,
        displacement_distance: float = 0.03,
        output_prefix: str = "",
    ) -> None:
        """
        Initializes the Anharmonic IFC3 evaluation engine.

        Args:
            struct (Structure): Relaxed primitive unit cell structure.
            potential (BasePotential): Potential energy and force calculator.
            supercell_matrix (Union[Sequence[int], np.ndarray]): Diagonal supercell scaling factors [Nx, Ny, Nz].
            cutoff (float): Real-space interaction distance cutoff in Angstroms.
            displacement_distance (float): Central-difference displacement amplitude h in Angstroms.
            output_prefix (str): Prefix prepended to generated tensor files (no forced canvas_ prefix).
        """
        self.primitive: Structure = struct.copy()
        self.potential: BasePotential = potential
        self.supercell_scaling = np.asarray(supercell_matrix, dtype=int)
        self.cutoff: float = float(cutoff)
        self.h: float = float(displacement_distance)

        # Normalize output prefix to avoid redundant leading underscores
        raw_prefix = str(output_prefix).strip()
        self.output_prefix: str = "" if raw_prefix.lower() in ("canvas", "none") else raw_prefix

        # Build supercell via StructureBuilder
        m_mat = np.diag(self.supercell_scaling) if self.supercell_scaling.ndim == 1 else self.supercell_scaling
        self.supercell, self.prim_indices, self.r_shifts = StructureBuilder.make_supercell(
            self.primitive, m_mat
        )

        self.num_prim: int = self.primitive.num_atoms
        self.num_sc: int = self.supercell.num_atoms

        # Identify home-cell basis atoms in the supercell located at R_l == [0, 0, 0]
        self.ref_sc_indices: List[int] = []
        for kp in range(self.num_prim):
            found = False
            for i_sc in range(self.num_sc):
                if self.prim_indices[i_sc] == kp and np.allclose(self.r_shifts[i_sc], 0.0, atol=1e-4):
                    self.ref_sc_indices.append(i_sc)
                    found = True
                    break
            if not found:
                raise RuntimeError(f"[AnharmonicEngine] Failed to locate home-cell image for primitive atom {kp}.")

        # Find interacting atom pairs within the real-space cutoff radius
        self.pairs: List[Tuple[int, int]] = self._find_interacting_pairs()

    def _find_interacting_pairs(self) -> List[Tuple[int, int]]:
        """
        Identifies unique (j_prim, k_sc) pairs where Cartesian separation is within cutoff.
        """
        pairs: List[Tuple[int, int]] = []
        sc_lat = self.supercell.lattice
        periodic = np.asarray(self.supercell.pbc, dtype=bool)
        periodic_lattice = sc_lat[periodic]
        coords = self.supercell.cartesian_coords

        for j_prim, j_sc in enumerate(self.ref_sc_indices):
            r_j = coords[j_sc]
            for k_sc in range(self.num_sc):
                diff = coords[k_sc] - r_j
                # Search the periodic sublattice only. Fractional rounding is
                # not a closest-image search for a general nonorthogonal cell.
                if periodic.any():
                    diff = minimum_image(diff, periodic_lattice)
                dist = float(np.linalg.norm(diff))
                if dist <= self.cutoff:
                    pairs.append((j_prim, k_sc))
        return pairs

    def _displace_structure(
        self,
        displacements: List[Tuple[int, int, float]],
    ) -> Structure:
        """
        Generates a displaced supercell configuration by updating fractional coordinates.

        Args:
            displacements: Sequence of (atom_sc_idx, cartesian_axis, delta_h).
        """
        strained = self.supercell.copy()
        inv_lat = np.linalg.inv(strained.lattice)
        d_cart = np.zeros_like(strained.cartesian_coords)

        for sc_idx, axis, dist in displacements:
            d_cart[sc_idx, axis] += dist

        strained.frac_coords = strained.frac_coords + (d_cart @ inv_lat)
        return strained

    def _print_banner(self, total_evals: int) -> None:
        """Prints standardized 80-column execution header."""
        w = 80
        sep = "=" * w
        sys.stdout.write(f"\n{sep}\n")
        sys.stdout.write("  CANVAS ANHARMONIC ENGINE : THIRD-ORDER FORCE CONSTANTS (IFC3)\n")
        sys.stdout.write(f"  Primitive Atoms Count : {self.num_prim}\n")
        sys.stdout.write(
            f"  Supercell Expansion   : {self.supercell_scaling[0]}x{self.supercell_scaling[1]}x{self.supercell_scaling[2]} "
            f"({self.num_sc} atoms)\n"
        )
        sys.stdout.write(f"  Interaction Cutoff    : {self.cutoff:.2f} Å ({len(self.pairs)} interacting pairs)\n")
        sys.stdout.write(f"  Displacement Step (h) : {self.h:.4f} Å\n")
        sys.stdout.write(f"  Total Single Points   : {total_evals} evaluations\n")
        sys.stdout.write(f"{sep}\n")
        sys.stdout.write(
            f"{'Eval':^8} | {'Pair (j, k)':^18} | {'Axes (b, g)':^14} | {'Status':^14}\n"
        )
        sys.stdout.write(f"{'-' * 8}+{'-' * 20}+{'-' * 16}+{'-' * 16}\n")
        sys.stdout.flush()

    def run(self) -> np.ndarray:
        """
        Executes central finite-difference calculations for IFC3.

        Returns:
            np.ndarray: Full IFC3 tensor with shape:
                (num_prim, 3, num_sc, 3, num_sc, 3)
                mapping to (j_prim, beta, k_sc, gamma, i_sc, alpha).
        """
        start_time = time.time()
        h = self.h

        # Precompute total single-point evaluations
        total_evals = 0
        for j_prim, k_sc in self.pairs:
            j_sc = self.ref_sc_indices[j_prim]
            for b in range(3):
                for g in range(3):
                    total_evals += 2 if (j_sc == k_sc and b == g) else 4

        self._print_banner(total_evals)

        # Baseline ground-state forces on pristine supercell
        _, f_zero, _ = self.potential.compute(self.supercell)

        # Tensor indexed as: (j_prim, beta, k_sc, gamma, i_sc, alpha)
        ifc3 = np.zeros(
            (self.num_prim, 3, self.num_sc, 3, self.num_sc, 3),
            dtype=np.float64,
        )

        eval_count = 0

        for j_prim, k_sc in self.pairs:
            j_sc = self.ref_sc_indices[j_prim]

            for b in range(3):
                for g in range(3):
                    # Diagonal perturbation: identical atom and identical Cartesian direction
                    if j_sc == k_sc and b == g:
                        s_pos = self._displace_structure([(j_sc, b, h)])
                        _, f_pos, _ = self.potential.compute(s_pos)

                        s_neg = self._displace_structure([(j_sc, b, -h)])
                        _, f_neg, _ = self.potential.compute(s_neg)

                        # d^2F / dh^2 = [F(+h) - 2F(0) + F(-h)] / h^2
                        d2f = (f_pos - 2.0 * f_zero + f_neg) / (h**2)
                        # Phi_{j b, j b, i a} = - d^2 F_{i, a} / dh^2
                        ifc3[j_prim, b, j_sc, b, :, :] = -d2f
                        eval_count += 2

                    # Off-diagonal cross perturbation
                    else:
                        s_pp = self._displace_structure([(j_sc, b, h), (k_sc, g, h)])
                        _, f_pp, _ = self.potential.compute(s_pp)

                        s_pm = self._displace_structure([(j_sc, b, h), (k_sc, g, -h)])
                        _, f_pm, _ = self.potential.compute(s_pm)

                        s_mp = self._displace_structure([(j_sc, b, -h), (k_sc, g, h)])
                        _, f_mp, _ = self.potential.compute(s_mp)

                        s_mm = self._displace_structure([(j_sc, b, -h), (k_sc, g, -h)])
                        _, f_mm, _ = self.potential.compute(s_mm)

                        # Central cross difference: [F(++) - F(+-) - F(-+) + F(--)] / (4h^2)
                        d2f = (f_pp - f_pm - f_mp + f_mm) / (4.0 * h**2)
                        ifc3[j_prim, b, k_sc, g, :, :] = -d2f

                        # Permutation symmetry: Phi_{j b, k g, i a} == Phi_{k g, j b, i a}
                        # Applies if k_sc is also in the primitive home cell
                        if k_sc in self.ref_sc_indices:
                            k_prim = self.ref_sc_indices.index(k_sc)
                            ifc3[k_prim, g, j_sc, b, :, :] = -d2f

                        eval_count += 4

                    if eval_count % 20 == 0 or eval_count == total_evals:
                        pair_str = f"({j_prim+1}, {k_sc+1})"
                        axes_str = f"({b+1}, {g+1})"
                        sys.stdout.write(
                            f"{eval_count:8d} | {pair_str:^18} | {axes_str:^14} | {'DONE':^14}\n"
                        )
                        sys.stdout.flush()

        sys.stdout.write(f"{'=' * 80}\n")
        elapsed = time.time() - start_time
        sys.stdout.write(f">>> [AnharmonicEngine] Anharmonic IFC3 evaluations completed in {elapsed:.2f} s.\n")
        sys.stdout.flush()

        self._export_results(ifc3)
        return ifc3

    def _export_results(self, ifc3: np.ndarray) -> None:
        """
        Serializes IFC3 array into compressed NPZ and plain-text formats.
        Follows CANVAS file standards: multi-index blocks and reports strictly use .txt.
        """
        p = f"{self.output_prefix}_" if self.output_prefix else ""

        # 1. Binary NPZ archive
        npz_file = Path(f"{p}force_constants_3rd.npz")
        np.savez_compressed(
            npz_file,
            ifc3=ifc3,
            primitive_lattice=self.primitive.lattice,
            supercell_lattice=self.supercell.lattice,
            supercell_matrix=self.supercell_scaling,
            prim_indices=self.prim_indices,
            r_shifts=self.r_shifts,
        )
        sys.stdout.write(f">>> [AnharmonicEngine] Raw tensor archive saved to: '{npz_file.name}'\n")

        # 2. Formatted plain-text block file (.txt)
        txt_file = Path(f"{p}force_constants_3rd.txt")
        threshold = 1e-5

        with open(txt_file, "w", encoding="utf-8") as f_out:
            f_out.write(f"# CANVAS Third-Order Force Constants Report: {self.primitive.comment}\n")
            f_out.write(f"# Shape: ({self.num_prim}, 3, {self.num_sc}, 3, {self.num_sc}, 3)\n")
            f_out.write(f"# Cutoff Radius: {self.cutoff:.4f} Angstrom | Displacement: {self.h:.4f} Angstrom\n")
            f_out.write(f"# {'j_prim':>6} {'k_sc':>6} {'i_sc':>6}   {'b':>2} {'g':>2} {'a':>2}   {'Phi_ijk (eV/A^3)':>20}\n")
            f_out.write(f"#{'-' * 70}\n")

            for j in range(self.num_prim):
                for k in range(self.num_sc):
                    for i in range(self.num_sc):
                        block = ifc3[j, :, k, :, i, :]
                        if np.max(np.abs(block)) < threshold:
                            continue
                        for b in range(3):
                            for g in range(3):
                                for a in range(3):
                                    val = ifc3[j, b, k, g, i, a]
                                    if abs(val) >= threshold:
                                        f_out.write(
                                            f"  {j+1:6d} {k+1:6d} {i+1:6d}   "
                                            f"{b+1:2d} {g+1:2d} {a+1:2d}   "
                                            f"{val:20.10e}\n"
                                        )

        sys.stdout.write(f">>> [AnharmonicEngine] Formatted text report saved to: '{txt_file.name}'\n")
        sys.stdout.flush()


# -----------------------------------------------------------------------------
# Backward Compatibility Alias
# -----------------------------------------------------------------------------
IFC3Engine = AnharmonicEngine

__all__ = ["AnharmonicEngine", "IFC3Engine"]
