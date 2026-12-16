"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.unfolding.projector
Author: CANVAS Core Development Team

Virtual-lattice Fourier projection, including vacant output sites.
Normalized modes satisfy sum_G W_G = 1. Interstitials are represented by
separate localized auxiliary orbits. Partial EBS channels are positive fat-band
weights W_G times actual-atom participation (not coherent species amplitudes).
"""

from __future__ import annotations

from typing import List, Optional, Tuple
import numpy as np

from canvas.core.selector import AtomGroup
from canvas.unfolding.mapper import UnfoldingMapper


class UnfoldingProjector:
    """
    Evaluates spectral unfolding projection weights for supercell normal modes,
    supporting pristine lattices, vacancies, interstitials, and partial atom channels.
    """

    def __init__(self, mapper: UnfoldingMapper) -> None:
        self.mapper = mapper
        self.n_trans = mapper.multiplicity
        self.num_sc = mapper.num_sc
        self.dim_sc = 3 * self.num_sc

    def compute_weights(
        self,
        g_point: np.ndarray,
        eigvecs: np.ndarray,
        atom_groups: Optional[List[AtomGroup]] = None,
        weight_tol: float = 0.05,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Calculates total spectral unfolding weights and optional multi-channel partial
        weights for all supercell normal modes at wavevector q_PC.

        Args:
            g_point (np.ndarray): The commensurate wavevector G in fractional PBZ.
            eigvecs (np.ndarray): Supercell eigenvectors of shape (3*N_sc, 3*N_sc).
            atom_groups (Optional[List[AtomGroup]]): Pre-resolved multi-channel atom selections.
            weight_tol (float): Compatibility argument. Weights are not truncated;
                apply display thresholds after projection to preserve completeness.

        Returns:
            Tuple[np.ndarray, Optional[np.ndarray]]:
                - total_weights: Array of shape (3*N_sc,) summing all atomic contributions.
                - partial_weights: Array of shape (num_channels, 3*N_sc) if atom_groups is provided.
        """
        eigvecs = np.asarray(eigvecs, dtype=complex)
        if eigvecs.shape != (self.dim_sc, self.dim_sc) or not np.all(np.isfinite(eigvecs)):
            raise ValueError("Expected finite square supercell eigenvector matrix")
        g_point = np.asarray(g_point, dtype=float)
        if g_point.shape != (3,) or not np.all(np.isfinite(g_point)):
            raise ValueError("Expected finite commensurate fractional 3-vector")
        g_residual = g_point @ self.mapper.supercell_matrix.T
        if not np.allclose(g_residual, np.rint(g_residual), atol=1e-8, rtol=0):
            raise ValueError("Projection wavevector must be a commensurate reciprocal vector")

        # Fourier coefficients on the COMPLETE virtual host lattice. Vacant input
        # sites have zero amplitude; vacant output sites are never discarded.
        # Solver eigenvectors use the internal gauge exp(-i K.R_l) e_SC(l,kappa).
        site_map = self.mapper.ideal_site_map
        amplitudes = np.zeros((self.n_trans, self.mapper.num_prim, 3, self.dim_sc), complex)
        occupied = site_map >= 0
        amplitudes[occupied] = eigvecs.reshape(self.num_sc, 3, self.dim_sc)[site_map[occupied]]
        phases = np.exp(-2j * np.pi * (self.mapper.trans_p @ g_point))
        coefficients = np.einsum("l,lkam->kam", phases, amplitudes) / np.sqrt(self.n_trans)
        total_weights = np.sum(np.abs(coefficients) ** 2, axis=(0, 1))

        # An interstitial has its own localized auxiliary orbit: one occupied
        # site and N-1 ghosts. Its Bloch weight is uniform over the N cosets.
        # This explicitly defined extension preserves sum_G W_G(mode)=1.
        if self.mapper.interstitial_indices:
            extra = eigvecs.reshape(self.num_sc, 3, self.dim_sc)[self.mapper.interstitial_indices]
            total_weights += np.sum(np.abs(extra) ** 2, axis=(0, 1)) / self.n_trans

        # Positive fat-band channels use actual-atom mode participation, W_G*p_ch.
        # This convention partitions interference without assigning ghost output
        # sites to chemical species. A complete disjoint partition sums to W_G.
        partial_weights = None
        if atom_groups:
            probability = np.sum(np.abs(eigvecs.reshape(self.num_sc, 3, self.dim_sc)) ** 2, axis=1)
            partial_weights = np.zeros((len(atom_groups), self.dim_sc))
            for channel, group in enumerate(atom_groups):
                atoms = np.unique(np.asarray(group.indices, dtype=int))
                if np.any((atoms < 0) | (atoms >= self.num_sc)):
                    raise ValueError("Projection group contains an invalid atom index")
                partial_weights[channel] = total_weights * np.sum(probability[atoms], axis=0)

        # weight_tol remains accepted for source compatibility. Physical weights
        # are never truncated here: even small weights participate in sum rules.
        return total_weights, partial_weights

    @staticmethod
    def extract_discrete_bands(
        freqs: np.ndarray,
        weights: np.ndarray,
        weight_threshold: float = 0.5,
        num_target_branches: int = 6,
    ) -> np.ndarray:
        """
        Filters unfolded supercell frequencies to extract clean primitive-like dispersion curves.
        """
        num_q = len(freqs)
        discrete_bands = np.full((num_q, num_target_branches), np.nan, dtype=np.float64)

        for i_q in range(num_q):
            valid_idx = np.where(weights[i_q] >= weight_threshold)[0]
            if len(valid_idx) > 0:
                selected_freqs = np.sort(freqs[i_q, valid_idx])
                n_fill = min(len(selected_freqs), num_target_branches)
                discrete_bands[i_q, :n_fill] = selected_freqs[:n_fill]

        return discrete_bands


__all__ = ["UnfoldingProjector"]