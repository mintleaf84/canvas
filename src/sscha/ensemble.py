"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.sscha.ensemble
Author: CANVAS Core Development Team

Theoretical Foundations & Mathematical Formulations:
=====================================================
1. Stochastic Renormalized 2nd-Order Force Constants (Bianco et al., PRB 96, 014111):
       Phi^{(2)}_{a, b}(T) = - sum_{p} Upsilon_{a, p} < u^p * f_b >_rho
   where u^p are thermal displacements and f_b are exact Hellmann-Feynman / MLIP forces.

2. Stochastic Renormalized 3rd-Order Force Constants (Eq. 45a in Bianco et al.):
       Phi^{(3)}_{a, b, c}(T) = - sum_{p, q} Upsilon_{a, p} * Upsilon_{b, q} < u^p * u^q * F_res,c >_rho
   where the anharmonic residual force is:
       F_res,c = f_c - < f_c > + sum_{d} Phi^{(2)}_{c, d} * u^d
"""

from __future__ import annotations

import numpy as np


class StochasticFCExtractor:
    """
    Extracts finite-temperature renormalized 2nd-order (FC2) and 3rd-order (FC3)
    interatomic force constants from stochastic displacement-force ensembles.
    """

    @staticmethod
    def _resolve_inverse_covariance(
        u: np.ndarray,
        upsilon_matrix: np.ndarray | None,
        use_sample_covariance: bool,
    ) -> np.ndarray:
        """
        Selects the full-rank analytical Upsilon matrix unless the ensemble size
        is sufficiently large (n_independent >= 2 * dim) to invert sample covariance
        without rank-deficiency mode collapse.
        """
        n_snaps, dim = u.shape
        # Account for antithetic pairs (+u, -u) where effective rank <= n_snaps // 2
        has_antithetic = (
            n_snaps >= 2 and np.allclose(u[0], -u[n_snaps // 2], atol=1e-6)
        )
        eff_rank = (n_snaps // 2) if has_antithetic else n_snaps

        if upsilon_matrix is not None and (
            not use_sample_covariance or eff_rank < 2 * (dim - 3)
        ):
            return upsilon_matrix

        cov_uu = (u.T @ u) / float(n_snaps)
        if upsilon_matrix is not None:
            # Blend empirical covariance with analytical prior to prevent rank deficiency
            cov_inv_sample = np.linalg.pinv(cov_uu, rcond=1e-5)
            return 0.5 * (cov_inv_sample + upsilon_matrix)
        return np.linalg.pinv(cov_uu, rcond=1e-5)

    @staticmethod
    def extract_fc2(
        displacements: np.ndarray,
        forces: np.ndarray,
        upsilon_matrix: np.ndarray | None = None,
        use_sample_covariance: bool = False,
    ) -> np.ndarray:
        """
        Computes the full supercell 2nd-order force constant tensor Phi^{(2)}
        via quantum ensemble projection:
            Phi^{(2)} = - Upsilon < u * f^T >
        """
        n_snaps, num_sc, _ = displacements.shape
        u = displacements.reshape(n_snaps, 3 * num_sc)
        f = forces.reshape(n_snaps, 3 * num_sc)

        # Subtract average residual force <f>
        f_centered = f - np.mean(f, axis=0, keepdims=True)

        y_inv = StochasticFCExtractor._resolve_inverse_covariance(
            u, upsilon_matrix, use_sample_covariance
        )

        u_inv = u @ y_inv
        fc2_2d = -(u_inv.T @ f_centered) / float(n_snaps)

        # Enforce transposition symmetry: Phi_{ij} == Phi_{ji}
        fc2_2d = 0.5 * (fc2_2d + fc2_2d.T)

        # Enforce supercell acoustic sum rule (ASR)
        fc2_4d = fc2_2d.reshape(num_sc, 3, num_sc, 3)
        fc2_4d = (
            fc2_4d
            - fc2_4d.mean(axis=2, keepdims=True)
            - fc2_4d.mean(axis=0, keepdims=True)
            + fc2_4d.mean(axis=(0, 2), keepdims=True)
        )

        return fc2_4d

    @staticmethod
    def extract_fc3_compact(
        displacements: np.ndarray,
        forces: np.ndarray,
        fc2_full: np.ndarray,
        ref_sc_indices: list[int],
        upsilon_matrix: np.ndarray | None = None,
        use_sample_covariance: bool = False,
    ) -> np.ndarray:
        """
        Computes the finite-temperature 3rd-order force constants Phi^{(3)} from
        anharmonic residual forces and extracts the compact primitive-cell slice.
        """
        n_snaps, num_sc, _ = displacements.shape
        num_prim = len(ref_sc_indices)
        u = displacements.reshape(n_snaps, 3 * num_sc)
        f = forces.reshape(n_snaps, 3 * num_sc)
        fc2_2d = fc2_full.reshape(3 * num_sc, 3 * num_sc)

        # Residual anharmonic forces: f_res = f - <f> + u @ fc2
        f_res = f - np.mean(f, axis=0, keepdims=True) + (u @ fc2_2d)

        y_inv = StochasticFCExtractor._resolve_inverse_covariance(
            u, upsilon_matrix, use_sample_covariance
        )
        u_inv = u @ y_inv  # Shape: (n_snaps, 3*N_sc)

        # Extract only rows corresponding to primitive basis atoms for axis 0
        prim_dof_indices: list[int] = []
        for sc_idx in ref_sc_indices:
            prim_dof_indices.extend([3 * sc_idx, 3 * sc_idx + 1, 3 * sc_idx + 2])

        u_inv_prim = u_inv[:, prim_dof_indices]  # Shape: (n_snaps, 3*N_prim)

        # Tensor contraction: -1/N * sum_l u_inv_prim[l, p] * u_inv[l, q] * f_res[l, r]
        fc3_compact_flat = (
            -np.einsum("lp,lq,lr->pqr", u_inv_prim, u_inv, f_res, optimize=True)
            / float(n_snaps)
        )

        fc3_compact = fc3_compact_flat.reshape(num_prim, 3, num_sc, 3, num_sc, 3)
        return fc3_compact


__all__ = ["StochasticFCExtractor"]
