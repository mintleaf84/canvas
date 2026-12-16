"""Unfolding consistency checks, complemented by independent analytic regressions.

Runtime checks verify eigenpairs, per-mode reciprocal completeness, fixed-G
trace and partial-channel partition. They are consistency checks, not an
independent proof of the IFC interpolation model or its convergence.
"""
from __future__ import annotations
from typing import Optional, Tuple
import numpy as np
from canvas.constants import EV_AMU_ANG2_TO_THZ


class UnfoldingVerificationSuite:
    """Fail explicitly on violated identities, including defective cells."""

    @classmethod
    def certify(cls, engine,
                q_test_frac: Optional[Tuple[float, float, float]] = (.231, .137, .073),
                tol_herm: float = 1e-4, tol_freq: float = 1e-2,
                tol_weight: float = 1e-7) -> None:
        solver, mapper, projector = engine.solver, engine.mapper, engine.projector
        if solver.gamma_only:
            k_cart = np.zeros(3)
        else:
            q = np.asarray(q_test_frac if q_test_frac is not None else (.231, .137, .073))
            k, _ = mapper.fold_qpoint(q)
            k_cart = k @ mapper.supercell.reciprocal_lattice
        matrix = solver.build_matrix(k_cart)  # solver checks raw Hermiticity
        herm = np.linalg.norm(matrix - matrix.conj().T) / max(np.linalg.norm(matrix), 1e-12)
        if herm > tol_herm:
            raise ValueError(f"Unfolding Hermiticity check failed: {herm:.3e}")
        freqs, vectors = solver.solve(k_cart)
        values = np.sign(freqs) * (freqs / EV_AMU_ANG2_TO_THZ)**2
        residual = np.linalg.norm(matrix @ vectors - vectors * values[None, :]) / max(
            np.linalg.norm(matrix), 1e-12)
        if residual > max(tol_herm, 1e-9):
            raise ValueError(f"Unfolding eigenpair residual failed: {residual:.3e}")
        if not np.allclose(vectors.conj().T @ vectors, np.eye(solver.dim_sc), atol=1e-8):
            raise ValueError("Unfolding eigenvectors are not orthonormal")

        sum_g = np.zeros(solver.dim_sc)
        expected_trace = solver.dim_sc / mapper.multiplicity
        groups = getattr(engine, "atom_groups", None)
        for g in mapper.commensurate_points:
            weights, partial = projector.compute_weights(g, vectors, groups, weight_tol=0)
            if (not np.all(np.isfinite(weights)) or np.min(weights) < -tol_weight
                    or np.max(weights) > 1 + tol_weight):
                raise ValueError("Unfolding spectral weights are outside [0,1]")
            trace_error = abs(np.sum(weights) - expected_trace)
            if trace_error > tol_weight:
                raise ValueError(f"Unfolding fixed-G trace failed: {trace_error:.3e}")
            sum_g += weights
            if groups:
                counts = np.zeros(mapper.num_sc, dtype=int)
                for group in groups:
                    counts[np.unique(group.indices)] += 1
                if np.all(counts == 1) and not np.allclose(
                        np.sum(partial, axis=0), weights, atol=tol_weight, rtol=0):
                    raise ValueError("Unfolding partial-channel partition failed")
        completeness = float(np.max(np.abs(sum_g - 1)))
        if completeness > tol_weight:
            raise ValueError(f"Unfolding per-mode sum_G W=1 failed: {completeness:.3e}")

        # This comparison is an internal consistency test because the pristine
        # reconstruction uses the same primitive IFC solver. Independent chain
        # and multi-basis tests live in tests/test_unfolding.py.
        if solver.prim_solver is not None and not solver.mass_disorder:
            b = mapper.primitive.reciprocal_lattice
            kp = k_cart @ np.linalg.inv(b)
            reference = np.sort(np.concatenate([
                solver.prim_solver.solve_eigenvalues((kp + g) @ b)[0]
                for g in mapper.commensurate_points]))
            discrepancy = np.max(np.abs(reference - freqs))
            if discrepancy > tol_freq:
                raise ValueError(f"Unfolding pristine spectrum consistency failed: {discrepancy:.3e} THz")
        print("Unfolding consistency checks PASSED: eigenpairs, trace, sum_G W=1, channels.")
        if solver.gamma_only:
            print("Gamma-only Hessian: finite-K dispersion has not been certified.")
