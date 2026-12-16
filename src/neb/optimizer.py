"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.neb.optimizer
Author: CANVAS Core Development Team

File Capabilities & Features:
=============================
1. Coupled Multi-Replica Kinematic Relaxer (FIRE & QuickMin):
   - Integrates non-conservative NEB force fields simultaneously across all intermediate images.
   - Supports both Fast Inertial Relaxation Engine ('fire') and damped velocity projection
     ('quickmin') algorithms under a unified API.
   - Encapsulates multi-image velocity steering and negative-power quenching.

2. Direction-Preserving Displacement Truncation (MaxStep):
   - Enforces strict upper bounds on atomic displacement per step to prevent physical blowup.
   - Scales the velocity and displacement vector uniformly without twisting the search direction.

3. Selective Dynamics Subspace Pinning & Checkpoint Serialization:
   - Strictly zeroes out velocities and forces on frozen degrees of freedom (selective_mask == False)
     and anchors frozen coordinates to stationary endpoint references.
   - Exposes state_dict() and load_state_dict() for exact dynamical state recovery across
     checkpoint.json restarts.

Mathematical & Physical Formulations:
=====================================
1. Instantaneous Multi-Image Power:
   P = sum_{k=1}^N sum_{i=1}^{N_atoms} F_{k, i} . v_{k, i}

2. FIRE Semi-Implicit Velocity Steering & Acceleration:
   v <- v + dt * F
   v <- (1 - alpha) * v + alpha * (F / ||F||) * ||v||

3. QuickMin Damped Velocity Projection:
   If P > 0:  v <- ((v . F) / (F . F)) * F + dt * F
   If P <= 0: v <- dt * F

4. Direction-Preserving Step Truncation:
   dr = dt * v
   If max_{k,i} ||dr_{k,i}||_2 > max_step:
       dr <- dr * (max_step / max_{k,i} ||dr_{k,i}||_2)
       v  <- dr / dt
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
import numpy as np

from canvas.relax.solvers import FireSolver


class _QuickMinSolverProxy:
    """
    Lightweight proxy exposing a `.dt` attribute and `.reset()` method so that
    `optimizer.solver.dt` remains 100% compatible when `optimizer_type='quickmin'`.
    """

    def __init__(self, dt_init: float = 0.10) -> None:
        self.dt_init = float(dt_init)
        self.dt = float(dt_init)

    def reset(self) -> None:
        self.dt = self.dt_init


class NEBFIREOptimizer:
    """
    Relaxes coupled multi-replica NEB trajectories using either FIRE dynamics
    or QuickMin velocity projection, enforcing per-atom displacement caps and
    selective dynamics constraints.
    """

    def __init__(
        self,
        n_images: int,
        num_atoms: int,
        dt_init: float = 0.10,
        dt_max: float = 0.40,
        dt_min: float = 0.005,
        n_min: int = 5,
        f_inc: float = 1.10,
        f_dec: float = 0.50,
        alpha_start: float = 0.25,
        f_alpha: float = 0.99,
        max_step: float = 0.10,
        optimizer_type: str = "fire",
    ) -> None:
        self.n_images = int(n_images)
        self.num_atoms = int(num_atoms)
        self.dt_init = float(dt_init)
        self.dt_max = float(dt_max)
        self.dt_min = float(dt_min)
        self.n_min = int(n_min)
        self.f_inc = float(f_inc)
        self.f_dec = float(f_dec)
        self.alpha_start = float(alpha_start)
        self.f_alpha = float(f_alpha)
        self.max_step = float(max_step)
        self.optimizer_type = str(optimizer_type).strip().lower()

        if self.optimizer_type == "quickmin":
            self.solver: Any = _QuickMinSolverProxy(dt_init=self.dt_init)
        else:
            self.solver = FireSolver(
                dt_init=self.dt_init,
                dt_max=self.dt_max,
                dt_min=self.dt_min,
                n_min=self.n_min,
                f_inc=self.f_inc,
                f_dec=self.f_dec,
                alpha_init=self.alpha_start,
                f_alpha=self.f_alpha,
            )

        # Coupled velocity tensor: shape (n_images, num_atoms, 3)
        self.velocities = np.zeros((self.n_images, self.num_atoms, 3), dtype=np.float64)

    def reset(self) -> None:
        """Resets the internal dynamical solver parameters and zeroes velocities."""
        self.solver.reset()
        self.velocities.fill(0.0)

    def _step_quickmin(
        self,
        r_stack: np.ndarray,
        f_stack: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Executes a single coupled multi-replica QuickMin damped projection step
        with direction-preserving maximum displacement truncation.
        """
        dt = float(self.solver.dt)
        v = self.velocities.copy()

        # Global instantaneous power across the elastic band: P = F . v
        power = float(np.sum(f_stack * v))
        f_norm_sq = float(np.sum(f_stack * f_stack))

        if power > 0.0 and f_norm_sq > 1e-24:
            # Project velocity strictly along the composite force vector
            v = (power / f_norm_sq) * f_stack
        else:
            # Quench velocity upon encountering an uphill/negative-power step
            v.fill(0.0)

        # Semi-implicit Euler velocity update
        v = v + dt * f_stack
        dr = dt * v

        # Direction-preserving per-atom displacement cap across all images
        atom_disp_norms = np.linalg.norm(dr, axis=-1)  # shape: (n_images, num_atoms)
        max_disp = float(np.max(atom_disp_norms)) if atom_disp_norms.size > 0 else 0.0
        if max_disp > self.max_step and max_disp > 1e-16:
            scale = self.max_step / max_disp
            dr = dr * scale
            v = dr / max(dt, 1e-12)

        r_next = r_stack + dr
        return r_next, v

    def step(
        self,
        coords: List[np.ndarray],
        projected_forces: List[np.ndarray],
        selective_mask: Optional[np.ndarray] = None,
    ) -> List[np.ndarray]:
        """
        Advances Cartesian coordinates of all intermediate images by a single dynamical step.

        Parameters
        ----------
        coords : List[np.ndarray]
            Current coordinates of all images [0, ..., N+1].
        projected_forces : List[np.ndarray]
            Projected NEB forces for intermediate images [1, ..., N].
        selective_mask : Optional[np.ndarray], default=None
            Boolean mobility mask of shape (num_atoms, 3). Frozen degrees of freedom
            are strictly pinned to coords[0].

        Returns
        -------
        List[np.ndarray]
            Updated coordinates of all images [0, ..., N+1] (endpoints remain rigid).
        """
        # Intermediate configurations: shape (n_images, num_atoms, 3)
        r_stack = np.array(coords[1:-1], dtype=np.float64)
        f_stack = np.array(projected_forces, dtype=np.float64)

        if selective_mask is not None:
            mask_3d = np.broadcast_to(
                np.asarray(selective_mask, dtype=bool)[np.newaxis, :, :],
                r_stack.shape,
            )
            f_stack = np.where(mask_3d, f_stack, 0.0)
            self.velocities = np.where(mask_3d, self.velocities, 0.0)
        else:
            mask_3d = None

        if self.optimizer_type == "quickmin":
            r_next, self.velocities = self._step_quickmin(r_stack, f_stack)
        else:
            # Step forward using the core FireSolver with direction-preserving step clipping
            r_next, self.velocities = self.solver.step(
                x=r_stack,
                v=self.velocities,
                f=f_stack,
                max_step_norm=self.max_step,
            )

        if mask_3d is not None:
            r_pinned = np.broadcast_to(coords[0][np.newaxis, :, :], r_next.shape)
            r_next = np.where(mask_3d, r_next, r_pinned)
            self.velocities = np.where(mask_3d, self.velocities, 0.0)

        # Reconstruct full path with fixed endpoints
        updated_coords = [coords[0].copy()]
        for k in range(self.n_images):
            updated_coords.append(r_next[k].copy())
        updated_coords.append(coords[-1].copy())

        return updated_coords

    def state_dict(self) -> Dict[str, Any]:
        """Exports dynamical optimizer state for checkpoint.json serialization."""
        state: Dict[str, Any] = {
            "optimizer_type": self.optimizer_type,
            "velocities": self.velocities.tolist(),
            "dt": float(getattr(self.solver, "dt", self.dt_init)),
        }
        if hasattr(self.solver, "alpha"):
            state["alpha"] = float(self.solver.alpha)
        if hasattr(self.solver, "n_pos"):
            state["n_pos"] = int(self.solver.n_pos)
        return state

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        """Restores dynamical optimizer state from checkpoint.json."""
        if not state:
            return
        if "velocities" in state:
            vel_arr = np.array(state["velocities"], dtype=np.float64)
            if vel_arr.shape == self.velocities.shape:
                self.velocities = vel_arr
        if "dt" in state and hasattr(self.solver, "dt"):
            self.solver.dt = float(state["dt"])
        if "alpha" in state and hasattr(self.solver, "alpha"):
            self.solver.alpha = float(state["alpha"])
        if "n_pos" in state and hasattr(self.solver, "n_pos"):
            self.solver.n_pos = int(state["n_pos"])


class NEBQuickMinOptimizer(NEBFIREOptimizer):
    """
    Convenience subclass pre-configured with optimizer_type='quickmin'.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs["optimizer_type"] = "quickmin"
        super().__init__(*args, **kwargs)


from typing import Tuple

__all__ = ["NEBFIREOptimizer", "NEBQuickMinOptimizer"]