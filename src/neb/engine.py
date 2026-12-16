"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.neb.engine
Author: CANVAS Core Development Team

File Capabilities & Features:
=============================
1. Unified NEB State-Transition Execution Engine:
   - Orchestrates path initialization (MIC Linear / IDPP with selective constraints),
     energy/force evaluation, force decomposition, and multi-replica optimization.
   - Couples external NEBForceEngine and NEBFIREOptimizer modules into a robust relaxation loop.

2. Physically Rigorous Convergence Auditing & Selective Dynamics:
   - Assesses convergence strictly using perpendicular true physical forces on regular
     images and climbing forces on the transition state.
   - Strictly zeroes out forces and velocities on frozen substrate atoms (selective_mask).

3. Fault-Tolerant Checkpoint State Machine & Automated Post-Processing:
   - Persists band trajectories, energies, forces, and optimizer velocities atomically
     to checkpoint.json, enabling instant zero-loss recovery from interruptions.
   - Automatically serializes transition state POSCARs, Extended XYZ movies, ASCII
     MEP profiles, and triggers TS vibrational frequency analysis upon convergence.

Mathematical & Physical Formulations:
=====================================
1. Residual Force Convergence Norm (ASE / CANVAS Standard):
   For regular image k:    f_norm_k = max_i || F_{k, i}^perp ||_2
   For climbing image CI:  f_norm_CI = max_i || F_{CI, i}^NEB ||_2
   Convergence condition:  max_{k in intermediates} (f_norm_k) < force_tol

2. Effective Activation Barriers:
   E_a^f = max(E_k) - E_IS
   E_a^r = max(E_k) - E_FS
   dE_rxn = E_FS - E_IS
"""

from __future__ import annotations

from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from canvas.core.geometry import cell_with_pbc
from canvas.core.structure import Structure
from canvas.io.plot_config import cast_plot_value
from canvas.io.checkpoint import calculation_identity, validate_checkpoint_identity
from canvas.io.checkpoint import resolve_checkpoint_read_path
from canvas.io.checkpoint import (
    atomic_dump_json,
    load_checkpoint,
    reconstruct_structure,
    sanitize_for_json,
)
from canvas.neb.analysis import TSVibrationalAnalyzer
from canvas.neb.interpolator import NEBInterpolator
from canvas.neb.optimizer import NEBFIREOptimizer, NEBQuickMinOptimizer
from canvas.neb.path import NEBEndpointLoader, NEBForceEngine
from canvas.neb.plotter import NEBPlotter
from canvas.neb.result import NEBResult
from canvas.neb.schema import resolve_neb_params
from canvas.potentials.capabilities import check_applicability


class NEBEngine:
    """
    High-performance Nudged Elastic Band transition path calculation engine supporting
    CI-NEB, IDPP interpolation, selective dynamics, optimizer switching, and CHECKPOINT recovery.
    """

    def __init__(
        self,
        struct: Structure,
        potential: Any,
        params: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        merged_params = (params or {}).copy()
        merged_params.update(kwargs)
        self._auto_plot = cast_plot_value("auto_plot", merged_params.get("auto_plot", True))
        from canvas.core.execution import validate_execution_support

        self._batch_size = validate_execution_support(merged_params, "neb")["inference_batch"]
        if self._batch_size > 1 and not callable(getattr(potential, "compute_batch", None)):
            raise ValueError("Batched NEB requires potential.compute_batch")
        self.params: Dict[str, Any] = resolve_neb_params(merged_params)

        final_struct_obj = self.params.get("final_structure", None)
        if final_struct_obj is None:
            raise ValueError("[NEBEngine] Missing required parameter 'final_structure'.")

        self.potential: Any = potential
        check_applicability(potential, "neb")
        self.use_mic: bool = bool(self.params["use_mic"])

        # 1. Align, apply AtomSelector/selective_mask, and unwrap endpoints under MIC
        self.initial_structure, self.final_structure = NEBEndpointLoader.load_and_unwrap(
            initial_input=struct,
            final_input=final_struct_obj,
            use_mic=self.use_mic,
            params=self.params,
        )

        self.n_images: int = int(self.params["n_images"])
        self.spring_k: float = float(self.params["spring_constant"])
        self.climbing_image: bool = bool(self.params["climb_image"])
        self.climb_force_threshold: float = float(self.params["climb_threshold"])
        self.climb_min_iters: int = int(self.params["climb_min_iters"])
        self.force_tol: float = float(self.params["force_tol"])
        self.max_iters: int = int(self.params["max_iters"])
        self.max_step: float = float(self.params["max_step"])
        self.interp_method: str = str(self.params["interp_method"])
        self.optimizer_type: str = str(self.params["optimizer_type"])
        self.output_prefix: str = str(self.params["output_prefix"])
        self.print_interval: int = int(self.params["print_interval"])
        self.resume_calc: bool = bool(self.params["resume_calc"])
        self.run_vibrational: bool = bool(self.params["run_vibrational"])

        # Output paths
        prefix = self.output_prefix.strip()
        custom_rep = self.params.get("output_report")
        custom_plt = self.params.get("output_plot")
        self.dat_file = Path(f"{prefix}_mep.dat")
        self.rep_file = Path(custom_rep or f"{prefix}_report.txt")
        self.xyz_file = Path(f"{prefix}_trajectory.extxyz")
        self.pdf_file = Path(custom_plt or f"{prefix}_mep.pdf")
        self.summary_file = Path(f"{prefix}_summary.pdf")
        self.ts_poscar_file = Path(f"{prefix}_ts_poscar.vasp")
        self.checkpoint_file = Path(self.params.get("checkpoint_file", "checkpoint.json"))

        # 2. Instantiate decoupled Force Engine and Optimizer
        self.force_engine = NEBForceEngine(
            spring_constant=self.spring_k,
            climbing_image=self.climbing_image,
            adaptive_springs=bool(self.params["adaptive_springs"]),
            k_min=float(self.params["spring_k_min"]),
            k_max=float(self.params["spring_k_max"]),
        )

        opt_cls = NEBQuickMinOptimizer if self.optimizer_type == "quickmin" else NEBFIREOptimizer
        self.optimizer = opt_cls(
            n_images=self.n_images,
            num_atoms=self.initial_structure.num_atoms,
            dt_init=float(self.params["dt_init"]),
            dt_max=float(self.params["dt_max"]),
            dt_min=float(self.params["dt_min"]),
            max_step=self.max_step,
        )

        # Discretized path state storage
        self.start_step: int = 1
        self.all_structures: List[Structure] = []
        self.energies: np.ndarray = np.zeros(self.n_images + 2, dtype=np.float64)
        self.true_forces: List[np.ndarray] = [
            np.zeros((self.initial_structure.num_atoms, 3)) for _ in range(self.n_images + 2)
        ]
        self.perp_forces: List[np.ndarray] = [
            np.zeros((self.initial_structure.num_atoms, 3)) for _ in range(self.n_images)
        ]
        self.projected_forces: List[np.ndarray] = [
            np.zeros((self.initial_structure.num_atoms, 3)) for _ in range(self.n_images)
        ]
        self.tangents: List[np.ndarray] = [
            np.zeros((self.initial_structure.num_atoms, 3)) for _ in range(self.n_images)
        ]
        self.climbing_index: int = -1

        self._run_identity = calculation_identity(
            [self.initial_structure, self.final_structure],
            self.potential,
            self.params,
            type(self).__name__,
        )

        # 3. Checkpoint state machine resolution
        checkpoint_path = (
            resolve_checkpoint_read_path(
                self.checkpoint_file, legacy_names=("CHECKPOINT.json",)
            ) if self.resume_calc else self.checkpoint_file
        )
        if self.resume_calc and checkpoint_path.is_file():
            ckpt = load_checkpoint(checkpoint_path)
            if ckpt:
                validate_checkpoint_identity(ckpt, self._run_identity)
            if ckpt and ckpt.get("task_type") == "neb":
                comp_step = int(ckpt.get("completed_step", 0))
                self.start_step = comp_step + 1
                st_state = ckpt.get("engine_state", {})

                raw_structs = ckpt.get("path_structures", [])
                if raw_structs and len(raw_structs) == self.n_images + 2:
                    self.all_structures = [reconstruct_structure(s) for s in raw_structs]
                else:
                    self.all_structures = []

                if "energies" in st_state:
                    self.energies = np.array(st_state["energies"], dtype=np.float64)
                if "true_forces" in st_state:
                    self.true_forces = [np.array(f, dtype=np.float64) for f in st_state["true_forces"]]
                if "climbing_index" in st_state:
                    self.climbing_index = int(st_state["climbing_index"])

                optimizer_state = st_state.get("optimizer_state", {})
                if optimizer_state:
                    self.optimizer.load_state_dict(optimizer_state)

                sys.stdout.write(
                    f"\n>>> [NEBEngine] Resuming calculation from iteration {self.start_step} "
                    f"(Checkpoint: '{self.checkpoint_file.name}').\n"
                )
                sys.stdout.flush()

    def _evaluate_structure(self, structure: Structure) -> Tuple[float, np.ndarray]:
        """
        Evaluates potential energy and Cartesian atomic forces for an image,
        strictly zeroing out forces on frozen degrees of freedom (selective_mask).
        """
        f: np.ndarray
        e: float

        if hasattr(self.potential, "compute"):
            res = self.potential.compute(structure)
            if isinstance(res, (tuple, list)):
                e = float(res[0])
                f = np.asarray(res[1], dtype=np.float64)
            else:
                e = float(res.energy)
                f = np.asarray(res.forces, dtype=np.float64)
        elif hasattr(self.potential, "get_potential_energy") and hasattr(self.potential, "get_forces"):
            e = float(self.potential.get_potential_energy(structure))
            f = np.asarray(self.potential.get_forces(structure), dtype=np.float64)
        else:
            raise NotImplementedError("[NEBEngine] Potential adapter must expose .compute(struct).")

        if structure.selective_mask is not None:
            f = np.where(structure.selective_mask, f, 0.0)

        return e, f

    def _initialize_path(self) -> None:
        """Generates initial path replicas via MIC-compliant linear or IDPP interpolation."""
        if self.all_structures and len(self.all_structures) == self.n_images + 2:
            print(">>> [NEBEngine] Restored path structures from checkpoint. Skipping interpolation.")
            return

        print(f">>> [NEBEngine] Generating {self.n_images} intermediate replicas via '{self.interp_method}'...")
        mask = self.initial_structure.selective_mask
        intermediates = NEBInterpolator.interpolate(
            initial=self.initial_structure,
            final=self.final_structure,
            n_images=self.n_images,
            method=self.interp_method,
            use_mic=self.use_mic,
            max_iters=int(self.params.get("idpp_max_iters", 300)),
            tol=float(self.params.get("idpp_tol", 1e-4)),
            step_size=float(self.params.get("idpp_step_size", 0.05)),
        )

        for st in intermediates:
            if mask is not None and st.selective_mask is None:
                st.selective_mask = mask.copy()

        self.all_structures = [self.initial_structure] + intermediates + [self.final_structure]

        print(">>> [NEBEngine] Evaluating stationary endpoint ground states...")
        e_is, f_is = self._evaluate_structure(self.all_structures[0])
        e_fs, f_fs = self._evaluate_structure(self.all_structures[-1])

        self.energies[0] = e_is
        self.true_forces[0] = f_is
        self.energies[-1] = e_fs
        self.true_forces[-1] = f_fs

        self._evaluate_interior()

    def _evaluate_interior(self):
        """Evaluate independent replicas before advancing any path coordinates."""
        size = self._batch_size
        for start in range(1, self.n_images + 1, size):
            cells = self.all_structures[start:min(start + size, self.n_images + 1)]
            if size == 1:
                values = [self._evaluate_structure(cells[0])]
            else:
                values = self.potential.compute_batch(cells, compute_stress=False)
                if len(values) != len(cells):
                    raise ValueError("Incomplete NEB image batch")
            for k, result in enumerate(values, start):
                force = np.asarray(result[1], dtype=float)
                if (
                    force.shape != (len(self.all_structures[k]), 3)
                    or not np.isfinite(force).all()
                    or not np.isfinite(result[0])
                ):
                    raise ValueError(f"Invalid energy or forces for NEB image {k}")
                mask = self.all_structures[k].selective_mask
                self.energies[k] = float(result[0])
                self.true_forces[k] = np.where(mask, force, 0.0) if mask is not None else force

    def _compute_reaction_coordinates(self) -> np.ndarray:
        """Computes cumulative Cartesian reaction path distance across images under MIC."""
        coords = np.zeros(len(self.all_structures), dtype=np.float64)
        lat = (
            cell_with_pbc(self.initial_structure.lattice, self.initial_structure.pbc)
            if self.use_mic
            else None
        )
        inv_lat = np.linalg.inv(lat) if lat is not None else None
        mask = self.initial_structure.selective_mask

        for i in range(1, len(self.all_structures)):
            dr = NEBForceEngine._mic_displacement(
                self.all_structures[i].cartesian_coords,
                self.all_structures[i - 1].cartesian_coords,
                lat,
                inv_lat,
                mask,
            )
            step_dist = float(np.sqrt(np.sum(dr ** 2)))
            coords[i] = coords[i - 1] + step_dist
        return coords

    def _save_checkpoint(self, step: int, status: str) -> None:
        """Saves current calculation state atomically to checkpoint.json."""
        payload = {
            "calculation_identity": self._run_identity,
            "canvas_version": "0.1.0",
            "task_type": "neb",
            "status": status,
            "completed_step": step,
            "total_steps": self.max_iters,
            "path_structures": [sanitize_for_json(st) for st in self.all_structures],
            "engine_state": {
                "energies": self.energies.tolist(),
                "true_forces": [f.tolist() for f in self.true_forces],
                "climbing_index": int(self.climbing_index),
                "optimizer_state": self.optimizer.state_dict(),
            },
        }
        atomic_dump_json(payload, self.checkpoint_file)

    def _audit_path(self, coords, lattice, mask, iteration):
        """Project the current path and measure its physical convergence force."""
        _, unclimbed, _ = self.force_engine.project_forces(
            coords, self.energies, self.true_forces, climbing_active=False,
            lattice=lattice, selective_mask=mask,
        )
        max_perp = max(float(np.max(np.linalg.norm(force, axis=1))) for force in unclimbed)
        climbing = self.climbing_image and (
            max_perp < self.climb_force_threshold or iteration > self.climb_min_iters
        )
        self.projected_forces, self.perp_forces, self.climbing_index = (
            self.force_engine.project_forces(
                coords, self.energies, self.true_forces, climbing_active=climbing,
                lattice=lattice, selective_mask=mask,
            )
        )
        self.tangents = self.force_engine.evaluate_tangents(
            coords, self.energies, lattice=lattice, selective_mask=mask,
        )
        residual = max(
            float(np.max(np.linalg.norm(
                self.projected_forces[i]
                if climbing and i + 1 == self.climbing_index else force,
                axis=1,
            )))
            for i, force in enumerate(self.perp_forces)
        )
        return climbing, residual

    def run(self) -> NEBResult:
        """
        Executes the iterative NEB path optimization cycle using FIRE or QuickMin dynamics.
        """
        start_time = time.time()
        self._initialize_path()

        coords_list = [struct.cartesian_coords.copy() for struct in self.all_structures]
        lat = (
            cell_with_pbc(self.initial_structure.lattice, self.initial_structure.pbc)
            if self.use_mic
            else None
        )
        mask = self.initial_structure.selective_mask

        w = 80
        sep = "=" * w
        d_sep = "-" * w

        sys.stdout.write(f"\n{sep}\n")
        sys.stdout.write(
            f"  CANVAS CLIMBING IMAGE NUDGED ELASTIC BAND (CI-NEB) ENGINE\n"
            f"  Intermediate Images   : {self.n_images} (Total Chain: {self.n_images + 2})\n"
            f"  Climbing Image (CI)   : {self.climbing_image} (Threshold: {self.climb_force_threshold} eV/Å, Warmup: {self.climb_min_iters})\n"
            f"  Spring Constant (k)   : {self.spring_k:.2f} eV/Å² (Adaptive: {self.params['adaptive_springs']})\n"
            f"  Convergence Threshold : {self.force_tol:.4f} eV/Å (Evaluated on physical F_perp / F_CI)\n"
            f"  Displacement Cap      : {self.max_step:.3f} Å/step\n"
            f"  Optimizer Algorithm   : {self.optimizer_type.upper()}\n"
            f"  Checkpoint File       : {self.checkpoint_file.name}\n"
        )
        sys.stdout.write(f"{sep}\n")
        sys.stdout.write(
            f" {'Iter':>5} | {'Max |F_conv|':^16} | {'E_TS (eV)':^14} | "
            f"{'Barrier (eV)':^15} | {'CI':^5} | {'dt (fs)':^7}\n"
        )
        sys.stdout.write(f"{d_sep}\n")
        sys.stdout.flush()

        last_iteration = self.start_step - 1
        is_converged = False
        if last_iteration:
            _, residual = self._audit_path(coords_list, lat, mask, last_iteration)
            is_converged = residual < self.force_tol

        for iteration in range(self.start_step, self.max_iters + 1):
            if is_converged:
                break
            last_iteration = iteration
            climbing_active, max_conv_f = self._audit_path(coords_list, lat, mask, iteration)

            e_ts = float(self.energies[self.climbing_index])
            barrier = float(max(0.0, e_ts - self.energies[0]))
            ci_str = f"#{self.climbing_index}" if climbing_active else "OFF"
            dt_curr = float(getattr(self.optimizer.solver, "dt", 0.0))

            if iteration % self.print_interval == 0 or iteration == 1 or max_conv_f < self.force_tol:
                sys.stdout.write(
                    f" {iteration:5d} | {max_conv_f:16.5e} | {e_ts:14.5f} | "
                    f"{barrier:15.5f} | {ci_str:^5} | {dt_curr:7.3f}\n"
                )
                sys.stdout.flush()

            # Check convergence exit
            if max_conv_f < self.force_tol:
                is_converged = True
                sys.stdout.write(
                    f"{d_sep}\n"
                    f"  STATUS: CONVERGED TO MINIMUM ENERGY PATH WITHIN FORCE TOLERANCE ({max_conv_f:.5e} < {self.force_tol})\n"
                )
                sys.stdout.flush()
                break

            # 5. Advance kinematics with MaxStep displacement limits and selective pinning
            coords_list = self.optimizer.step(coords_list, self.projected_forces, selective_mask=mask)

            # 6. Update structures and evaluate new potential energies and true forces
            for k in range(1, self.n_images + 1):
                self.all_structures[k].cartesian_coords = coords_list[k].copy()
                if mask is not None:
                    self.all_structures[k].selective_mask = mask.copy()
            self._evaluate_interior()

            # Periodic checkpoint dump
            if iteration % 10 == 0:
                self._save_checkpoint(iteration, status="running")

        # A budget-limited last step can update the actual path. Recompute the
        # projected forces at that final geometry, including on replay.
        climbing_active, final_max_force = self._audit_path(
            coords_list, lat, mask, max(1, last_iteration),
        )
        is_converged = final_max_force < self.force_tol

        total_time = float(time.time() - start_time)
        if not is_converged:
            sys.stdout.write(
                f"{d_sep}\n"
                f"  STATUS: MAXIMUM ITERATION LIMIT REACHED WITHOUT FULL CONVERGENCE "
                f"(Final max |F| = {final_max_force:.5e} eV/Å)\n"
            )
            sys.stdout.flush()

        sys.stdout.write(
            f"  Total Wall Time        : {total_time:.2f} s\n"
            f"  Final Force Norm (max) : {final_max_force:.5e} eV/Å\n"
            f"{sep}\n\n"
        )
        sys.stdout.flush()

        # Compile final results container
        rxn_coords = self._compute_reaction_coordinates()
        forward_barrier = float(np.max(self.energies) - self.energies[0])
        reverse_barrier = float(np.max(self.energies) - self.energies[-1])
        reaction_energy = float(self.energies[-1] - self.energies[0])

        result = NEBResult(
            path_structures=self.all_structures,
            reaction_coordinates=rxn_coords,
            energies=self.energies.copy(),
            projected_forces=self.projected_forces.copy(),
            true_forces=self.true_forces.copy(),
            perp_forces=self.perp_forces.copy(),
            tangents=self.tangents.copy(),
            climbing_index=int(self.climbing_index),
            climbing_active=bool(climbing_active),
            forward_barrier=forward_barrier,
            reverse_barrier=reverse_barrier,
            reaction_energy=reaction_energy,
            fmax=self.force_tol,
            is_converged=bool(is_converged),
        )

        self._save_checkpoint(last_iteration, status="completed" if is_converged else "running")
        self._write_output_files(result)
        return result

    def _write_output_files(self, result: NEBResult) -> None:
        """Serializes output deliverables: TS POSCAR, ExtXYZ trajectory, MEP table, report, and plots."""
        prefix = self.output_prefix.strip()

        # 1. Transition State POSCAR
        result.save_transition_state_poscar(filename=str(self.ts_poscar_file))

        # 2. Animation Trajectory
        result.save_trajectory(filename=str(self.xyz_file))

        # 3. ASCII MEP Profile Data Table
        result.save_dat(filename=str(self.dat_file))

        # 4. Formatted Diagnostic Text Report
        result.save_report(filename=str(self.rep_file))

        # 5. Optional Vibrational Analysis
        if self.run_vibrational and result.is_converged:
            sys.stdout.write("\n>>> [NEBEngine] Triggering post-transition-state vibrational analysis...\n")
            sys.stdout.flush()
            analyzer = TSVibrationalAnalyzer(
                potential=self.potential,
                step_size=float(self.params["vib_step_size"]),
                freq_cutoff_thz=float(self.params["freq_cutoff_thz"]),
                params=self.params,
            )
            analyzer.analyze_transition_state(
                neb_result=result,
                temperatures=np.linspace(300.0, 1000.0, 8),
                output_prefix=prefix,
            )

        # 6. Publication Graphics
        if not self._auto_plot:
            return
        try:
            plotter = NEBPlotter(result)
            plotter.plot_mep(
                filename=str(self.pdf_file),
                spline_method=str(self.params["spline_method"]),
            )
            plotter.plot_summary(
                filename=str(self.summary_file),
                spline_method=str(self.params["spline_method"]),
            )
        except Exception as e:
            sys.stderr.write(f"[!] [NEBEngine] Auto-plotting skipped due to error: {e}\n")
            sys.stderr.flush()


__all__ = ["NEBEngine"]
