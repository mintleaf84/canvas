"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.mc.tempering
Author: CANVAS Core Development Team

================================================================================
MODULE FUNCTIONALITY & ARCHITECTURAL HIGHLIGHTS:
================================================================================
1. Parallel Tempering (Replica Exchange Monte Carlo, REMC):
   - Establishes an ensemble of M non-interacting canonical replicas across
     a geometric temperature ladder spanning [T_min, T_max].
   - Assigns statistically independent pseudo-random number generator (RNG)
     streams to each individual replica to eliminate cross-thread correlation.
   - Preserves exact microscopic reversibility within each replica by enforcing
     symmetric proposal kinetics (Scheme A Kawasaki / Global exchanges).

2. Generalized Detailed Balance Replica Exchanges:
   - Proposes adjacent replica configuration swaps at periodic intervals:
         Delta_{ij} = (beta_i - beta_j) * (E_i - E_j)
         P_acc(swap) = min(1.0, exp(Delta_{ij}))
   - Alternates even-odd pairing parity (0-1, 2-3 vs 1-2, 3-4) to eliminate
     directional diffusion bias across the thermal ladder.

3. Rigorous Ergodicity Diagnostics (Walker Round-Trip Tracking):
   - Implements persistent Walker ID tracking to monitor the spatial diffusion
     of configurations across temperature space.
   - Measures complete round-trip traversals (T_min -> T_max -> T_min) for each
     walker to diagnose thermal bottlenecking or configuration freeze-out.

4. Resilient Trajectory Streaming & Fault Tolerance:
   - Traps SIGINT / KeyboardInterrupt gracefully and serializes complete
     replica histories, exchange matrices, and optimal structures into MCResult.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from canvas.constants import KB_EV_PER_KELVIN as BOLTZMANN_EV_PER_K
from canvas.core.structure import Structure
from canvas.mc.engine import MCEngine
from canvas.mc.result import MCResult
from canvas.mc.schema import MCParams, resolve_mc_params
from canvas.potentials.base import BasePotential


class ParallelTempering:
    """
    Industrial-grade Parallel Tempering (REMC) coordinator featuring independent
    RNG streams, symmetric proposal kinetics, and walker round-trip diagnostics.
    """

    def __init__(
        self,
        struct: Structure,
        potential: BasePotential,
        params: Optional[Union[Dict[str, Any], MCParams]] = None,
    ) -> None:
        """
        Initializes the Parallel Tempering coordinator engine.

        Args:
            struct (Structure): Reference atomic structure.
            potential (BasePotential): Potential energy calculator.
            params (Optional[Union[Dict[str, Any], MCParams]]): Configuration parameters.
        """
        self.base_structure: Structure = struct.copy()
        self.potential: BasePotential = potential
        self.params: MCParams = resolve_mc_params(params)

        self.num_replicas: int = max(2, self.params.tempering_replicas)
        self.swap_interval: int = max(1, self.params.tempering_swap_interval)
        self.temperatures: np.ndarray = self._initialize_temperature_ladder()

        master_seed = self.params.seed if self.params.seed is not None else int(time.time())
        self.master_rng: np.random.Generator = np.random.default_rng(master_seed)

        # Allocate independent RNG stream to each temperature replica
        self.replica_rngs: List[np.random.Generator] = [
            np.random.default_rng(master_seed + 1000 + i) for i in range(self.num_replicas)
        ]

        # Base worker engine for energy evaluations and topology
        self._worker_engine = MCEngine(struct, potential, self.params)
        self.neighbor_pairs: List[Tuple[int, int]] = self._worker_engine.neighbor_pairs
        self.num_atoms: int = struct.num_atoms

        # Initialize replica state tracking
        self.structures: List[Structure] = [struct.copy() for _ in range(self.num_replicas)]
        self.energies: np.ndarray = np.zeros(self.num_replicas, dtype=np.float64)

        for i in range(self.num_replicas):
            self.energies[i] = self._worker_engine._evaluate_energy(self.structures[i])

        self.global_lowest_structure: Structure = self.structures[0].copy()
        self.global_lowest_energy: float = float(np.min(self.energies))
        self.initial_energy: float = float(self.energies[0])
        self.global_lowest_temperature: float = float(
            self.temperatures[int(np.argmin(self.energies))]
        )

        # Walker round-trip ergodicity tracking
        # walker_ids[node_idx] stores the unique walker ID currently residing at temperature node
        self.walker_ids: List[int] = list(range(self.num_replicas))
        # Walker state: 0 has not visited T_min; +1 heads to T_max;
        # -1 returns to T_min after an observed cold-to-hot traversal.
        self.walker_direction: List[int] = [1 if i == 0 else 0 for i in range(self.num_replicas)]
        self.walker_round_trips: np.ndarray = np.zeros(self.num_replicas, dtype=np.int64)

        # Per-interface exchange tracking (between level i and i + 1)
        self.interface_proposed: np.ndarray = np.zeros(self.num_replicas - 1, dtype=np.int64)
        self.interface_accepted: np.ndarray = np.zeros(self.num_replicas - 1, dtype=np.int64)

    def _initialize_temperature_ladder(self) -> np.ndarray:
        """Constructs geometric temperature ladder between T_final and T_init."""
        if self.params.tempering_temperatures and len(self.params.tempering_temperatures) >= 2:
            temps = sorted(list(self.params.tempering_temperatures))
            self.num_replicas = len(temps)
            return np.array(temps, dtype=np.float64)

        t_min = min(self.params.temperature_k, self.params.initial_temperature_k)
        t_max = max(self.params.temperature_k, self.params.initial_temperature_k)
        if t_min <= 0.0:
            t_min = 100.0

        return np.geomspace(t_min, t_max, num=self.num_replicas)

    def _select_replica_swap_pair(self, r_idx: int) -> Tuple[int, int]:
        """
        Selects two site indices using Scheme A (symmetric proposal) via the replica's
        dedicated independent RNG stream.
        """
        rng = self.replica_rngs[r_idx]
        is_global = False

        if self.params.swap_mode == "random":
            is_global = True
        elif self.params.swap_mode == "hybrid":
            is_global = bool(rng.random() < self.params.hybrid_ratio)
        elif self.params.swap_mode == "neighbor":
            is_global = False

        if not is_global and len(self.neighbor_pairs) > 0:
            pair_idx = rng.integers(0, len(self.neighbor_pairs))
            return self.neighbor_pairs[pair_idx]

        idx_a, idx_b = rng.choice(self.num_atoms, size=2, replace=False)
        return int(idx_a), int(idx_b)

    def _attempt_replica_swap(self, i: int, j: int) -> bool:
        """
        Attempts Metropolis replica exchange between temperature levels i and j:
            Delta = (beta_i - beta_j) * (E_i - E_j)
            P_acc = min(1.0, exp(Delta))
        """
        self.interface_proposed[i] += 1
        beta_i = 1.0 / (BOLTZMANN_EV_PER_K * self.temperatures[i])
        beta_j = 1.0 / (BOLTZMANN_EV_PER_K * self.temperatures[j])
        delta = (beta_i - beta_j) * (self.energies[i] - self.energies[j])

        if delta >= 0.0 or self.master_rng.random() < math.exp(delta):
            # Accept exchange: swap configurations, energies, and walker IDs
            self.structures[i], self.structures[j] = self.structures[j], self.structures[i]
            self.energies[i], self.energies[j] = self.energies[j], self.energies[i]
            self.walker_ids[i], self.walker_ids[j] = self.walker_ids[j], self.walker_ids[i]

            self.interface_accepted[i] += 1
            self._update_walker_round_trips(i, j)
            return True
        return False

    def _update_walker_round_trips(self, node_i: int, node_j: int) -> None:
        """Updates traversal state machines and detects completed round trips."""
        for node in (node_i, node_j):
            w_id = self.walker_ids[node]
            if node == 0:
                # Walker returned to lowest temperature
                if self.walker_direction[w_id] == -1:
                    self.walker_round_trips[w_id] += 1
                self.walker_direction[w_id] = 1
            elif node == self.num_replicas - 1:
                # Walker reached highest temperature
                if self.walker_direction[w_id] == 1:
                    self.walker_direction[w_id] = -1

    def run(self) -> MCResult:
        """Executes the Parallel Tempering coordination loop."""
        total_steps = self.params.steps
        prefix = self.params.output_prefix
        w = 80
        sep_double = "=" * w
        sep_single = "-" * w

        sys.stdout.write(f"\n{sep_double}\n")
        sys.stdout.write(
            f"  CANVAS PARALLEL TEMPERING (REPLICA EXCHANGE MCMC)\n"
            f"  Replicas (M)          : {self.num_replicas} temperature nodes\n"
            f"  Temperature Range     : {self.temperatures[0]:.1f} K -> {self.temperatures[-1]:.1f} K\n"
            f"  Exchange Interval     : Every {self.swap_interval} MC steps\n"
            f"  RNG Stream Isolation  : Independent RNG instance per replica\n"
            f"  Kinetic Move Strategy : Scheme A Symmetric Proposal (Detailed Balance Preserved)\n"
        )
        sys.stdout.write(f"{sep_double}\n")
        header = (
            f"{'Step':^8} | {'Lowest E (eV)':^15} | {'Swaps Prop':^11} | "
            f"{'Swaps Acc':^11} | {'Rate (%)':^10} | {'RoundTrips':^10}"
        )
        sys.stdout.write(f"{header}\n")
        sys.stdout.write(f"{sep_single}\n")
        sys.stdout.flush()

        t0 = time.perf_counter()
        interrupted = False

        steps_rec: List[int] = [0]
        energies_rec: List[float] = [self.global_lowest_energy]
        # Tag each running minimum with its discovery bath temperature.
        temperatures_rec: List[float] = [self.global_lowest_temperature]
        acceptance_rec: List[float] = [1.0]
        local_proposed = 0
        local_accepted = 0

        try:
            for step in range(1, total_steps + 1):
                # 1. Advance each replica by 1 independent trial step
                for r_idx in range(self.num_replicas):
                    temp = self.temperatures[r_idx]
                    rng = self.replica_rngs[r_idx]
                    site_a, site_b = self._select_replica_swap_pair(r_idx)
                    st = self.structures[r_idx]

                    local_proposed += 1
                    elem_a = st.elements[site_a]
                    elem_b = st.elements[site_b]

                    # Scheme A: Identity moves are trivially accepted without energy calculation
                    if elem_a == elem_b:
                        local_accepted += 1
                    if elem_a != elem_b:
                        trial_st = st.copy()
                        elems = list(trial_st.elements)
                        elems[site_a], elems[site_b] = elems[site_b], elems[site_a]
                        trial_st.elements = elems

                        trial_e = self._worker_engine._evaluate_energy(trial_st)
                        d_e = trial_e - self.energies[r_idx]

                        beta = 1.0 / (BOLTZMANN_EV_PER_K * temp)
                        if d_e <= 0.0 or rng.random() < math.exp(-d_e * beta):
                            local_accepted += 1
                            self.structures[r_idx] = trial_st
                            self.energies[r_idx] = trial_e

                            if trial_e < self.global_lowest_energy:
                                self.global_lowest_energy = trial_e
                                self.global_lowest_structure = trial_st.copy()
                                self.global_lowest_temperature = float(temp)

                # 2. Attempt adjacent replica exchanges at scheduled intervals
                if step % self.swap_interval == 0:
                    parity = (step // self.swap_interval) % 2
                    for i in range(parity, self.num_replicas - 1, 2):
                        self._attempt_replica_swap(i, i + 1)

                # 3. Telemetry recording
                if step % self.params.sample_interval == 0 or step == total_steps:
                    steps_rec.append(step)
                    energies_rec.append(self.global_lowest_energy)
                    temperatures_rec.append(self.global_lowest_temperature)
                    acceptance_rec.append(local_accepted / local_proposed)

                # 4. Console progress reporting
                if step % self.params.log_interval == 0 or step == total_steps:
                    total_prop = int(np.sum(self.interface_proposed))
                    total_acc = int(np.sum(self.interface_accepted))
                    total_rt = int(np.sum(self.walker_round_trips))
                    rate = (total_acc / max(1, total_prop)) * 100.0

                    row = (
                        f"{step:8d} | {self.global_lowest_energy:15.6f} | "
                        f"{total_prop:11d} | {total_acc:11d} | {rate:9.2f} % | {total_rt:^10d}"
                    )
                    sys.stdout.write(f"{row}\n")
                    sys.stdout.flush()

        except KeyboardInterrupt:
            interrupted = True
            sys.stdout.write("\n\n>>> [ParallelTempering] Interrupted by user (Ctrl+C)!\n")
            sys.stdout.flush()

        sys.stdout.write(f"{sep_double}\n\n")
        elapsed = time.perf_counter() - t0

        total_prop = int(np.sum(self.interface_proposed))
        total_acc = int(np.sum(self.interface_accepted))
        total_rt = int(np.sum(self.walker_round_trips))
        overall_rate = (total_acc / max(1, total_prop)) * 100.0

        # Ergodicity bottleneck diagnostic warning
        if total_rt == 0 and not interrupted:
            sys.stdout.write(
                ">>> [WARNING] Zero walker round-trips detected! Replicas did not diffuse\n"
                "    completely between T_min and T_max. Consider increasing total steps,\n"
                "    shortening swap_interval, or adding intermediate temperature nodes.\n\n"
            )
            sys.stdout.flush()

        out_pos = f"{prefix}_pt_lowest.vasp"
        self.global_lowest_structure.to_file(out_pos, fmt="vasp")

        sys.stdout.write(
            f">>> [ParallelTempering] Finished ({'Interrupted' if interrupted else 'Complete'}) in {elapsed:.2f} s:\n"
            f"    - Global Lowest Energy : {self.global_lowest_energy:.6f} eV\n"
            f"    - Total Round-Trips    : {total_rt} completed full cycles\n"
            f"    - Overall Exchange Rate: {overall_rate:.2f} %\n"
            f"    - Optimal POSCAR Saved : {out_pos}\n\n"
        )
        sys.stdout.flush()

        # Build interface acceptance rates vector
        interface_rates = np.zeros(self.num_replicas - 1, dtype=np.float64)
        for k in range(self.num_replicas - 1):
            if self.interface_proposed[k] > 0:
                interface_rates[k] = self.interface_accepted[k] / self.interface_proposed[k]

        return MCResult(
            steps=np.array(steps_rec, dtype=np.int64),
            temperatures=np.array(temperatures_rec, dtype=np.float64),
            energies=np.array(energies_rec, dtype=np.float64),
            acceptance_rates=np.array(acceptance_rec, dtype=np.float64),
            sro_steps=np.array([total_steps]),
            sro_matrices=np.array([self._worker_engine.compute_sro_matrix(self.global_lowest_structure)]),
            species=self._worker_engine.species,
            concentrations=self._worker_engine.concentrations,
            initial_structure=self.base_structure,
            final_structure=self.structures[0],
            lowest_structure=self.global_lowest_structure,
            initial_energy=float(self.initial_energy),
            final_energy=float(self.energies[0]),
            lowest_energy=self.global_lowest_energy,
            elapsed_time=elapsed,
            throughput=(total_steps * self.num_replicas) / max(elapsed, 1e-6),
            params=self.params,
            regime="Parallel Tempering (REMC)",
            pt_round_trips=total_rt,
            pt_exchange_matrix=interface_rates,
            pt_temperature_ladder=self.temperatures,
        )