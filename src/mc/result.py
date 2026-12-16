"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.mc.result
Author: CANVAS Core Development Team

Theoretical Foundations & Architecture:
    1. Single Source of Truth (SSOT) Data Contract:
       Encapsulates all discrete Markov Chain Monte Carlo (MCMC), Simulated
       Annealing (SA), Parallel Tempering (PT/REMC), Genetic Algorithm (GA),
       Semi-Grand Canonical (SGCMC), Kinetic Monte Carlo (KMC), and Wang-Landau
       trajectories. Handles multi-shell Warren-Cowley Short-Range Order (SRO) tensors.

    2. Seamless Native Crystallographic Serialization:
       Directly interfaces with `canvas.core.structure.Structure.to_file` to export
       atomic microstates (ground-state and final configurations) into standard
       VASP POSCAR/CONTCAR syntax without serialization bottlenecks.

    3. Pipeline Interoperability & Downstream Chaining:
       Exposes standard `.structure` and `.energy` interface properties, enabling
       the CANVAS TaskController to stream ground states into downstream tasks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from canvas.core.structure import Structure
from canvas.io.plot_runtime import add_colorbar, configured_plot, save_plot
from canvas.mc.schema import MCParams


@dataclass
class MCResult:
    """
    Standard data container encapsulating Monte Carlo, Parallel Tempering,
    Genetic Algorithm, SGCMC, KMC, and Wang-Landau simulation outputs.
    """

    # -------------------------------------------------------------------------
    # Trajectory History Vectors
    # -------------------------------------------------------------------------
    steps: np.ndarray
    temperatures: np.ndarray
    energies: np.ndarray
    acceptance_rates: np.ndarray

    # -------------------------------------------------------------------------
    # Warren-Cowley SRO Evolution
    # -------------------------------------------------------------------------
    sro_steps: np.ndarray
    sro_matrices: np.ndarray
    species: List[str]
    concentrations: Dict[str, float]

    # -------------------------------------------------------------------------
    # Structural Configurations
    # -------------------------------------------------------------------------
    initial_structure: Structure
    final_structure: Structure
    lowest_structure: Structure

    # -------------------------------------------------------------------------
    # Energetic Benchmarks (eV)
    # -------------------------------------------------------------------------
    initial_energy: float
    final_energy: float
    lowest_energy: float

    # -------------------------------------------------------------------------
    # Performance & Execution Telemetry
    # -------------------------------------------------------------------------
    elapsed_time: float
    throughput: float
    params: Optional[Union[MCParams, Dict[str, Any]]] = None

    # -------------------------------------------------------------------------
    # Physical Regime & Algorithmic Specialization
    # -------------------------------------------------------------------------
    regime: str = "Canonical (N, V, T) Rigid-Lattice Gibbs MCMC"
    pt_round_trips: Optional[int] = None
    pt_exchange_matrix: Optional[np.ndarray] = None
    pt_temperature_ladder: Optional[np.ndarray] = None
    ga_cataclysms: Optional[int] = None

    # Auxiliary Metadata Container (holding KMC times, MSD, diffusivities)
    extra_metadata: Dict[str, Any] = field(default_factory=dict)

    # =========================================================================
    # Pipeline Interoperability Aliases
    # =========================================================================

    @property
    def structure(self) -> Structure:
        """Exposes the globally lowest energy microstate for downstream chaining."""
        return self.lowest_structure

    @property
    def energy(self) -> float:
        """Exposes the absolute lowest potential energy (eV) found during simulation."""
        return self.lowest_energy

    @property
    def delta_energy(self) -> float:
        """Calculates total ground-state energy descent: Delta E = E_lowest - E_initial (eV)."""
        return self.lowest_energy - self.initial_energy

    @property
    def delta_energy_per_atom(self) -> float:
        """Normalizes the stabilization energy per atom: Delta E / N_atoms (eV/atom)."""
        num_atoms = max(1, self.initial_structure.num_atoms)
        return self.delta_energy / num_atoms

    @property
    def final_sro_matrix(self) -> np.ndarray:
        """
        Retrieves the Warren-Cowley SRO matrix evaluated at the terminal/lowest state.
        If a multi-shell tensor is stored, extracts the Shell 1 slice (2D array).
        """
        if len(self.sro_matrices) > 0:
            last_entry = self.sro_matrices[-1]
            if last_entry.ndim == 3:
                return last_entry[0]
            return last_entry
        n_sp = len(self.species)
        return np.zeros((n_sp, n_sp), dtype=np.float64)

    @property
    def multishell_sro_tensor(self) -> Optional[np.ndarray]:
        """Returns the full multi-shell SRO tensor (N_shells, N_sp, N_sp) if available."""
        if len(self.sro_matrices) > 0 and self.sro_matrices[-1].ndim == 3:
            return self.sro_matrices[-1]
        return None

    def get_final_sro_matrix(self) -> np.ndarray:
        return self.final_sro_matrix

    @property
    def steps_history(self) -> np.ndarray:
        return self.steps

    @property
    def energy_history(self) -> np.ndarray:
        return self.energies

    @property
    def temp_history(self) -> np.ndarray:
        return self.temperatures

    # =========================================================================
    # Diagnostic ASCII Reporting
    # =========================================================================

    def summary(self) -> str:
        """
        Renders a publication-grade, 80-column aligned ASCII summary report
        detailing execution telemetry, thermodynamic descent, and chemical ordering.
        """
        width = 80
        sep_double = "=" * width
        sep_single = "-" * width

        lines: List[str] = [
            sep_double,
            f"{'CANVAS MONTE CARLO & ALLOY EXPLORATION REPORT':^{width}}",
            sep_double,
            f"{'EXECUTION PROFILE & SAMPLING REGIME':^{width}}",
            sep_single,
            f"  Physical Regime          : {self.regime}",
            f"  Target Supercell Formula : {self.initial_structure.formula}",
            f"  Total Atom Count (N)     : {self.initial_structure.num_atoms:12d}",
        ]
        last_step = int(self.steps[-1]) if len(self.steps) > 0 else 0
        lines.extend([
            f"  Total Steps Executed     : {last_step:12d}",
            f"  Sampled Trajectory Points: {len(self.steps):12d}",
            f"  Wallclock Elapsed Time   : {self.elapsed_time:12.3f} s",
            f"  Sampling Throughput      : {self.throughput:12.2f} steps/s",
            sep_single,
        ])

        # Section 2: Thermodynamic Descent
        d_e = self.delta_energy
        d_e_mev = self.delta_energy_per_atom * 1000.0
        t_init = float(self.temperatures[0]) if len(self.temperatures) > 0 else 0.0
        t_final = float(self.temperatures[-1]) if len(self.temperatures) > 0 else 0.0
        acc_final = float(self.acceptance_rates[-1]) * 100.0 if len(self.acceptance_rates) > 0 else 0.0

        lines.extend([
            f"{'THERMODYNAMIC ENERGETICS & GROUND-STATE DESCENT':^{width}}",
            sep_single,
            f"  Initial Potential Energy : {self.initial_energy:16.6f} eV",
            f"  Final Potential Energy   : {self.final_energy:16.6f} eV",
            f"  Lowest Ground State E    : {self.lowest_energy:16.6f} eV",
            f"  Total Net Energy Drop    : {d_e:+16.6f} eV",
            f"  Net Stabilization / Atom : {d_e_mev:+16.3f} meV/atom",
        ])
        if not self.regime.startswith("Lattice Genetic") and not self.regime.startswith("Kinetic Monte"):
            lines.extend([
                f"  Initial Temperature      : {t_init:12.1f} K",
                f"  Final Temperature        : {t_final:12.1f} K",
                f"  Final Acceptance Ratio   : {acc_final:12.2f} %",
            ])
        lines.append(sep_single)

        # Section 3: Kinetic Monte Carlo (KMC) Diagnostics
        if self.regime.startswith("Kinetic Monte Carlo"):
            phys_time = self.extra_metadata.get("physical_time_s", 0.0)
            final_msd = self.extra_metadata.get("final_msd_ang2", 0.0)
            diffusivity = self.extra_metadata.get("tracer_diffusivity_cm2s", 0.0)
            nu_0 = self.extra_metadata.get("attempt_frequency", 1e13)
            e_0 = self.extra_metadata.get("base_barrier", 0.65)

            lines.extend([
                f"{'KINETIC MONTE CARLO & TIME-RESOLVED TRANSPORT':^{width}}",
                sep_single,
                f"  Elapsed Physical Time    : {phys_time:16.6e} s",
                f"  Final Atomic MSD         : {final_msd:16.4f} Å²",
                f"  Estimated Tracer D       : {diffusivity:16.6e} cm²/s",
                f"  Debye Attempt Freq v_0   : {nu_0:16.2e} s^-1",
                f"  Reference Migration E_0  : {e_0:16.3f} eV",
                sep_single,
            ])

        # Section 4: Parallel Tempering / Genetic Algorithm Diagnostics
        if self.pt_round_trips is not None:
            lines.extend([
                f"{'PARALLEL TEMPERING (REMC) ERGODICITY & EXCHANGE AUDIT':^{width}}",
                sep_single,
                f"  Completed Round-Trips    : {self.pt_round_trips:12d} full cycles",
            ])
            if self.pt_temperature_ladder is not None and self.pt_exchange_matrix is not None:
                lines.append("  Interface Exchange Acceptance Rates:")
                for k in range(len(self.pt_exchange_matrix)):
                    t_a = self.pt_temperature_ladder[k]
                    t_b = self.pt_temperature_ladder[k + 1]
                    rate = self.pt_exchange_matrix[k] * 100.0
                    lines.append(f"    Node {k:2d} <-> {k+1:2d} ({t_a:6.1f} K <-> {t_b:6.1f} K) : {rate:6.2f} %")
            lines.append(sep_single)

        if self.ga_cataclysms is not None:
            lines.extend([
                f"{'LATTICE GENETIC ALGORITHM SEARCH TELEMETRY':^{width}}",
                sep_single,
                f"  Cataclysm Diversity Reboots: {self.ga_cataclysms:10d}",
                sep_single,
            ])

        # Section 5: Chemical Composition
        lines.extend([f"{'BULK CHEMICAL STOICHIOMETRY':^{width}}", sep_single])
        for elem in self.species:
            frac = self.concentrations.get(elem, 0.0)
            lines.append(f"  Species {elem:<4} : Fraction = {frac:8.4f} ({frac * 100.0:6.2f} at.%)")
        lines.append(sep_single)

        # Section 6: Warren-Cowley SRO Matrix / Multi-Shell Tensors
        multi_tensor = self.multishell_sro_tensor
        if multi_tensor is not None and multi_tensor.shape[0] > 1:
            n_shells = multi_tensor.shape[0]
            lines.append(f"{'MULTI-SHELL WARREN-COWLEY SRO TENSORS':^{width}}")
            lines.append(f"{'[ alpha < 0: Chemical Ordering | alpha > 0: Segregation ]':^{width}}")
            lines.append(sep_single)
            for s in range(n_shells):
                lines.append(f"  COORDINATION SHELL #{s+1}")
                header_cols = "".join(f"{sp:>12}" for sp in self.species)
                lines.append(f"{'Center':<8} | {header_cols}")
                lines.append("-" * 10 + "+" + "-" * (width - 11))
                mat_s = multi_tensor[s]
                for i, sp_i in enumerate(self.species):
                    row_str = "".join(f"{mat_s[i, j]:+12.4f}" for j in range(len(self.species)))
                    lines.append(f"{sp_i:<8} | {row_str}")
                lines.append(sep_single)
        else:
            lines.append(f"{'WARREN-COWLEY SHORT-RANGE ORDER TENSOR (SHELL 1)':^{width}}")
            lines.append(f"{'[ alpha < 0: Chemical Ordering | alpha > 0: Segregation ]':^{width}}")
            lines.append(sep_single)
            header_cols = "".join(f"{sp:>12}" for sp in self.species)
            lines.append(f"{'Center':<8} | {header_cols}")
            lines.append("-" * 10 + "+" + "-" * (width - 11))
            mat = self.final_sro_matrix
            for i, sp_i in enumerate(self.species):
                row_str = "".join(f"{mat[i, j]:+12.4f}" for j in range(len(self.species)))
                lines.append(f"{sp_i:<8} | {row_str}")

        lines.append(sep_double)
        return "\n".join(lines)

    def save_report_txt(self, filename: Union[str, Path] = "mc_summary.txt") -> None:
        """Writes the comprehensive ASCII diagnostic report to disk."""
        out_path = Path(filename).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(self.summary() + "\n", encoding="utf-8")
        print(f">>> [MCResult] Numerical report saved to: '{out_path}'")

    def save_lowest_structure(self, filename: Union[str, Path] = "mc_lowest.vasp") -> None:
        """Exports the lowest-energy crystalline microstate directly via Structure.to_file."""
        out_path = Path(filename).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        self.lowest_structure.comment = f"CANVAS MC Ground State | E = {self.lowest_energy:.6f} eV"
        self.lowest_structure.to_file(out_path, fmt="vasp", direct=True)
        print(f">>> [MCResult] Lowest energy structure saved to: '{out_path}'")

    def save_final_structure(self, filename: Union[str, Path] = "mc_final.vasp") -> None:
        """Exports the final configuration directly via Structure.to_file."""
        out_path = Path(filename).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        self.final_structure.comment = f"CANVAS MC Final State | E = {self.final_energy:.6f} eV"
        self.final_structure.to_file(out_path, fmt="vasp", direct=True)
        print(f">>> [MCResult] Final structure saved to: '{out_path}'")

    def save_trajectory_dat(self, filename: Union[str, Path] = "mc_trajectory.dat") -> None:
        """Saves step-resolved thermodynamic quantities to a whitespace-delimited ASCII table."""
        # Independent dataclass arrays are valid storage, but a table must
        # have one temperature, energy and acceptance value for every step.
        # Validate before opening the destination to prevent data truncation.
        if any(len(values) != len(self.steps) for values in (
            self.temperatures, self.energies, self.acceptance_rates
        )):
            raise ValueError("MC result history fields must align in time")
        out_path = Path(filename).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f_dat:
            f_dat.write(
                f"# {'Step':>8} {'Temp_K':>12} {'Energy_eV':>18} {'Accept_Rate':>14}\n"
            )
            for s, t, e, a in zip(
                self.steps, self.temperatures, self.energies, self.acceptance_rates
            ):
                f_dat.write(f"{int(s):10d} {t:12.3f} {e:18.8f} {a:14.4f}\n")
        print(f">>> [MCResult] Trajectory table written to: '{out_path}'")

    def save_sro_dat(self, filename: Union[str, Path] = "mc_sro.dat") -> None:
        """Saves SRO evolution to an ASCII table with automatic multi-shell awareness."""
        out_path = Path(filename).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)

        if len(self.sro_matrices) == 0:
            return

        pairs: List[Tuple[str, str, int, int]] = []
        for i, sp_i in enumerate(self.species):
            for j in range(i, len(self.species)):
                pairs.append((sp_i, self.species[j], i, j))

        is_multishell = (self.sro_matrices[0].ndim == 3)

        with open(out_path, "w", encoding="utf-8") as f_sro:
            if not is_multishell:
                pair_headers = " ".join(f"alpha({p[0]}-{p[1]}):>16" for p in pairs)
                f_sro.write(f"# {'Step':>8} {pair_headers}\n")
                for step_idx, step in enumerate(self.sro_steps):
                    sro_mat = self.sro_matrices[step_idx]
                    vals = " ".join(f"{sro_mat[p[2], p[3]]:16.6f}" for p in pairs)
                    f_sro.write(f"{int(step):10d} {vals}\n")
            else:
                n_shells = self.sro_matrices[0].shape[0]
                headers = []
                for s in range(n_shells):
                    for p in pairs:
                        headers.append(f"alpha_s{s+1}({p[0]}-{p[1]}):>16")
                f_sro.write(f"# {'Step':>8} {' '.join(headers)}\n")
                for step_idx, step in enumerate(self.sro_steps):
                    sro_tensor = self.sro_matrices[step_idx]
                    vals = []
                    for s in range(n_shells):
                        for p in pairs:
                            vals.append(f"{sro_tensor[s, p[2], p[3]]:16.6f}")
                    f_sro.write(f"{int(step):10d} {' '.join(vals)}\n")

        print(f">>> [MCResult] SRO evolution data saved to: '{out_path}'")

    def plot(self, filename: Union[str, Path] = "mc_diagnostics.pdf", **kwargs: Any) -> None:
        """
        Generates high-resolution diagnostic plots illustrating potential energy descent,
        temperature schedule, and the terminal Warren-Cowley SRO matrix heatmap.
        """
        try:
            from canvas.mc.plotter import MCPlotter
            MCPlotter.plot(self, filename=filename, **kwargs)
            return
        except (ImportError, AttributeError):
            pass

        self._render_builtin_plot(filename=filename, **kwargs)

    @configured_plot
    def _render_builtin_plot(
        self, filename: Union[str, Path] = "mc_diagnostics.pdf", **kwargs: Any
    ) -> None:
        """Self-contained rendering pipeline using Matplotlib."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(13, 5), dpi=300)

        num_atoms = max(1, self.initial_structure.num_atoms)
        energies_per_atom = self.energies / num_atoms

        color_e = "#1f77b4"
        color_t = "#d62728"

        ax_left.plot(
            self.steps,
            energies_per_atom,
            color=color_e,
            linewidth=2.0,
            label="Potential Energy",
        )
        ax_left.set_xlabel("Steps / Transitions", fontsize=11)
        ax_left.set_ylabel("Potential Energy (eV/atom)", color=color_e, fontsize=11)
        ax_left.tick_params(axis="y", labelcolor=color_e)
        ax_left.grid(True, linestyle=":", alpha=0.6)

        from canvas.io.plot_export import property_axes

        property_axes('energy', ax_left)
        property_axes('sro', ax_right)
        ax_t = ax_left.twinx()
        property_axes('temperature', ax_t)
        ax_t.set_xlabel(ax_left.get_xlabel())
        ax_t.plot(
            self.steps,
            self.temperatures,
            color=color_t,
            linestyle="--",
            linewidth=1.8,
            alpha=0.85,
            label="Temperature",
        )
        ax_t.set_ylabel("Temperature (K)", color=color_t, fontsize=11)
        ax_t.tick_params(axis="y", labelcolor=color_t)

        delta_e = self.delta_energy
        ax_left.set_title(
            f"{self.regime} | $\\Delta E$ = {delta_e:+.4f} eV",
            fontsize=12,
            fontweight="bold",
        )

        sro = self.final_sro_matrix
        vmax = max(0.4, float(np.max(np.abs(sro))))
        vmin = -vmax

        im = ax_right.imshow(
            sro,
            cmap="coolwarm",
            vmin=vmin,
            vmax=vmax,
            aspect="auto",
            origin="lower",
        )

        n_sp = len(self.species)
        ax_right.set_xticks(range(n_sp))
        ax_right.set_yticks(range(n_sp))
        ax_right.set_xticklabels(self.species, fontsize=11, fontweight="bold")
        ax_right.set_yticklabels(self.species, fontsize=11, fontweight="bold")
        ax_right.set_xlabel("Neighbor Atom Species (Shell 1)", fontsize=11)
        ax_right.set_ylabel("Center Atom Species", fontsize=11)
        ax_right.set_title("Warren-Cowley SRO Matrix ($\\alpha_{ij}$)", fontsize=12, fontweight="bold")

        for i in range(n_sp):
            for j in range(n_sp):
                val = sro[i, j]
                text_color = "white" if abs(val) > (vmax * 0.45) else "black"
                ax_right.text(
                    j,
                    i,
                    f"{val:+.3f}",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=12,
                    fontweight="bold",
                )

        cbar = add_colorbar(fig, im, ax=ax_right, fraction=0.046, pad=0.04)
        cbar.set_label("$\\alpha < 0$: Ordering  |  $\\alpha > 0$: Segregation", fontsize=10)

        plt.tight_layout()
        out_fig = Path(filename).expanduser().resolve()
        out_fig.parent.mkdir(parents=True, exist_ok=True)
        out_fig = save_plot(fig, out_fig, bbox_inches="tight")
        plt.close(fig)
        print(f">>> [MCResult] Diagnostic figure saved to: '{out_fig}'")


__all__ = ["MCResult"]
