"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.mc.plotter
Author: CANVAS Core Development Team

================================================================================
MODULE FUNCTIONALITY & FEATURE LIST:
================================================================================
1. Headless Publication-Grade Visualization Engine:
   - Configures non-interactive Matplotlib backend ('Agg') before importing
     rendering subsystems, ensuring headless execution on HPC clusters and cloud nodes.
   - Enforces scientific publication aesthetics: custom palettes, serif typography,
     high-DPI rasterization (300 DPI), and vector graphic compatibility (.pdf, .svg).

2. Multi-Panel Thermodynamic & Structural Coupling Diagnostics:
   - Panel A (Thermodynamic Annealing Evolution): Dual-axis tracking of instantaneous
     potential energy (eV / eV/atom) alongside programmed temperature decay T(k).
   - Panel B (Warren-Cowley SRO Heatmap): Divergent colormap matrix of pairwise
     coordination parameters alpha_{ij}, centered strictly at 0.0 with clear visual
     indicators for local ordering versus clustering.

3. Standalone Decoupled Architecture:
   - Decoupled from core computation; consumes MCResult dataclass contracts exclusively.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Union
import numpy as np

# Enforce headless Agg backend before pyplot initialization
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

if TYPE_CHECKING:
    from canvas.mc.result import MCResult


from canvas.io.plot_export import property_axes
from canvas.io.plot_runtime import (
    add_colorbar,
    configured_plotter,
    save_plot,
)


@configured_plotter
class MCPlotter:
    """
    Renders publication-grade diagnostic plots auditing thermodynamic evolution
    and Warren-Cowley short-range ordering from Monte Carlo simulations.
    """

    @classmethod
    def plot(
        cls,
        result: MCResult,
        filename: Optional[Union[str, Path]] = None,
        figsize: tuple[float, float] = (14.0, 5.5),
        dpi: int = 300,
        show_sro_heatmap: bool = True,
    ) -> Any:
        """
        Constructs and renders a composite multi-panel Monte Carlo diagnostic figure.

        Parameters
        ----------
        result : MCResult
            The completed Monte Carlo evaluation result container.
        filename : Optional[Union[str, Path]], default=None
            File path to save the generated figure. If None, returns the Figure object.
        figsize : tuple[float, float], default=(14.0, 5.5)
            Figure dimensions in inches (width, height).
        dpi : int, default=300
            Resolution in dots per inch for raster formats.
        show_sro_heatmap : bool, default=True
            Whether to include the Warren-Cowley SRO matrix heatmap subplot.

        Returns
        -------
        matplotlib.figure.Figure
            The rendered Matplotlib figure handle.
        """
        # Global typography and styling configuration
        plt.rcParams.update({
            "font.family": "sans-serif",
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 12,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "figure.titlesize": 13,
            "axes.linewidth": 1.0,
            "lines.linewidth": 1.5,
        })

        n_atoms = max(1, result.final_structure.num_atoms)
        
        # Robust resolution of SRO matrix (compatible with both method and property)
        if hasattr(result, "final_sro_matrix"):
            final_sro = result.final_sro_matrix
        elif hasattr(result, "get_final_sro_matrix"):
            final_sro = result.get_final_sro_matrix()
        else:
            final_sro = None

        include_sro = show_sro_heatmap and (final_sro is not None) and (len(result.species) > 1)

        # Setup subplots layout
        if include_sro:
            fig, (ax_e, ax_sro) = plt.subplots(
                1, 2, figsize=figsize, gridspec_kw={"width_ratios": [1.35, 1.0]}, constrained_layout=True
            )
        else:
            fig, ax_e = plt.subplots(1, 1, figsize=(figsize[0] * 0.65, figsize[1]), constrained_layout=True)
            ax_sro = None

        # ---------------------------------------------------------------------
        # Panel 1: Energy Dissipation & Annealing Temperature Decay
        # ---------------------------------------------------------------------
        steps = getattr(result, "steps", getattr(result, "steps_history", np.array([0])))
        energies = getattr(result, "energies", getattr(result, "energy_history", np.array([0.0])))
        temperatures = getattr(result, "temperatures", getattr(result, "temp_history", np.array([0.0])))
        energy_per_atom = energies / n_atoms

        color_energy = "#1f77b4"  # Royal blue
        color_temp = "#d62728"    # Crimson red

        # Left Axis: Potential Energy per Atom
        ax_e.plot(steps, energy_per_atom, color=color_energy, label="Energy (eV/atom)")
        ax_e.set_xlabel("Monte Carlo Trial Steps")
        ax_e.set_ylabel("Potential Energy (eV/atom)", color=color_energy)
        ax_e.tick_params(axis="y", labelcolor=color_energy)
        ax_e.grid(True, linestyle=":", alpha=0.6)

        # Right Axis: Instantaneous Temperature Schedule
        property_axes('energy', ax_e)
        if ax_sro is not None:
            property_axes('sro', ax_sro)
        ax_t = ax_e.twinx()
        property_axes('temperature', ax_t)
        ax_t.set_xlabel(ax_e.get_xlabel())
        ax_t.plot(steps, temperatures, color=color_temp, linestyle="--", alpha=0.85, label="Temperature (K)")
        ax_t.set_ylabel("Temperature (K)", color=color_temp)
        ax_t.tick_params(axis="y", labelcolor=color_temp)

        # Robust resolution of schedule name
        sched_name = "Annealing"
        if result.params is not None:
            if hasattr(result.params, "schedule"):
                sched_name = str(result.params.schedule).capitalize()
            elif isinstance(result.params, dict) and "schedule" in result.params:
                sched_name = str(result.params["schedule"]).capitalize()

        delta_e_total = result.final_energy - result.initial_energy
        title_text = f"MCMC: {sched_name} Schedule | ΔE = {delta_e_total:+.4f} eV"
        ax_e.set_title(title_text, fontweight="bold", pad=10)

        # ---------------------------------------------------------------------
        # Panel 2: Final Warren-Cowley Short-Range Order Heatmap
        # ---------------------------------------------------------------------
        if include_sro and ax_sro is not None:
            species = result.species
            n_sp = len(species)

            # Determine symmetric scale limits around zero
            max_abs_val = float(np.max(np.abs(final_sro)))
            v_bound = max(0.25, max_abs_val * 1.1)

            # Divergent colormap centered strictly at zero
            norm = TwoSlopeNorm(vmin=-v_bound, vcenter=0.0, vmax=v_bound)
            im = ax_sro.imshow(final_sro, cmap="coolwarm", norm=norm, aspect="equal")

            # Axis tick labels
            ax_sro.set_xticks(np.arange(n_sp))
            ax_sro.set_yticks(np.arange(n_sp))
            ax_sro.set_xticklabels(species, fontweight="bold")
            ax_sro.set_yticklabels(species, fontweight="bold")
            ax_sro.set_xlabel("Neighbor Atom Species (Shell 1)")
            ax_sro.set_ylabel("Center Atom Species")
            ax_sro.set_title("Warren-Cowley SRO Matrix (α_ij)", fontweight="bold", pad=10)

            # Cell text annotations
            for i in range(n_sp):
                for j in range(n_sp):
                    val = final_sro[i, j]
                    text_color = "white" if abs(val) > (v_bound * 0.55) else "black"
                    ax_sro.text(
                        j, i, f"{val:+.3f}", ha="center", va="center", color=text_color, fontsize=10, fontweight="bold"
                    )

            # Colorbar configuration
            cbar = add_colorbar(fig, im, ax=ax_sro, shrink=0.85, pad=0.04)
            cbar.set_label("α < 0: Ordering  |  α > 0: Segregation", rotation=270, labelpad=15)

        # ---------------------------------------------------------------------
        # Export or Return
        # ---------------------------------------------------------------------
        if filename is not None:
            out_path = Path(filename).expanduser().resolve()
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path = save_plot(fig, out_path, dpi=dpi, bbox_inches="tight")
            plt.close(fig)
            return None

        return fig


__all__ = ["MCPlotter"]