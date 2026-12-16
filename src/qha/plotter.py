"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.qha.plotter
Author: CANVAS Core Development Team

File Capabilities & Features:
=============================
1. Publication-Grade Multi-Panel Visualization:
   - Panel (a): Thermal Expansion V_0(T) and volumetric expansion coefficient alpha_V(T).
   - Panel (b): Lattice Heat Capacities: Isobaric C_p(T) vs. Isochoric C_v(T) benchmarked
     against the asymptotic classical Dulong-Petit threshold (3*N*R).
   - Panel (c): Bulk Modulus Softening: Isothermal B_T(T) and Adiabatic B_S(T).
   - Panel (d): Dimensionless Thermodynamic Grüneisen Parameter gamma(T).
2. Clean Scientific Aesthetics:
   - Configures serif typography, inner tick axes, and uncluttered auxiliary grids.
   - Strictly conforms to standard non-bold mathematical labels.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, TYPE_CHECKING, Optional, Tuple, Union
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

if TYPE_CHECKING:
    from canvas.qha.result import QHAResult

GAS_CONSTANT_R: float = 8.31446261815324


from canvas.io.plot_export import property_axes
from canvas.io.plot_runtime import (
    configured_plot,
    configured_plotter,
    save_plot,
)


@configured_plotter
class QHAPlotter:
    """
    Dedicated visualization suite for Quasi-Harmonic Approximation results.
    """

    def __init__(self, result: QHAResult, dpi: int = 300) -> None:
        """
        Initializes the QHA plotter with a populated result contract.

        Args:
            result (QHAResult): Populated QHAResult instance.
            dpi (int): Vector rasterization density (defaults to 300).
        """
        self.res = result
        self.dpi = dpi

    def plot_summary(
        self,
        filename: Union[str, Path] = "qha_summary.pdf",
        figsize: Tuple[float, float] = (11.0, 8.5),
    ) -> None:
        """
        Renders a 4-panel publication-grade diagram compiling thermal expansion,
        heat capacity anharmonicity, elastic softening, and Grüneisen parameter.

        Args:
            filename (Union[str, Path]): Destination file path.
            figsize (Tuple[float, float]): Figure dimensions in inches.
        """
        plt.rcParams.update({
            "font.family": "serif",
            "font.size": 11,
            "axes.linewidth": 1.0,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.size": 5,
            "ytick.major.size": 5,
        })

        out_path = Path(filename).expanduser().resolve()
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(
            2, 2, figsize=figsize, dpi=self.dpi, layout="constrained"
        )
        property_axes('volume', ax1)
        property_axes('heat_capacity', ax2)
        property_axes('bulk_modulus', ax3)
        property_axes('gruneisen', ax4)
        t = self.res.temperatures

        # ---------------------------------------------------------------------
        # Panel (a): Thermal Expansion V_0(T) & alpha_V(T)
        # ---------------------------------------------------------------------
        color_v = "#104E8B"
        color_alpha = "#D9531E"

        ax1.plot(t, self.res.v0_t, color=color_v, lw=2.0, label=r"$V_0(T)$")
        ax1.set_xlabel(r"Temperature $T$ (K)", fontsize=11)
        ax1.set_ylabel(r"Unit Cell Volume $V_0$ ($\mathrm{\AA^3}$)", color=color_v, fontsize=11)
        ax1.tick_params(axis="y", labelcolor=color_v)
        ax1.grid(True, linestyle=":", lw=0.5, alpha=0.6)
        ax1.set_title("(a) Equilibrium Volume & Expansion", fontsize=11)

        ax1_twin = ax1.twinx()
        property_axes('thermal_expansion', ax1_twin)
        ax1_twin.set_xlabel(r'Temperature $T$ (K)')
        ax1_twin.plot(t, self.res.alpha_v * 1e5, color=color_alpha, lw=1.8, linestyle="--", label=r"$\alpha_V(T)$")
        ax1_twin.set_ylabel(r"Thermal Expansion $\alpha_V$ ($10^{-5}\ \mathrm{K^{-1}}$)", color=color_alpha, fontsize=11)
        ax1_twin.tick_params(axis="y", labelcolor=color_alpha)
        if self.plot_config['separate_figures']:
            ax1.set_title('Equilibrium Volume')
            ax1_twin.set_title('Volumetric Thermal Expansion')

        # ---------------------------------------------------------------------
        # Panel (b): Heat Capacity C_p vs. C_v
        # ---------------------------------------------------------------------
        dp_limit = 3.0 * self.res.num_prim * GAS_CONSTANT_R
        ax2.plot(t, self.res.cp, color="#D62728", lw=2.0, label=r"$C_p$ (Isobaric)")
        ax2.plot(t, self.res.cv, color="#1F77B4", lw=1.8, linestyle="-.", label=r"$C_v$ (Isochoric)")
        ax2.axhline(dp_limit, color="#888888", linestyle=":", lw=1.2, label=f"Dulong-Petit ({dp_limit:.1f})")
        ax2.set_xlabel(r"Temperature $T$ (K)", fontsize=11)
        ax2.set_ylabel(r"Heat Capacity ($\mathrm{J\cdot mol_{cell}^{-1}\cdot K^{-1}}$)", fontsize=11)
        ax2.set_xlim(left=0.0)
        ax2.set_ylim(bottom=0.0)
        ax2.grid(True, linestyle=":", lw=0.5, alpha=0.6)
        ax2.legend(loc="lower right", frameon=True, fontsize=9)
        ax2.set_title("(b) Lattice Heat Capacity Anharmonicity", fontsize=11)

        # ---------------------------------------------------------------------
        # Panel (c): Bulk Modulus Softening B_T & B_S
        # ---------------------------------------------------------------------
        ax3.plot(t, self.res.b_s, color="#2CA02C", lw=2.0, label=r"$B_S$ (Adiabatic)")
        ax3.plot(t, self.res.b_t, color="#9467BD", lw=1.8, linestyle="--", label=r"$B_T$ (Isothermal)")
        ax3.set_xlabel(r"Temperature $T$ (K)", fontsize=11)
        ax3.set_ylabel(r"Bulk Modulus (GPa)", fontsize=11)
        ax3.set_xlim(left=0.0)
        ax3.grid(True, linestyle=":", lw=0.5, alpha=0.6)
        ax3.legend(loc="upper right", frameon=True, fontsize=9)
        ax3.set_title("(c) Thermal Softening of Bulk Moduli", fontsize=11)

        # ---------------------------------------------------------------------
        # Panel (d): Thermodynamic Grüneisen Parameter gamma(T)
        # ---------------------------------------------------------------------
        ax4.plot(t, self.res.gamma, color="#8C564B", lw=2.0, label=r"Grüneisen $\gamma(T)$")
        ax4.set_xlabel(r"Temperature $T$ (K)", fontsize=11)
        ax4.set_ylabel(r"Grüneisen Parameter $\gamma$ (Dimensionless)", fontsize=11)
        ax4.set_xlim(left=0.0)
        ax4.grid(True, linestyle=":", lw=0.5, alpha=0.6)
        ax4.legend(loc="lower right", frameon=True, fontsize=9)
        ax4.set_title("(d) Thermodynamic Grüneisen Parameter", fontsize=11)

        if not self.plot_config['separate_figures'] and self.plot_config['show_legend']:
            # Style both physical axes before collecting their legend handles.
            # A single combined legend prevents the twin's box hiding V_0(T).
            self.plot_config.apply(fig, resize=False)
            for axes in (ax1, ax1_twin):
                if axes.get_legend() is not None:
                    axes.get_legend().remove()
            handles_v, labels_v = ax1.get_legend_handles_labels()
            handles_a, labels_a = ax1_twin.get_legend_handles_labels()
            ax1.legend(handles_v + handles_a, labels_v + labels_a)

        out_path = save_plot(fig, out_path, dpi=self.dpi)
        plt.close(fig)
        print(f">>> [QHAPlotter] Diagnostic figure saved to: '{out_path}'")


@configured_plot
def plot_qha(
    result: QHAResult,
    filename: Union[str, Path] = "qha_summary.pdf",
    dpi: int = 300,
    **kwargs: Any,
) -> None:
    """Functional wrapper for backward-compatible invocations."""
    plotter = QHAPlotter(result, dpi=dpi)
    plotter.plot_summary(filename=filename, **kwargs)


__all__ = ["QHAPlotter", "plot_qha"]
