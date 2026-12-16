"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.sscha.plotter
Author: CANVAS Core Development Team

File Capabilities & Features:
=============================
1. Dedicated Visualization Engine for SSCHA:
   Decouples matplotlib rendering pipeline from data container (SSCHAResult).
2. Publication-Grade 4-Panel Diagnostic Dashboard:
   - Panel (a): Self-consistent frequency trajectory (Min/Max mode evolution).
   - Panel (b): 0 K Harmonic vs. Finite-T SSCHA Supercell Mode Distribution.
   - Panel (c): Mode-Resolved Anharmonic Frequency Shift (Delta nu vs nu_0K).
   - Panel (d): Self-Consistency RMS Delta nu and Free-Energy Force Gradient |<F>|.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Union
import numpy as np

if TYPE_CHECKING:
    from canvas.sscha.result import SSCHAResult


from canvas.io.plot_export import property_axes
from canvas.io.plot_runtime import (
    add_colorbar,
    configured_plotter,
    save_plot,
)


@configured_plotter
class SSCHAPlotter:
    """
    Diagnostic dashboard plotter for Self-Consistent Harmonic Approximation (SSCHA) results.
    """

    @staticmethod
    def plot(
        result: SSCHAResult,
        filename: Union[str, Path],
        dpi: int = 150,
    ) -> Path:
        """
        Renders a publication-grade 4-panel diagnostic PDF/PNG dashboard.
        """
        import matplotlib.pyplot as plt

        out = Path(filename)
        fig, axes = plt.subplots(2, 2, figsize=(13, 9.5), dpi=dpi)
        fig.subplots_adjust(hspace=0.32, wspace=0.25)

        for name, axis in zip(
            ('frequency_evolution', 'mode_distribution',
             'frequency_shift', 'convergence'), axes.flat
        ):
            property_axes(name, axis)

        iters = np.asarray(result.history_iter, dtype=int)

        # ------------------------------------------------------------------
        # Panel (a): Frequency Trajectory & Min/Max Mode Evolution
        # ------------------------------------------------------------------
        ax_a = axes[0, 0]
        ax_a.plot(
            iters,
            result.history_min_freq,
            "o-",
            color="#d62728",
            lw=1.8,
            label="Min Frequency (THz)",
        )
        ax_a.plot(
            iters,
            result.history_max_freq,
            "s-",
            color="#1f77b4",
            lw=1.8,
            label="Max Frequency (THz)",
        )
        ax_a.axhline(0.0, color="black", ls="--", lw=1.0, alpha=0.6)
        ax_a.set_xlabel("SSCHA Iteration")
        ax_a.set_ylabel("Supercell Frequency (THz)")
        ax_a.set_title(
            f"(a) Self-Consistent Frequency Trajectory (T = {result.temperature_k:.0f} K)"
        )
        ax_a.grid(True, ls=":", alpha=0.5)
        ax_a.legend(loc="best", frameon=True)

        # ------------------------------------------------------------------
        # Panel (b): 0 K Harmonic vs. Finite-T Mode Distribution
        # ------------------------------------------------------------------
        ax_b = axes[0, 1]
        min_f = min(
            float(np.min(result.freqs_0k_thz)) if len(result.freqs_0k_thz) else 0.0,
            float(np.min(result.freqs_sscha_thz)) if len(result.freqs_sscha_thz) else 0.0,
        )
        max_f = max(
            float(np.max(result.freqs_0k_thz)) if len(result.freqs_0k_thz) else 1.0,
            float(np.max(result.freqs_sscha_thz)) if len(result.freqs_sscha_thz) else 1.0,
        )
        bins = np.linspace(min_f - 0.2, max_f + 0.2, 35)

        ax_b.hist(
            result.freqs_0k_thz,
            bins=bins,
            alpha=0.5,
            color="#7f7f7f",
            edgecolor="black",
            label="0 K Harmonic",
        )
        ax_b.hist(
            result.freqs_sscha_thz,
            bins=bins,
            alpha=0.65,
            color="#2ca02c",
            edgecolor="black",
            label=f"SSCHA ({result.temperature_k:.0f} K)",
        )
        ax_b.axvline(0.0, color="#d62728", ls="--", lw=1.2)
        ax_b.set_xlabel("Frequency $\\nu$ (THz)")
        ax_b.set_ylabel("Supercell Mode Count")
        ax_b.set_title("(b) 0 K Harmonic vs. SSCHA Mode Distribution")
        ax_b.grid(True, ls=":", alpha=0.5)
        ax_b.legend(loc="best", frameon=True)

        # ------------------------------------------------------------------
        # Panel (c): Mode-Resolved Anharmonic Frequency Shift
        # ------------------------------------------------------------------
        ax_c = axes[1, 0]
        if len(result.freqs_0k_thz) == len(result.freqs_sscha_thz) and len(result.freqs_0k_thz) > 0:
            f0_sorted = np.sort(result.freqs_0k_thz)
            fsc_sorted = np.sort(result.freqs_sscha_thz)
            delta_f = fsc_sorted - f0_sorted
            sc = ax_c.scatter(
                f0_sorted,
                delta_f,
                c=fsc_sorted,
                cmap="viridis",
                edgecolor="k",
                lw=0.4,
                s=35,
            )
            ax_c.axhline(0.0, color="gray", ls="--", lw=1.0)
            add_colorbar(fig, sc, ax=ax_c, label="$\\nu_{\\mathrm{SSCHA}}$ (THz)")
        ax_c.set_xlabel("0 K Harmonic Frequency $\\nu_{0\\mathrm{K}}$ (THz)")
        ax_c.set_ylabel(
            "Anharmonic Shift $\\Delta \\nu = \\nu_{\\mathrm{SSCHA}} - \\nu_{0\\mathrm{K}}$ (THz)"
        )
        ax_c.set_title("(c) Mode-Resolved Anharmonic Frequency Renormalization")
        ax_c.grid(True, ls=":", alpha=0.5)

        # ------------------------------------------------------------------
        # Panel (d): Convergence Metrics (RMS dFreq and Free-Energy Force Gradient)
        # ------------------------------------------------------------------
        ax_d = axes[1, 1]
        ax_d.semilogy(
            iters,
            np.maximum(result.history_rms_dfreq, 1e-12),
            "o-",
            color="#9467bd",
            lw=1.8,
            label="RMS $\\Delta \\nu$ (THz)",
        )
        ax_force = ax_d.twinx()
        property_axes('frequency_convergence', ax_d)
        property_axes('mean_force', ax_force)
        ax_force.set_xlabel('SSCHA Iteration')
        ax_force.semilogy(
            iters,
            np.maximum(result.history_max_mean_force, 1e-12),
            "^-",
            color="#ff7f0e",
            lw=1.8,
            label="Max $|\\langle \\mathbf{F} \\rangle|$ (eV/Å)",
        )
        ax_d.set_xlabel("SSCHA Iteration")
        ax_d.set_ylabel('RMS Frequency Change (THz)')
        ax_force.set_ylabel('Maximum Mean Force (eV/Å)')
        ax_force.set_title('Free-Energy Force Gradient')
        ax_force.legend(loc='best', frameon=True)
        ax_d.set_title('Self-Consistency of Frequencies')
        ax_d.grid(True, which="both", ls=":", alpha=0.5)
        ax_d.legend(loc="best", frameon=True)

        out = save_plot(fig, out, bbox_inches="tight")
        plt.close(fig)
        return out


__all__ = ["SSCHAPlotter"]
