"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Multi-Panel TOEC Non-Linear Constitutive Response Visualizer.
Renders raw strain sweeps, quadratic/cubic regression curves, and R^2 telemetry.

================================================================================
MODULE FUNCTIONALITY & FEATURE LIST:
================================================================================
1. High-Density Publication-Quality Layout:
   - Adapts to 1D (single plot), 2D (up to 6 panels), and 3D (up to 21 panels)
     using auto-wrapping subplots.

2. Accurate Order-Adaptive Regressions:
   - Stress-Strain: Displays discrete calculated 2nd PK stresses vs. quadratic
     fitted curves: S(delta) = S_0 + A*delta + 0.5*B*delta^2.
   - Energy-Strain: Displays discrete calculated strain energy Delta U vs.
     cubic fitted curves: Delta U(delta) = U_0 + sig*delta + 0.5*K2*delta^2 + (1/6)*K3*delta^3.

3. Dimension-Adaptive Physical Units:
   - 3D: GPa (stress) or eV (energy).
   - 2D: N/m (2D stress) or eV (energy).
   - 1D: nN (1D force) or eV (energy).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, Union
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

if TYPE_CHECKING:
    from canvas.toec.result import TOECResult


from canvas.io.plot_export import property_axes
from canvas.io.plot_runtime import (
    configured_plot,
    configured_plotter,
    save_plot,
)


@configured_plotter
class TOECPlotter:
    """Renders diagnostic regression curves for 3rd-order non-linear elasticity."""

    def __init__(self, result: TOECResult, dpi: int = 300) -> None:
        self.res = result
        self.dpi = dpi

    def plot_fits(self, filename: Union[str, Path] = "toec_fits.pdf") -> None:
        """Renders multi-panel diagnostic regression curves."""
        curves = self.res.raw_curve_data
        if not curves:
            return

        num_panels = len(curves)
        cols = min(3, num_panels)
        rows = math.ceil(num_panels / cols)

        fig, axes = plt.subplots(
            rows, cols, figsize=(4.8 * cols, 3.8 * rows), dpi=self.dpi, layout="constrained"
        )
        ax_list = np.array(axes).flatten() if num_panels > 1 else [axes]

        is_stress = self.res.method == "stress"
        deg = 2 if is_stress else 3

        for idx, (m_label, data) in enumerate(curves.items()):
            ax = ax_list[idx]
            property_axes(str(m_label), ax)
            strains = data["strains"]
            responses = data["responses"]
            unit = data["unit"]

            # Dimension unit scaling
            scale_fac = 1.0
            if is_stress:
                if self.res.dimension == "2d":
                    scale_fac = self.res.c_vac_length * 0.1
                    unit = "N/m"
                elif self.res.dimension == "1d":
                    scale_fac = self.res.vacuum_area_1d * 0.01
                    unit = "nN"

            y_pts = responses * scale_fac
            strains_pct = strains * 100.0

            # Calculated discrete points
            ax.scatter(
                strains_pct,
                y_pts,
                color="#2563EB",
                edgecolors="#1E3A8A",
                s=45,
                zorder=4,
                label="Calculated",
            )

            # Smooth regression fit
            dense_strains = np.linspace(np.min(strains), np.max(strains), 120)
            poly = np.polyfit(strains, y_pts, deg=deg)
            dense_fits = np.polyval(poly, dense_strains)
            fit_label = f"{'Quadratic' if is_stress else 'Cubic'} Fit"

            ax.plot(
                dense_strains * 100.0,
                dense_fits,
                "--",
                color="#DC2626",
                linewidth=1.8,
                zorder=3,
                label=fit_label,
            )

            # Quality metrics tag
            met = self.res.fit_metrics.get(m_label, {})
            r2 = met.get("r_squared", 1.0)
            rmse = met.get("rmse", 0.0) * scale_fac

            tag_txt = f"$R^2$ = {r2:.5f}\nRMSE = {rmse:.2e} {unit}"
            ax.text(
                0.05,
                0.92,
                tag_txt,
                transform=ax.transAxes,
                fontsize=8.5,
                verticalalignment="top",
                bbox=dict(boxstyle="round,pad=0.3", fc="#F8FAFC", ec="#CBD5E1", alpha=0.9),
            )

            ax.set_title(f"{m_label}", fontsize=10.5, fontweight="bold", pad=8)
            ax.set_xlabel("Green-Lagrange Strain $\\eta$ (%)", fontsize=9.5)
            y_title = f"2nd PK Stress $S$ ({unit})" if is_stress else f"Strain Energy $\\Delta U$ ({unit})"
            ax.set_ylabel(y_title, fontsize=9.5)
            ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.6, zorder=1)
            ax.legend(fontsize=8.0, loc="lower right")

        # Hide any spare panels
        for spare_idx in range(num_panels, len(ax_list)):
            fig.delaxes(ax_list[spare_idx])

        out_path = Path(filename).expanduser().resolve()
        out_path = save_plot(fig, out_path, dpi=self.dpi)
        plt.close(fig)
        print(f">>> [TOECPlotter] Non-linear fits saved to: '{out_path}'")


@configured_plot
def plot_toec_fits(result: TOECResult, filename: Union[str, Path] = "toec_fits.pdf", dpi: int = 300) -> None:
    """Functional wrapper conforming to CANVAS visualization conventions."""
    plotter = TOECPlotter(result, dpi=dpi)
    plotter.plot_fits(filename=filename)


@configured_plot
def plot_toec(result: TOECResult, filename: Union[str, Path] = "toec_fits.pdf", **kwargs) -> None:
    """Canonical entry point conforming to CANVAS six-pack visualization signature."""
    plotter = TOECPlotter(result, **kwargs)
    plotter.plot_fits(filename=filename)