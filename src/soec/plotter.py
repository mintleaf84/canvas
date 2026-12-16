"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.soec.plotter
Author: CANVAS Core Development Team

================================================================================
MODULE FUNCTIONALITY & FEATURE LIST:
================================================================================
1. Dimension-Aware Multi-Panel Constitutive Visualizer:
   - 1D: Renders focused single-panel plots displaying axial tension T (in nN)
     or strain energy Delta U (in eV).
   - 2D: Renders in-plane stress-strain curves scaled to surface force units (N/m).
   - 3D: Displays full multi-panel matrices across all active canonical deformation modes.

2. Statistical Diagnostics & Goodness-of-Fit Metrology:
   - Overlays discrete calculation data points alongside smooth analytical regression curves.
   - Embeds R^2 coefficient of determination and Root-Mean-Square Error (RMSE) badges.
   - Dynamic axis scaling, LaTeX math labels, and publication-ready DPI styling.

3. Six-Pack Standardized Visualization API:
   - Features SOECPlotter class alongside canonical plot_soec and plot_soec_fits functions.
   - Preserves backward-compatible plot_elastic and plot_elastic_fits functional aliases.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import proj3d

if TYPE_CHECKING:
    from canvas.soec.result import SOECResult


from canvas.io.plot_export import property_axes
from canvas.io.plot_runtime import (
    add_colorbar,
    configured_plot,
    configured_plotter,
    save_plot,
)


@configured_plotter
class SOECPlotter:
    """
    Dedicated visualization renderer for mechanical stress-strain responses
    and polynomial strain-energy fits across 1D, 2D, and 3D materials.
    """

    def __init__(self, result: SOECResult, dpi: int = 300) -> None:
        self.res = result
        self.dpi = dpi

    def plot_fits(
        self,
        filename: Union[str, Path] = "soec_fits.pdf",
    ) -> None:
        """Renders multi-panel diagnostic plots for second-order elastic constants."""
        curve_data = self.res.raw_curve_data
        if not curve_data:
            return

        num_panels = len(curve_data)
        cols = min(3, num_panels)
        rows = math.ceil(num_panels / cols)

        fig, axes = plt.subplots(
            rows, cols, figsize=(4.8 * cols, 3.8 * rows), dpi=self.dpi, layout="constrained"
        )
        ax_list = np.array(axes).flatten() if num_panels > 1 else [axes]

        # Finite-temperature results contain stress curves, not energy curves.
        is_stress = (
            self.res.method == "stress"
            or str(self.res.method).startswith("thermal_")
        )
        is_1d = getattr(self.res, "is_1d", False)
        is_2d = getattr(self.res, "is_2d", False)

        # Scale factor for 2D surface force conversion (N/m)
        scale_2d = (self.res.c_vac_length * 0.1) if (is_2d and is_stress) else 1.0

        for idx, (mode_name, data) in enumerate(curve_data.items()):
            ax = ax_list[idx]
            property_axes(str(mode_name), ax)
            strains = data["strains"]
            responses = data["responses"]
            fits = data["fits"]
            unit = data["unit"]

            if is_2d and is_stress:
                responses = responses * scale_2d
                fits = fits * scale_2d
                unit = "N/m"

            strains_pct = strains * 100.0

            # Plot discrete calculation samples
            ax.scatter(
                strains_pct,
                responses,
                color="#2563EB",
                edgecolors="#1E3A8A",
                s=45,
                zorder=4,
                label="Calculated",
            )

            # Plot smooth analytical regression curve
            dense_strains = np.linspace(np.min(strains), np.max(strains), 100)
            if is_stress:
                slope, intercept = np.polyfit(strains, responses, deg=1)
                dense_fits = slope * dense_strains + intercept
                fit_label = f"Fit (Slope = {slope:.2f} {unit})"
            else:
                poly = np.polyfit(strains, responses, deg=2)
                dense_fits = np.polyval(poly, dense_strains)
                fit_label = "Quadratic Fit"

            ax.plot(
                dense_strains * 100.0,
                dense_fits,
                "--",
                color="#DC2626",
                linewidth=1.8,
                zorder=3,
                label=fit_label,
            )

            # Statistical accuracy tags
            met = self.res.fit_metrics.get(mode_name, {})
            r2 = met.get("r_squared", 1.0)
            rmse = met.get("rmse", 0.0) * (scale_2d if (is_2d and is_stress) else 1.0)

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

            ax.set_title(f"{mode_name}", fontsize=10.5, fontweight="bold", pad=8)
            ax.set_xlabel("Strain $\\eta$ (%)", fontsize=9.5)

            if is_1d:
                y_label = f"Axial Tension $T$ ({unit})" if is_stress else f"Strain Energy $\\Delta U$ ({unit})"
            elif is_2d:
                y_label = f"In-plane Force $\\sigma$ ({unit})" if is_stress else f"Strain Energy $\\Delta U$ ({unit})"
            else:
                y_label = f"Cauchy Stress $\\sigma$ ({unit})" if is_stress else f"Strain Energy $\\Delta U$ ({unit})"

            ax.set_ylabel(y_label, fontsize=9.5)
            ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.6, zorder=1)
            ax.legend(fontsize=8.0, loc="lower right")

        # Hide any unused subplot axes
        for un_idx in range(num_panels, len(ax_list)):
            fig.delaxes(ax_list[un_idx])

        out_file = Path(filename).expanduser().resolve()
        out_file = save_plot(fig, out_file, dpi=self.dpi)
        plt.close(fig)
        print(f">>> [SOECPlotter] Constitutive fits plot saved to: '{out_file}'")


    def plot_section(self, folder, plane, angles, data, units):
        """Plot one polar chart per property with signed radial coordinates."""
        groups = {}
        for key in units:
            name = "sound_velocity" if key.startswith("v") else key.split("_")[0]
            groups.setdefault(name, []).append(key)
        files = []
        for name, keys in groups.items():
            fig, ax = plt.subplots(
                figsize=(6.2, 6.2), subplot_kw={"projection": "polar"},
                layout="constrained",
            )
            try:
                property_axes(name, ax)
                curves = []
                for key in keys:
                    line, = ax.plot(np.deg2rad(angles), data[key], label="_nolegend_")
                    curves.append(line)
                low = min(data[k].min() for k in keys)
                high = max(data[k].max() for k in keys)
                span = max(abs(low), abs(high), 1e-12)
                ax.set_ylim(min(0, low * 1.1), max(0, high) + 0.09 * span)
                if low < 0:
                    ax.plot(np.deg2rad(angles), np.zeros_like(angles), "--",
                            color="0.4", linewidth=0.9)
                ax.set_rlabel_position(30)
                edge = high if high > 0 else low
                if edge != 0:
                    ax.set_yticks(np.linspace(0, edge, 5, endpoint=False)[1:])
                if low < 0 < high:
                    ax.set_yticks([low, 0, high / 2, high])
                for tick in ax.get_yticklabels():
                    tick.set_bbox(dict(facecolor="white", alpha=0.76, edgecolor="none"))
                config = self.plot_config
                if config.sources["marker_symbols"].endswith(".vaspkit"):
                    config = config.with_overrides({"marker_symbols": ["None"]})
                if len(keys) > 1:
                    ax._canvas_polar_labels = [key.split("_")[-1] for key in keys]
                if len(keys) > 1 and config["show_legend"]:
                    labels = ax._canvas_polar_labels
                    location = config["legend_location"]
                    if (location == "best"
                            or config.sources["legend_location"] == "builtin"):
                        location = "outside lower center"
                    fig.legend(curves, labels, loc=location, ncol=len(keys),
                               frameon=config["legend_frame"])
                title = _LABELS[name]
                cut = plane.upper()
                if plane.startswith("hkl_"):
                    cut = "(" + plane[4:].replace("_", " ") + ")"
                ax.set_title(f"{title} [{units[keys[0]]}] · {cut}", pad=18)
                path = folder / f"{name}_{plane}.pdf"
                files.append(save_plot(fig, path, plot_config=config))
            finally:
                plt.close(fig)
        return files

    def plot_surfaces(self, folder, n, data, units):
        """Use radius for magnitude and color for signed values."""
        files = []
        for key, unit in units.items():
            value = data[key]
            radius = abs(value)
            limit = max(float(radius.max()), 1e-12)
            x, y, z = np.moveaxis(n * radius[..., None], -1, 0)
            fig = plt.figure(figsize=(7.2, 6), layout="constrained")
            try:
                ax = fig.add_subplot(projection="3d")
                property_axes(key, ax)
                surface = ax.plot_surface(
                    x, y, z, rstride=1, cstride=1, linewidth=0,
                    cmap=self.plot_config["color_map"], antialiased=False,
                )
                faces = (value[:-1, :-1] + value[1:, :-1]
                         + value[:-1, 1:] + value[1:, 1:]) / 4
                surface.set_array(faces.ravel())
                lo, hi = float(value.min()), float(value.max())
                if hi - lo < 1e-7 * limit:
                    lo, hi = lo - 0.01 * limit, hi + 0.01 * limit
                surface.set_clim(lo, hi)
                ax.set_box_aspect((1, 1, 1), zoom=1.22)
                ax.set_axis_off()
                # A small orientation triad keeps the surface unobstructed.
                ax.set_proj_type("ortho")
                ax.view_init(elev=28, azim=-125)
                ax.set(xlim=(-limit, limit), ylim=(-limit, limit),
                       zlim=(-limit, limit))
                projection = ax.get_proj()
                xy = np.array(proj3d.proj_transform(*np.eye(3), projection)[:2]).T
                xy *= 0.09 / np.max(np.linalg.norm(xy, axis=1))
                base = np.array([0.115, 0.11])
                for label, offset in zip("xyz", xy):
                    ax.annotate(
                        "", xy=base + offset, xytext=base,
                        xycoords="axes fraction", textcoords="axes fraction",
                        arrowprops=dict(arrowstyle="->", color="#334155", lw=1.2),
                    )
                    ax.text2D(
                        *(base + 1.24 * offset), label, transform=ax.transAxes,
                        ha="center", va="center", fontsize=10, color="#334155",
                    )
                title = _LABELS[key.split("_")[0]]
                suffix = key.partition("_")[2]
                if value.min() < 0:
                    suffix += " (radius = magnitude)"
                ax.set_title(f"{title} {suffix} [{unit}]", pad=10)
                add_colorbar(fig, surface, ax=ax, shrink=0.67, pad=0.12)
                files.append(save_plot(fig, folder / f"{key}_3d.pdf"))
            finally:
                plt.close(fig)
        return files


_LABELS = {
    "young": "Young’s modulus",
    "compressibility": "Linear compressibility",
    "poisson": "Poisson’s ratio",
    "shear": "Shear modulus",
    "sound_velocity": "Phase speed",
    "v1": "Phase speed · v1",
    "v2": "Phase speed · v2",
    "v3": "Phase speed · v3",
}


@configured_plot
def plot_soec_fits(
    result: SOECResult,
    filename: Union[str, Path] = "soec_fits.pdf",
    dpi: int = 300,
) -> None:
    """Convenience module-level functional wrapper for diagnostic plotting."""
    plotter = SOECPlotter(result, dpi=dpi)
    plotter.plot_fits(filename=filename)


@configured_plot
def plot_soec(
    result: SOECResult,
    filename: Union[str, Path] = "soec_fits.pdf",
    **kwargs: Any,
) -> None:
    """Canonical entry point conforming to the CANVAS six-pack visualization signature."""
    plotter = SOECPlotter(result, **kwargs)
    plotter.plot_fits(filename=filename)


# Backward-compatibility aliases for legacy code
ElasticPlotter = SOECPlotter
plot_elastic_fits = plot_soec_fits
plot_elastic = plot_soec

__all__ = [
    "SOECPlotter",
    "plot_soec",
    "plot_soec_fits",
    "ElasticPlotter",
    "plot_elastic",
    "plot_elastic_fits",
]