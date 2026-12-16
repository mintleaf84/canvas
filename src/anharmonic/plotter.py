"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.anharmonic.plotter
Author: CANVAS Core Development Team

Theoretical & Visualization Foundations:
========================================
1. Spatial Distance Decay Auditing (Panel a):
   Evaluates the Frobenius norm ||Phi_{j, k, i}||_F against the true unfolded
   triplet diameter max(||r_k^WS - r_j||, ||r_i^WS - r_j||, ||r_k^WS - r_i^WS||)
   to verify real-space interaction boundary convergence under R_cut.

2. Kinematic Three-Phonon Phase Space (Panel b):
   Contrasts energy-conserving absorption W^+_lambda and emission W^-_lambda
   phase space channels across vibrational frequency bands.

3. Modal Phonon Relaxation Lifetimes (Panel c):
   Scatters tau_lambda(T_ref) on a logarithmic scale with colormap-encoded
   phonon group velocity magnitudes |v_g| (m/s).

4. Lattice Thermal Conductivity vs. Temperature (Panel d):
   Plots tensor diagonal elements kappa_xx, kappa_yy, kappa_zz alongside
   the isotropic scalar average kappa_iso as a function of temperature T.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

if TYPE_CHECKING:
    from canvas.anharmonic.result import AnharmonicResult

LAYOUT_CONFIG: Dict[str, Any] = {
    "font.family": "sans-serif",
    "font.size": 10.0,
    "axes.labelsize": 11.0,
    "axes.titlesize": 11.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.0,
    "figure.titlesize": 13.0,
    "lines.linewidth": 1.5,
    "axes.linewidth": 1.0,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
}


from canvas.io.plot_export import property_axes
from canvas.io.plot_runtime import (
    add_colorbar,
    configured_plot,
    configured_plotter,
    save_plot,
)


@configured_plotter
class AnharmonicPlotter:
    """
    Dedicated visualization renderer for third-order anharmonic lattice dynamics,
    three-phonon scattering phase space, lifetimes, and lattice thermal conductivity.
    """

    def __init__(self, result: AnharmonicResult, dpi: int = 300) -> None:
        """
        Initializes the anharmonic plotter instance.

        Parameters
        ----------
        result : AnharmonicResult
            Populated anharmonic results data container.
        dpi : int, default=300
            High-resolution rendering rasterization density.
        """
        self.res: AnharmonicResult = result
        self.dpi: int = dpi

    def _plot_modal(self, path):
        """Save one property per file at the reference temperature."""
        result = self.res
        i = result.get_reference_temp_index()
        data = result.modal_summary(i)
        temp = result.temperatures[i]
        if result.transport_direction is not None:
            profile = result.directional_transport(i)
            for name in ("direction", "projected_mfp"):
                fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
                try:
                    if name == "direction":
                        ax.scatter(result.frequencies_thz, profile["modal"], s=8)
                        ax.set_xlabel("Frequency (THz)")
                        ax.set_ylabel("Directional mode conductivity (W/m/K)")
                    else:
                        ax.step(profile["edges"], profile["cumulative"], where="post")
                        ax.set_xlabel("Projected mean free path (nm)")
                        ax.set_ylabel("Cumulative conductivity (W/m/K)")
                    axis = np.round(result.transport_direction, 3)
                    ax.set_title(f"{result.bte_solver.upper()} · {temp:g} K · {axis}")
                    save_plot(fig, path.with_name(f"{path.stem}_{name}{path.suffix}"))
                finally:
                    plt.close(fig)
        for key, label in (
            ("frequency", "Frequency (THz)"),
            ("mfp", "Mean free path (nm)"),
            ("branch", "Frequency rank"),
            ("atom", "Primitive atom index"),
            ("element", "Element"),
            ("processes", "Frequency (THz)"),
        ):
            fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
            try:
                ylabel = r"$\kappa$ (W m$^{-1}$ K$^{-1}$)"
                if key == "processes":
                    for name, rates in (
                        ("Normal", result.normal_linewidths_thz),
                        ("Umklapp", result.umklapp_linewidths_thz),
                    ):
                        mask = result.lifetimes_ps[i] > 0
                        ax.scatter(
                            result.frequencies_thz[mask],
                            rates[i][mask],
                            s=10,
                            alpha=0.75,
                            label=name,
                        )
                    ylabel = "Three-phonon HWHM (THz)"
                elif key in ("frequency", "mfp"):
                    x, y = data[key]
                    finite = np.isfinite(x)
                    for j, axis in enumerate("xyz"):
                        ax.step(
                            x[finite], y[finite, j, j], where="post", label=axis + axis
                        )
                    ylabel = "Cumulative " + ylabel
                else:
                    values = data[key]
                    x = np.arange(1, len(values) + 1)
                    for j, axis in enumerate("xyz"):
                        ax.bar(
                            x + (j - 1) * 0.26,
                            values[:, j, j],
                            width=0.26,
                            label=axis + axis,
                        )
                    if key == "element":
                        ax.set_xticks(x, data["symbols"])
                    elif len(x) <= 15:
                        ax.set_xticks(x)
                ax.set(xlabel=label, ylabel=ylabel, title=f"{temp:g} K")
                ax.legend(frameon=False)
                if not np.isfinite(result.kappa_tensors[i]).all():
                    ax.set_title(f"{temp:g} K, nonfinite conductivity")
                save_plot(
                    fig, path.with_name(f"{path.stem}_{key}{path.suffix}"), dpi=self.dpi
                )
            finally:
                plt.close(fig)

    def plot_summary(
        self,
        filename: Union[str, Path] = "anharmonic_summary.pdf",
        figsize: Tuple[float, float] = (12.0, 9.0),
    ) -> Path:
        """
        Generates the canonical 4-panel publication-grade diagnostic dashboard:
          - (a) 3rd-Order IFC Spatial Decay Audit (Frobenius norm vs distance).
          - (b) 3-Phonon Kinematic Phase Space (W_plus and W_minus vs frequency).
          - (c) Modal Phonon Lifetimes at reference temperature (colored by |v_g|).
          - (d) Lattice Thermal Conductivity vs Temperature (kappa vs T).
        """
        out_path = Path(filename).expanduser().resolve()

        with plt.rc_context(LAYOUT_CONFIG):
            fig, axes = plt.subplots(
                2, 2, figsize=figsize, dpi=self.dpi, layout="constrained"
            )
            ax_decay, ax_space = axes[0, 0], axes[0, 1]
            ax_tau, ax_kappa = axes[1, 0], axes[1, 1]
            solver = self.res.bte_solver.upper()
            title = f"(d) {solver} Lattice Thermal Conductivity vs. T"
            property_axes('ifc3_decay', ax_decay)
            property_axes('phase_space', ax_space)
            property_axes('lifetime', ax_tau)
            property_axes('thermal_conductivity', ax_kappa)

            # -----------------------------------------------------------------
            # Panel (a): 3rd-Order IFC Spatial Decay Audit
            # -----------------------------------------------------------------
            dists, norms = self.res.compute_ifc3_spatial_decay(norm_threshold=1e-8)
            if len(dists) > 0 and np.any(norms > 0):
                safe_norms = np.maximum(norms, 1e-12)
                ax_decay.scatter(
                    dists,
                    safe_norms,
                    color="#1E3A8A",
                    alpha=0.45,
                    s=18,
                    edgecolors="none",
                    label=r"Triplet block $||\Phi_{ijk}||_F$",
                    rasterized=True,
                )

                sort_idx = np.argsort(dists)
                d_sorted = dists[sort_idx]
                n_sorted = safe_norms[sort_idx]
                bins = np.linspace(d_sorted[0], d_sorted[-1], max(6, min(25, len(dists) // 20)))
                bin_centers = []
                bin_maxes = []
                for b_low, b_high in zip(bins[:-1], bins[1:]):
                    in_bin = (d_sorted >= b_low) & (d_sorted < b_high)
                    if np.any(in_bin):
                        bin_centers.append(0.5 * (b_low + b_high))
                        bin_maxes.append(float(np.max(n_sorted[in_bin])))

                if len(bin_centers) > 1:
                    ax_decay.plot(
                        bin_centers,
                        bin_maxes,
                        color="#DC2626",
                        lw=1.8,
                        marker="o",
                        ms=4,
                        label="Upper decay envelope",
                    )

                ax_decay.axvline(
                    self.res.cutoff,
                    color="#4B5563",
                    linestyle="--",
                    lw=1.2,
                    label=f"$R_{{\\mathrm{{cut}}}} = {self.res.cutoff:.2f}$ Å",
                )
                ax_decay.set_yscale("log")
                ax_decay.set_xlabel(r"Triplet Diameter $d_{\max}$ (Å)")
                ax_decay.set_ylabel(r"Block Norm $||\Phi_{ijk}||_F$ (eV/Å$^3$)")
                ax_decay.set_title("(a) 3rd-Order IFC Spatial Decay Audit", loc="left")
                ax_decay.grid(True, linestyle="--", alpha=0.4, which="both")
                ax_decay.legend(frameon=True, loc="upper right")
            else:
                ax_decay.text(
                    0.5,
                    0.5,
                    "No non-zero IFC3 blocks\nabove numerical threshold",
                    ha="center",
                    va="center",
                    transform=ax_decay.transAxes,
                    color="#6B7280",
                    fontsize=10.0,
                )
                ax_decay.set_title("(a) 3rd-Order IFC Spatial Decay Audit", loc="left")
                ax_decay.grid(True, linestyle="--", alpha=0.3)

            # -----------------------------------------------------------------
            # Panel (b): 3-Phonon Kinematic Phase Space
            # -----------------------------------------------------------------
            if self.res.has_scattering and self.res.frequencies_thz.size > 0:
                freqs_flat = self.res.frequencies_thz.reshape(-1)
                wp_flat = self.res.w_plus_thz_inv.reshape(-1)
                wm_flat = self.res.w_minus_thz_inv.reshape(-1)

                valid_q = (
                    self.res.lifetimes_ps[0].reshape(-1) > 0
                    if self.res.lifetimes_ps.size
                    else freqs_flat > 0
                )
                ax_space.scatter(
                    freqs_flat[valid_q],
                    wp_flat[valid_q],
                    color="#0284C7",
                    alpha=0.6,
                    s=20,
                    marker="o",
                    label=r"Absorption $W^+_{\lambda}$ $(\lambda + \lambda' \to \lambda'')$",
                    rasterized=True,
                )
                ax_space.scatter(
                    freqs_flat[valid_q],
                    wm_flat[valid_q],
                    color="#EA580C",
                    alpha=0.6,
                    s=22,
                    marker="^",
                    label=r"Emission $W^-_{\lambda}$ $(\lambda \to \lambda' + \lambda'')$",
                    rasterized=True,
                )

                p3_val = (
                    self.res.mean_phase_space
                    if self.res.mean_phase_space > 0
                    else self.res.total_phase_space
                )
                ax_space.set_xlabel(r"Frequency $\nu$ (THz)")
                ax_space.set_ylabel(r"Phase Space $W_{\lambda}^{\pm}$ (THz$^{-1}$)")
                ax_space.set_title(
                    f"(b) 3-Phonon Kinematic Phase Space ($P_3 = {p3_val:.2e}$)",
                    loc="left",
                )
                ax_space.grid(True, linestyle="--", alpha=0.4)
                ax_space.legend(frameon=True, loc="upper right")
            else:
                ax_space.text(
                    0.5,
                    0.5,
                    "3-Phonon scattering\nnot evaluated",
                    ha="center",
                    va="center",
                    transform=ax_space.transAxes,
                    color="#6B7280",
                    fontsize=10.0,
                )
                ax_space.set_title("(b) 3-Phonon Kinematic Phase Space", loc="left")
                ax_space.grid(True, linestyle="--", alpha=0.3)

            # -----------------------------------------------------------------
            # Panel (c): Modal Phonon Lifetimes at T_ref
            # -----------------------------------------------------------------
            if self.res.has_scattering and self.res.lifetimes_ps.size > 0:
                it_ref = self.res.get_reference_temp_index()
                t_ref = float(self.res.temperatures[it_ref])
                freqs_flat = self.res.frequencies_thz.reshape(-1)
                taus_flat = self.res.lifetimes_ps[it_ref].reshape(-1)
                vg_norms = np.linalg.norm(
                    self.res.group_velocities_m_s, axis=-1
                ).reshape(-1)

                valid_modes = (taus_flat > 0) & np.isfinite(taus_flat)
                if np.any(valid_modes):
                    f_val = freqs_flat[valid_modes]
                    t_val = taus_flat[valid_modes]
                    vg_val = vg_norms[valid_modes]

                    sc = ax_tau.scatter(
                        f_val,
                        t_val,
                        c=vg_val,
                        cmap="viridis",
                        s=24,
                        alpha=0.75,
                        edgecolors="black",
                        linewidths=0.4,
                        rasterized=True,
                    )
                    cbar = add_colorbar(fig, sc, ax=ax_tau, pad=0.02)
                    cbar.set_label(r"$|\mathbf{v}_g|$ (m/s)")

                    ax_tau.set_yscale("log")
                    ax_tau.set_xlabel(r"Frequency $\nu$ (THz)")
                    ax_tau.set_ylabel(r"Relaxation Lifetime $\tau_{\lambda}$ (ps)")
                    ax_tau.set_title(
                        f"(c) Modal Phonon Lifetimes ($T = {t_ref:.0f}$ K)",
                        loc="left",
                    )
                    ax_tau.grid(True, linestyle="--", alpha=0.4, which="both")
                else:
                    ax_tau.text(
                        0.5,
                        0.5,
                        ("No finite modal lifetimes above cutoff"
                         if np.any(np.isposinf(taus_flat))
                         else "No active anharmonic\nscattering modes above cutoff"),
                        ha="center",
                        va="center",
                        transform=ax_tau.transAxes,
                        color="#6B7280",
                    )
                    ax_tau.set_title("(c) Modal Phonon Lifetimes", loc="left")
            else:
                ax_tau.text(
                    0.5,
                    0.5,
                    "Phonon lifetimes\nnot evaluated",
                    ha="center",
                    va="center",
                    transform=ax_tau.transAxes,
                    color="#6B7280",
                )
                ax_tau.set_title("(c) Modal Phonon Lifetimes", loc="left")
                ax_tau.grid(True, linestyle="--", alpha=0.3)

            # -----------------------------------------------------------------
            # Panel (d): Lattice Thermal Conductivity vs. T
            # -----------------------------------------------------------------
            if self.res.has_scattering and self.res.kappa_tensors.size > 0:
                temps = self.res.temperatures
                k_tensors = self.res.kappa_tensors

                k_xx = k_tensors[:, 0, 0]
                k_yy = k_tensors[:, 1, 1]
                k_zz = k_tensors[:, 2, 2]
                k_iso = np.trace(k_tensors, axis1=1, axis2=2) / 3.0

                ax_kappa.plot(
                    temps,
                    k_xx,
                    "s--",
                    color="#2563EB",
                    lw=1.4,
                    ms=4.5,
                    alpha=0.7,
                    label=r"$\kappa_{xx}$",
                )
                ax_kappa.plot(
                    temps,
                    k_yy,
                    "^--",
                    color="#059669",
                    lw=1.4,
                    ms=4.5,
                    alpha=0.7,
                    label=r"$\kappa_{yy}$",
                )
                ax_kappa.plot(
                    temps,
                    k_zz,
                    "d--",
                    color="#7C3AED",
                    lw=1.4,
                    ms=4.5,
                    alpha=0.7,
                    label=r"$\kappa_{zz}$",
                )
                ax_kappa.plot(
                    temps,
                    k_iso,
                    "o-",
                    color="#DC2626",
                    lw=2.2,
                    ms=5.5,
                    label=r"$\kappa_{\mathrm{iso}}$ " + f"({solver})",
                )

                ax_kappa.set_xlabel(r"Temperature $T$ (K)")
                ax_kappa.set_ylabel(r"Thermal Conductivity $\kappa_L$ (W$\cdot$m$^{-1}\cdot$K$^{-1}$)")
                ax_kappa.set_title(title, loc="left")
                ax_kappa.grid(True, linestyle="--", alpha=0.4)
                ax_kappa.legend(frameon=True, loc="upper right")

                components = np.array([k_xx, k_yy, k_zz, k_iso])
                finite = np.isfinite(components)
                max_k = float(np.max(components[finite], initial=0.0))
                if max_k > 0:
                    ax_kappa.set_ylim(bottom=0.0, top=max_k * 1.15)
                if not finite.all():
                    ax_kappa.text(0.02, 0.95, "Nonfinite values omitted from plot",
                                  va="top", transform=ax_kappa.transAxes)
            else:
                ax_kappa.text(
                    0.5,
                    0.5,
                    "Thermal conductivity\nnot evaluated",
                    ha="center",
                    va="center",
                    transform=ax_kappa.transAxes,
                    color="#6B7280",
                )
                ax_kappa.set_title(title, loc="left")
                ax_kappa.grid(True, linestyle="--", alpha=0.3)

            if getattr(self.res, "mode_kappa_tensors", None) is not None:
                self._plot_modal(out_path)
            out_path = save_plot(fig, out_path, dpi=self.dpi)
            plt.close(fig)

        print(f">>> [AnharmonicPlotter] Publication summary figure saved to: '{out_path}'")
        return out_path


@configured_plot
def plot_anharmonic(
    result: AnharmonicResult,
    filename: Union[str, Path] = "anharmonic_summary.pdf",
    **kwargs: Any,
) -> Path:
    """Canonical functional interface for anharmonic plotting."""
    dpi = kwargs.pop("dpi", None)
    plotter = (
        AnharmonicPlotter(result)
        if dpi is None else AnharmonicPlotter(result, dpi=dpi)
    )
    return plotter.plot_summary(filename=filename, **kwargs)


@configured_plot
def plot_summary(
    result: AnharmonicResult,
    filename: Union[str, Path] = "anharmonic_summary.pdf",
    **kwargs: Any,
) -> Path:
    """Standard six-pack alias for publication summary rendering."""
    return plot_anharmonic(result, filename=filename, **kwargs)


__all__ = ["AnharmonicPlotter", "LAYOUT_CONFIG", "plot_anharmonic", "plot_summary"]
