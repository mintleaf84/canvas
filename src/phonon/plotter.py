"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.phonon.plotter
Author: CANVAS Core Development Team

High-performance publication-grade visualization engine for phonon physics.
Features:
    1. Synchronized dual-panel dispersion and total/projected vibrational density of states (DOS/PDOS).
    2. Multi-channel AtomSelector-aware PDOS and Projected Fat-Bands with scaled scattering disks.
    3. Rigorous crystallographic LaTeX label formatting (Greek math symbols & upright Roman Latin labels).
    4. Group velocity dispersion magnitude maps (|v_g| in m/s) across high-symmetry paths.
    5. Multi-panel quantum harmonic lattice thermodynamics (Cv, S, F, U) with Dulong-Petit benchmarks.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np

from canvas.io.plot_export import property_axes
from canvas.io.plot_runtime import (
    configured_plot,
    configured_plotter,
    save_plot,
)

from canvas.constants import THZ_TO_CM_MINUS_ONE

if TYPE_CHECKING:
    from canvas.phonon.result import PhononResult


# =============================================================================
# LaTeX Reciprocal Label Formatter (Greek Letters & Upright Roman Subscripts)
# =============================================================================

GREEK_SYMBOLS: Dict[str, str] = {
    "GAMMA": r"\Gamma",
    "DELTA": r"\Delta",
    "LAMBDA": r"\Lambda",
    "SIGMA": r"\Sigma",
    "THETA": r"\Theta",
    "OMEGA": r"\Omega",
    "XI": r"\Xi",
    "PI": r"\Pi",
    "PHI": r"\Phi",
    "PSI": r"\Psi",
    "ALPHA": r"\alpha",
    "BETA": r"\beta",
    "EPSILON": r"\epsilon",
    "ETA": r"\eta",
    "KAPPA": r"\kappa",
    "MU": r"\mu",
    "NU": r"\nu",
    "RHO": r"\rho",
    "TAU": r"\tau",
    "CHI": r"\chi",
    "ZETA": r"\zeta",
}


def _format_single_token(token: str) -> str:
    """
    Formats an individual reciprocal label component into LaTeX math mode,
    enforcing upright Roman typography for non-Greek Latin characters.
    """
    token = token.strip()
    if not token:
        return ""

    if token.startswith("$") and token.endswith("$"):
        # If raw '$\\Gamma$' was passed from KPath, preserve it; otherwise normalize
        inner = token[1:-1].strip()
        if inner.startswith("\\"):
            return token
        token = inner

    if "_" in token:
        base, sub = token.split("_", 1)
    else:
        base, sub = token, ""

    upper_base = base.upper()
    if upper_base in GREEK_SYMBOLS:
        latex_base = GREEK_SYMBOLS[upper_base]
    elif upper_base in ("G", r"\GAMMA"):
        latex_base = r"\Gamma"
    else:
        latex_base = rf"\mathrm{{{base}}}"

    if sub:
        return rf"${latex_base}_{{\mathrm{{{sub}}}}}$"
    return rf"${latex_base}$"


def format_latex_reciprocal_label(raw_label: str) -> str:
    r"""
    Converts raw reciprocal path labels into publication-grade LaTeX math syntax.
    Enforces upright fonts for non-Greek high-symmetry nodes:
      - 'GAMMA' / 'G' -> r'$\Gamma$'
      - 'M'           -> r'$\mathrm{M}$'
      - 'K'           -> r'$\mathrm{K}$'
      - 'K_1'         -> r'$\mathrm{K}_{\mathrm{1}}$'
      - 'K|GAMMA'     -> r'$\mathrm{K}|\Gamma$'
    """
    raw_str = str(raw_label).strip()
    if not raw_str:
        return ""

    if "|" in raw_str:
        parts = raw_str.split("|")
        formatted_parts = [_format_single_token(p).strip("$") for p in parts]
        return rf"${'|'.join(formatted_parts)}$"

    return _format_single_token(raw_str)


# =============================================================================
# Dedicated Phonon Visualization Renderer
# =============================================================================

@configured_plotter
class PhononPlotter:
    """
    Dedicated visualization renderer for harmonic lattice dynamics and vibrational spectra.
    """

    def __init__(self, result: PhononResult, dpi: int = 350) -> None:
        self.res = result
        self.dpi = dpi
        mpl.rcParams["mathtext.fontset"] = "cm"

    def _validate_dispersion(self) -> None:
        """Validate the public PhononResult plotting contract before rendering.

        Discontinuous path segments are represented by NaN frequency rows;
        these are permitted, but infinities and incompatible array shapes are not.
        """
        q = np.asarray(self.res.q_path_dist, dtype=float)
        bands = np.asarray(self.res.bands, dtype=float)
        if q.ndim != 1 or q.size < 2 or not np.all(np.isfinite(q)):
            raise ValueError("q_path_dist must contain at least two finite path coordinates")
        if np.any(np.diff(q) < -1e-10):
            raise ValueError("q_path_dist must be nondecreasing")
        if bands.ndim != 2 or bands.shape[0] != q.size or bands.shape[1] == 0:
            raise ValueError("bands must have shape (N_q, N_modes)")
        if np.isinf(bands).any() or not np.isfinite(bands).any():
            raise ValueError("bands contain infinities or no valid frequencies")
        if len(self.res.q_ticks) != len(self.res.q_labels):
            raise ValueError("q_ticks and q_labels must have the same length")

    def _validate_dos(self) -> None:
        """Ensure frequency and total/atomic DOS arrays share one energy grid."""
        omega = np.asarray(self.res.dos_omega, dtype=float)
        dos = np.asarray(self.res.total_dos, dtype=float)
        pdos = np.asarray(self.res.pdos_atoms, dtype=float)
        nat = self.res.fc_data.primitive.num_atoms
        if omega.ndim != 1 or omega.size < 2 or not np.all(np.isfinite(omega)):
            raise ValueError("dos_omega must be a finite one-dimensional grid")
        if np.any(np.diff(omega) <= 0):
            raise ValueError("dos_omega must be strictly increasing")
        if dos.shape != omega.shape or pdos.shape != (omega.size, nat):
            raise ValueError("total_dos / pdos_atoms shape does not match DOS grid")
        if not (np.isfinite(dos).all() and np.isfinite(pdos).all()):
            raise ValueError("DOS contains non-finite values")

    def _frequency_limits(self) -> Tuple[float, float]:
        """Include imaginary modes and avoid clipping the band/DOS display.

        NaN rows are path separators and are deliberately excluded.
        """
        valid = np.asarray(self.res.bands, dtype=float)
        valid = valid[np.isfinite(valid)]
        low, high = float(np.min(valid)), float(np.max(valid))
        span = max(high - low, 0.1)
        return min(low - 0.06 * span, -0.05), max(high + 0.06 * span, 0.05)

    def _formatted_q_labels(self, labels: Optional[Sequence[str]] = None) -> List[str]:
        target = labels if labels is not None else self.res.q_labels
        return [format_latex_reciprocal_label(lbl) for lbl in target]

    def plot_thermal_properties(
        self,
        filename: Optional[Union[str, Path]] = "phonon_thermo.pdf",
        temperatures: Optional[Sequence[float]] = None,
        figsize: Tuple[float, float] = (13.5, 4.0),
    ) -> None:
        """
        Renders multi-panel thermodynamic diagnostic plots illustrating heat capacity (Cv),
        vibrational entropy (S), and free/internal energy (F, U) vs temperature.
        """
        thermo = self.res.compute_thermal_properties(temperatures=temperatures)
        # The returned arrays are interpreted using the established result API.
        t = thermo["T"]
        cv = thermo["Cv"]
        s = thermo["S_vib"]
        f = thermo["F_vib"]
        u = thermo["U_vib"]
        c_dp = thermo["dulong_petit_limit"]

        fig, (ax1, ax2, ax3) = plt.subplots(
            1, 3, figsize=figsize, dpi=self.dpi, layout="constrained"
        )

        property_axes('heat_capacity', ax1)
        property_axes('entropy', ax2)
        property_axes('vibrational_energy', ax3)

        # Panel 1: Constant-Volume Heat Capacity (Cv) & Dulong-Petit Limit
        ax1.plot(t, cv, color="#1D4ED8", lw=2.0, label=r"$C_v(T)$")
        ax1.axhline(
            c_dp,
            color="#DC2626",
            linestyle="--",
            lw=1.2,
            label=f"Dulong-Petit ({c_dp:.1f})",
        )
        if len(t) > 1 and t[-1] > t[0]:
            ax1.set_xlim(t[0], t[-1])
        ax1.set_ylim(0.0, max(c_dp * 1.15, float(np.max(cv)) * 1.1))
        ax1.set_xlabel("Temperature $T$ (K)", fontsize=10.5)
        ax1.set_ylabel(
            r"Heat Capacity $C_v$ ($\mathrm{J \cdot mol^{-1} \cdot K^{-1}}$)",
            fontsize=10.5,
        )
        ax1.set_title("(a) Lattice Heat Capacity", fontsize=11.0, fontweight="normal", pad=8)
        ax1.grid(True, linestyle="--", lw=0.5, alpha=0.5)
        ax1.legend(loc="lower right", frameon=True, fontsize=9.0)

        # Panel 2: Vibrational Entropy (S_vib)
        ax2.plot(t, s, color="#059669", lw=2.0, label=r"$S_{\mathrm{vib}}(T)$")
        if len(t) > 1 and t[-1] > t[0]:
            ax2.set_xlim(t[0], t[-1])
        ax2.set_ylim(0.0, max(float(np.max(s)) * 1.1, 1.0))
        ax2.set_xlabel("Temperature $T$ (K)", fontsize=10.5)
        ax2.set_ylabel(
            r"Entropy $S$ ($\mathrm{J \cdot mol^{-1} \cdot K^{-1}}$)",
            fontsize=10.5,
        )
        ax2.set_title("(b) Vibrational Entropy", fontsize=11.0, fontweight="normal", pad=8)
        ax2.grid(True, linestyle="--", lw=0.5, alpha=0.5)
        ax2.legend(loc="upper left", frameon=True, fontsize=9.0)

        # Panel 3: Helmholtz Free Energy (F) & Internal Energy (U)
        ax3.plot(t, f, color="#7C3AED", lw=2.0, label=r"$F_{\mathrm{vib}}(T)$")
        ax3.plot(
            t, u, color="#EA580C", lw=2.0, linestyle="-.", label=r"$U_{\mathrm{vib}}(T)$"
        )
        if len(t) > 1 and t[-1] > t[0]:
            ax3.set_xlim(t[0], t[-1])
        ax3.set_xlabel("Temperature $T$ (K)", fontsize=10.5)
        ax3.set_ylabel(r"Energy ($\mathrm{kJ \cdot mol^{-1}}$)", fontsize=10.5)
        ax3.set_title(
            "(c) Vibrational Free & Internal Energy",
            fontsize=11.0,
            fontweight="normal",
            pad=8,
        )
        ax3.grid(True, linestyle="--", lw=0.5, alpha=0.5)
        ax3.legend(loc="best", frameon=True, fontsize=9.0)

        out_path = Path(filename or "phonon_thermo.pdf").expanduser().resolve()
        out_path = save_plot(plt.gcf(), out_path)
        plt.close(fig)
        print(f">>> [PhononPlotter] Thermodynamic properties plot saved to: '{out_path}'")

    def plot_combined(
        self,
        filename: Optional[Union[str, Path]] = "phonon_band_dos.pdf",
        figsize: Tuple[float, float] = (9.6, 5.4),
    ) -> None:
        """
        Renders a synchronized dual-panel plot featuring phonon dispersion along
        high-symmetry paths alongside the total and AtomSelector-grouped PDOS.
        """
        self._validate_dispersion()
        if len(self.res.dos_omega) == 0:
            print(">>> [PhononPlotter] DOS data empty. Generating dispersion plot only.")
            self.plot_dispersion_only(filename)
            return

        self._validate_dos()
        fig, (ax_band, ax_dos) = plt.subplots(
            1,
            2,
            figsize=figsize,
            dpi=self.dpi,
            layout="constrained",
            gridspec_kw={"width_ratios": [2.6, 1.0], "wspace": 0.06},
        )

        property_axes('dispersion', ax_band)
        property_axes('dos', ax_dos)
        num_branches = self.res.bands.shape[1]
        y_min, y_max = self._frequency_limits()
        y_limits = (y_min, y_max)

        # Left Panel: Reciprocal High-Symmetry Path Dispersion Curves
        for b in range(num_branches):
            ax_band.plot(
                self.res.q_path_dist, self.res.bands[:, b], color="#104E8B", lw=1.5
            )

        ax_band.axhline(0.0, color="#666666", linestyle=":", lw=0.8)
        for loc in self.res.q_ticks[1:-1]:
            ax_band.axvline(loc, color="#888888", linestyle="--", lw=0.7, alpha=0.7)

        ax_band.set_xlim(self.res.q_path_dist[0], self.res.q_path_dist[-1])
        ax_band.set_ylim(y_limits)
        ax_band.set_xticks(self.res.q_ticks)
        ax_band.set_xticklabels(self._formatted_q_labels(), fontsize=11.5)
        ax_band.set_ylabel(r"Frequency $\nu$ (THz)", fontsize=11.5)

        zpe_str = (
            f"{self.res.zpe_ev:.4f} eV"
            if self.res.zpe_ev is not None
            else "N/A (Soft Modes)"
        )
        ax_band.set_title(
            f"Phonon Dispersion | {self.res.fc_data.primitive.comment} (ZPE = {zpe_str})",
            fontsize=11.5,
            pad=10,
        )
        ax_band.grid(axis="y", linestyle="--", lw=0.5, alpha=0.4)

        # Right Panel: Total Vibrational DOS and Partial PDOS
        ax_dos.plot(
            self.res.total_dos, self.res.dos_omega, color="#111111", lw=1.5, label="Total DOS"
        )
        ax_dos.fill_betweenx(
            self.res.dos_omega, 0.0, self.res.total_dos, color="#CCCCCC", alpha=0.35
        )

        num_prim = self.res.fc_data.primitive.num_atoms
        color_palette = ["#D81B60", "#1E88E5", "#00897B", "#F4511E", "#8E24AA", "#2E8B57"]
        atom_groups = getattr(self.res, "atom_groups", None)

        if atom_groups and len(atom_groups) > 0:
            # Render PDOS grouped by user-defined AtomSelector channels
            for ch_idx, grp in enumerate(atom_groups):
                valid_idx = [idx for idx in grp.indices if 0 <= idx < num_prim]
                if not valid_idx:
                    continue
                ch_pdos = np.sum(self.res.pdos_atoms[:, valid_idx], axis=1)
                col = color_palette[ch_idx % len(color_palette)]
                ax_dos.plot(
                    ch_pdos,
                    self.res.dos_omega,
                    color=col,
                    linestyle="--",
                    lw=1.3,
                    label=grp.label,
                )
        elif num_prim <= 6:
            # Small primitive cell: plot per-atom PDOS
            for kp in range(num_prim):
                el = self.res.fc_data.primitive.elements[kp]
                col = color_palette[kp % len(color_palette)]
                ax_dos.plot(
                    self.res.pdos_atoms[:, kp],
                    self.res.dos_omega,
                    color=col,
                    linestyle="--",
                    lw=1.2,
                    label=f"{el} ({kp+1})",
                )
        else:
            # Larger primitive cell (>6 atoms): group PDOS by chemical species to avoid legend clutter
            unique_elements = self.res.fc_data.primitive.species
            elements_list = self.res.fc_data.primitive.elements
            for el_idx, el in enumerate(unique_elements):
                idx_list = [i for i, sym in enumerate(elements_list) if sym == el]
                el_pdos = np.sum(self.res.pdos_atoms[:, idx_list], axis=1)
                col = color_palette[el_idx % len(color_palette)]
                ax_dos.plot(
                    el_pdos,
                    self.res.dos_omega,
                    color=col,
                    linestyle="--",
                    lw=1.2,
                    label=f"{el} (Total)",
                )

        ax_dos.axhline(0.0, color="#666666", linestyle=":", lw=0.8)
        ax_dos.set_ylim(y_limits)
        max_dos = float(np.max(self.res.total_dos)) if len(self.res.total_dos) > 0 else 1.0
        ax_dos.set_xlim(0.0, max_dos * 1.15 if max_dos > 0 else 1.0)
        ax_dos.set_xlabel(r"DOS ($\mathrm{states / THz}$)", fontsize=11.5)
        ax_dos.tick_params(axis="y", labelleft=False)
        if self.plot_config['separate_figures']:
            ax_dos.tick_params(axis='y', labelleft=True)
            ax_dos.set_ylabel(r'Frequency $\nu$ (THz)')
        ax_dos.grid(axis="y", linestyle="--", lw=0.5, alpha=0.4)
        ax_dos.set_title("DOS & PDOS", fontsize=11.5, pad=10)
        ax_dos.legend(loc="upper right", frameon=True, fontsize=8.5)

        ax_dos_cm = ax_dos.twinx()
        property_axes('dos', ax_dos_cm)
        ax_dos_cm.set_ylim(
            y_limits[0] * THZ_TO_CM_MINUS_ONE,
            y_limits[1] * THZ_TO_CM_MINUS_ONE,
        )
        ax_dos_cm.set_ylabel(r"Wavenumber $\tilde{\nu}$ ($\mathrm{cm^{-1}}$)", fontsize=11.5)

        out_path = Path(filename or "phonon_band_dos.pdf").expanduser().resolve()
        out_path = save_plot(plt.gcf(), out_path)
        plt.close(fig)
        print(f">>> [PhononPlotter] Dual-panel spectra plot saved to: '{out_path}'")

    def plot_dispersion_only(
        self,
        filename: Optional[Union[str, Path]] = "phonon_band.pdf",
        figsize: Tuple[float, float] = (7.5, 5.0),
    ) -> None:
        """
        Renders a single-panel phonon band dispersion plot along high-symmetry paths.
        """
        self._validate_dispersion()
        fig, ax = plt.subplots(figsize=figsize, dpi=self.dpi, layout="constrained")
        num_branches = self.res.bands.shape[1]
        y_min, y_max = self._frequency_limits()

        for b in range(num_branches):
            ax.plot(self.res.q_path_dist, self.res.bands[:, b], color="#104E8B", lw=1.5)

        ax.axhline(0.0, color="#666666", linestyle=":", lw=0.8)
        for loc in self.res.q_ticks[1:-1]:
            ax.axvline(loc, color="#888888", linestyle="--", lw=0.7, alpha=0.7)

        ax.set_xlim(self.res.q_path_dist[0], self.res.q_path_dist[-1])
        ax.set_ylim(y_min, y_max)
        ax.set_xticks(self.res.q_ticks)
        ax.set_xticklabels(self._formatted_q_labels(), fontsize=11.5)
        ax.set_ylabel(r"Frequency $\nu$ (THz)", fontsize=11.5)
        ax.set_title(
            f"Phonon Dispersion | {self.res.fc_data.primitive.comment}",
            fontsize=11.5,
            pad=10,
        )
        ax.grid(axis="y", linestyle="--", lw=0.5, alpha=0.4)

        out_path = Path(filename or "phonon_band.pdf").expanduser().resolve()
        out_path = save_plot(plt.gcf(), out_path)
        plt.close(fig)
        print(f">>> [PhononPlotter] Single-panel dispersion plot saved to: '{out_path}'")

    def plot_projected_bands(
        self,
        filename: Optional[Union[str, Path]] = "phonon_fatband.pdf",
        max_marker_size: float = 38.0,
        figsize: Tuple[float, float] = (8.0, 5.0),
    ) -> None:
        """
        Renders Projected Phonon Dispersion (Fat-Bands).
        - If AtomSelector groups (`self.res.atom_groups`) are active, projects modal
          weights onto each declarative channel.
        - Otherwise, defaults to chemical species decomposition.
        """
        self._validate_dispersion()
        fig, ax = plt.subplots(figsize=figsize, dpi=self.dpi, layout="constrained")

        y_min, y_max = self._frequency_limits()
        y_limits = (y_min, y_max)

        num_branches = self.res.bands.shape[1]
        num_prim = self.res.fc_data.primitive.num_atoms
        color_palette = ["#D81B60", "#1E88E5", "#00897B", "#F4511E", "#8E24AA"]

        # Background skeletal dispersion lines
        for b in range(num_branches):
            ax.plot(self.res.q_path_dist, self.res.bands[:, b], color="#BBBBBB", lw=1.0, zorder=1)

        if np.asarray(self.res.projections).shape != (len(self.res.q_path_dist), num_branches, num_prim):
            raise ValueError("Projected-band array shape must be (N_q, N_modes, N_atoms)")
        q_mesh = np.repeat(self.res.q_path_dist[:, None], num_branches, axis=1)
        atom_groups = getattr(self.res, "atom_groups", None)

        if atom_groups and len(atom_groups) > 0:
            # Multi-channel projection driven by AtomSelector
            n_ch = len(atom_groups)
            draw_order = list(reversed(range(n_ch))) if n_ch > 1 else [0]
            for ch_idx in draw_order:
                grp = atom_groups[ch_idx]
                valid_idx = [idx for idx in grp.indices if 0 <= idx < num_prim]
                if not valid_idx:
                    continue
                color = color_palette[ch_idx % len(color_palette)]
                ch_weights = np.sum(self.res.projections[:, :, valid_idx], axis=2)

                mask = ~np.isnan(self.res.bands) & (ch_weights > 1e-3)
                if np.any(mask):
                    ax.scatter(
                        q_mesh[mask],
                        self.res.bands[mask],
                        s=ch_weights[mask] * max_marker_size,
                        color=color,
                        alpha=0.65 if ch_idx == 0 else 0.50,
                        edgecolors="none",
                        label=grp.label,
                        zorder=2 + (n_ch - ch_idx),
                    )
        else:
            # Default species-projected fat band disks
            unique_elements = self.res.fc_data.primitive.species
            elements_list = self.res.fc_data.primitive.elements
            for el_idx, el in enumerate(unique_elements):
                color = color_palette[el_idx % len(color_palette)]
                atom_indices = [i for i, sym in enumerate(elements_list) if sym == el]
                el_weights = np.sum(self.res.projections[:, :, atom_indices], axis=2)

                mask = ~np.isnan(self.res.bands) & (el_weights > 1e-3)
                if np.any(mask):
                    ax.scatter(
                        q_mesh[mask],
                        self.res.bands[mask],
                        s=el_weights[mask] * max_marker_size,
                        color=color,
                        alpha=0.65,
                        edgecolors="none",
                        label=f"Species: {el}",
                        zorder=2 + el_idx,
                    )

        ax.axhline(0.0, color="#666666", linestyle=":", lw=0.8)
        for loc in self.res.q_ticks[1:-1]:
            ax.axvline(loc, color="#888888", linestyle="--", lw=0.7, alpha=0.7)

        ax.set_xlim(self.res.q_path_dist[0], self.res.q_path_dist[-1])
        ax.set_ylim(y_limits)
        ax.set_xticks(self.res.q_ticks)
        ax.set_xticklabels(self._formatted_q_labels(), fontsize=11.5)
        ax.set_ylabel(r"Frequency $\nu$ (THz)", fontsize=11.5)
        ax.set_title(
            f"Projected Phonon Dispersion (Fat Bands) | {self.res.fc_data.primitive.comment}",
            fontsize=11.5,
            pad=10,
        )
        ax.grid(axis="y", linestyle="--", lw=0.5, alpha=0.4)
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(loc="upper right", frameon=True, fontsize=9.0)

        out_path = Path(filename or "phonon_fatband.pdf").expanduser().resolve()
        out_path = save_plot(plt.gcf(), out_path)
        plt.close(fig)
        print(f">>> [PhononPlotter] Projected fat-band plot saved to: '{out_path}'")

    def plot_group_velocity(
        self,
        filename: Optional[Union[str, Path]] = "phonon_velocity.pdf",
        figsize: Tuple[float, float] = (7.5, 5.0),
    ) -> None:
        """
        Renders phonon modal group velocity magnitudes |v_g| (m/s) along the path.
        """
        if self.res.velocities is None:
            print(">>> [PhononPlotter] Group velocities not available in result. Skipping plot.")
            return

        self._validate_dispersion()
        fig, ax = plt.subplots(figsize=figsize, dpi=self.dpi, layout="constrained")
        dim = self.res.bands.shape[1]
        if np.asarray(self.res.velocities).shape != (len(self.res.q_path_dist), dim, 3):
            raise ValueError("velocities must have shape (N_q, N_modes, 3) in m/s")

        v_magnitudes = np.zeros((len(self.res.q_path_dist), dim), dtype=np.float64)
        for i in range(len(self.res.q_path_dist)):
            for m in range(dim):
                if not np.isfinite(self.res.bands[i, m]):
                    v_magnitudes[i, m] = np.nan
                else:
                    vec = np.asarray(self.res.velocities[i, m], dtype=float)
                    v_magnitudes[i, m] = float(np.linalg.norm(vec)) if np.all(np.isfinite(vec)) else np.nan

        for m in range(dim):
            ax.plot(self.res.q_path_dist, v_magnitudes[:, m], color="#0284C7", lw=1.5)

        for loc in self.res.q_ticks[1:-1]:
            ax.axvline(loc, color="#888888", linestyle="--", lw=0.7, alpha=0.7)

        ax.set_xlim(self.res.q_path_dist[0], self.res.q_path_dist[-1])
        ax.set_ylim(bottom=0.0)
        ax.set_xticks(self.res.q_ticks)
        ax.set_xticklabels(self._formatted_q_labels(), fontsize=11.5)
        ax.set_ylabel(r"Group Velocity $\vert{}v_g\vert{}$ (m/s)", fontsize=11.5)
        ax.set_title(
            f"Phonon Group Velocities | {self.res.fc_data.primitive.comment}",
            fontsize=11.5,
            pad=10,
        )
        ax.grid(axis="y", linestyle="--", lw=0.5, alpha=0.4)

        out_path = Path(filename or "phonon_velocity.pdf").expanduser().resolve()
        out_path = save_plot(plt.gcf(), out_path)
        plt.close(fig)
        print(f">>> [PhononPlotter] Group velocity dispersion plot saved to: '{out_path}'")

    def plot_tdep_comparison(
        self,
        baseline_result: PhononResult,
        filename: Optional[Union[str, Path]] = "phonon_tdep_vs_0k.pdf",
        figsize: Tuple[float, float] = (7.5, 5.0),
    ) -> None:
        """
        Renders comparative dispersion curves: 0 K baseline vs finite-temperature TDEP.
        """
        self._validate_dispersion()
        fig, ax = plt.subplots(figsize=figsize, dpi=self.dpi, layout="constrained")
        q_dist = np.asarray(baseline_result.q_path_dist)
        if (self.res.bands.shape != baseline_result.bands.shape or
            self.res.q_path_dist.shape != q_dist.shape or
            not np.allclose(self.res.q_path_dist, q_dist, rtol=1e-7, atol=1e-8)):
            raise ValueError("TDEP and reference band structures must share the same q path")
        temp_val = self.res.temperature_k or 300.0

        for b in range(baseline_result.bands.shape[1]):
            lbl = "0 K (Static FD)" if b == 0 else None
            ax.plot(q_dist, baseline_result.bands[:, b], "--", color="#111827", lw=1.2, label=lbl)

        for b in range(self.res.bands.shape[1]):
            lbl = f"{temp_val:.0f} K (TDEP Effective)" if b == 0 else None
            ax.plot(q_dist, self.res.bands[:, b], "-", color="#DC2626", lw=1.6, alpha=0.85, label=lbl)

        ax.axhline(0.0, color="#6B7280", linestyle=":", lw=0.8)
        for loc in baseline_result.q_ticks[1:-1]:
            ax.axvline(loc, color="#888888", linestyle="--", lw=0.7, alpha=0.7)

        ax.set_xlim(q_dist[0], q_dist[-1])
        # Do not clip genuine unstable (imaginary) branches below -0.5 THz.
        a = np.asarray(baseline_result.bands, dtype=float)
        b = np.asarray(self.res.bands, dtype=float)
        finite = np.concatenate((a[np.isfinite(a)], b[np.isfinite(b)]))
        if finite.size:
            spread = max(float(np.ptp(finite)), 0.1)
            ax.set_ylim(min(float(np.min(finite)) - 0.06 * spread, -0.05),
                        max(float(np.max(finite)) + 0.06 * spread, 0.05))
        ax.set_xticks(baseline_result.q_ticks)
        ax.set_xticklabels(self._formatted_q_labels(baseline_result.q_labels), fontsize=11.5)
        ax.set_ylabel(r"Frequency $\nu$ (THz)", fontsize=11.5)
        ax.set_title(
            f"Phonon Renormalization: 0 K vs {temp_val:.0f} K | {self.res.fc_data.primitive.comment}",
            fontsize=11.5,
        )
        ax.grid(axis="y", linestyle="--", lw=0.5, alpha=0.4)
        ax.legend(frameon=True, fontsize=9.5, loc="upper right")

        out_path = Path(filename or "phonon_tdep_vs_0k.pdf").expanduser().resolve()
        out_path = save_plot(plt.gcf(), out_path)
        plt.close(fig)
        print(f">>> [PhononPlotter] TDEP comparison plot saved to: '{out_path}'")


# =============================================================================
# Functional Facades for Module-Level Invocation
# =============================================================================

@configured_plot
def plot_phonon(
    result: PhononResult,
    filename: Optional[Union[str, Path]] = "phonon_band_dos.pdf",
    **kwargs: Any,
) -> None:
    plotter = PhononPlotter(result)
    plotter.plot_combined(filename=filename, **kwargs)


@configured_plot
def plot_fatband(
    result: PhononResult,
    filename: Optional[Union[str, Path]] = "phonon_fatband.pdf",
    **kwargs: Any,
) -> None:
    plotter = PhononPlotter(result)
    plotter.plot_projected_bands(filename=filename, **kwargs)


@configured_plot
def plot_thermo(
    result: PhononResult,
    filename: Optional[Union[str, Path]] = "phonon_thermo.pdf",
    **kwargs: Any,
) -> None:
    plotter = PhononPlotter(result)
    plotter.plot_thermal_properties(filename=filename, **kwargs)


@configured_plot
def plot_velocity(
    result: PhononResult,
    filename: Optional[Union[str, Path]] = "phonon_velocity.pdf",
    **kwargs: Any,
) -> None:
    plotter = PhononPlotter(result)
    plotter.plot_group_velocity(filename=filename, **kwargs)


@configured_plot
def plot_tdep_comparison(
    result_tdep: PhononResult,
    result_0k: PhononResult,
    filename: Optional[Union[str, Path]] = "phonon_tdep_vs_0k.pdf",
    **kwargs: Any,
) -> None:
    plotter = PhononPlotter(result_tdep)
    plotter.plot_tdep_comparison(baseline_result=result_0k, filename=filename, **kwargs)


__all__ = [
    "PhononPlotter",
    "format_latex_reciprocal_label",
    "plot_phonon",
    "plot_fatband",
    "plot_thermo",
    "plot_velocity",
    "plot_tdep_comparison",
]
