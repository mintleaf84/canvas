"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.unfolding.plotter
Author: CANVAS Core Development Team

Visualizes Effective Band Structure (EBS) and Unfolded Vibrational DOS:
1. Authentic Continuous KDOS Heatmaps (Standalone & Dual-Panel with DOS):
   - Segmented GridSpec proportional to exact reciprocal path lengths.
   - Bicubic spline16 interpolation via imshow(origin='lower', aspect='auto').
   - Prominent top-layer (zorder=10) vertical dashed lines at high-symmetry nodes.
2. Discrete & Multi-Channel Projected Fat-Bands (Standalone & Dual-Panel with DOS):
   - Marker area and opacity strictly proportional to spectral weights P_M(q).
   - Synchronized color palette between multi-channel Fat-Bands and PDOS curves.
3. Rigorous Crystallographic Typography:
   - Greek symbols rendered in math mode (e.g., $\\Gamma$) and Latin high-symmetry
     points strictly enforced in upright Roman font (e.g., $\\mathrm{M}$, $\\mathrm{K}$).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple, Union
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import matplotlib as mpl
from matplotlib.gridspec import GridSpec
import numpy as np

from canvas.io.plot_export import property_axes
from canvas.io.plot_runtime import (
    add_colorbar,
    configured_plotter,
    save_plot,
)

from canvas.constants import THZ_TO_CM_MINUS_ONE

if TYPE_CHECKING:
    from canvas.unfolding.result import UnfoldingResult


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
    Formats an individual reciprocal label token into LaTeX math mode,
    enforcing upright Roman typography for non-Greek Latin characters.
    """
    token = token.strip()
    if not token:
        return ""

    if token.startswith("$") and token.endswith("$"):
        return token

    if "_" in token:
        base, sub = token.split("_", 1)
    else:
        base, sub = token, ""

    upper_base = base.upper()
    if upper_base in GREEK_SYMBOLS:
        latex_base = GREEK_SYMBOLS[upper_base]
    elif upper_base == "G":
        latex_base = r"\Gamma"
    else:
        latex_base = rf"\mathrm{{{base}}}"

    if sub:
        return rf"${latex_base}_{{\mathrm{{{sub}}}}}$"
    return rf"${latex_base}$"


def format_latex_reciprocal_label(raw_label: str) -> str:
    r"""
    Converts raw reciprocal path labels into publication-grade LaTeX math syntax.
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
# Publication Plotter Implementation
# =============================================================================

@configured_plotter
class UnfoldingPlotter:
    """
    Renders decoupled and dual-panel publication-grade phonon unfolding deliverables:
      - Continuous KDOS spectral heatmaps (standalone & synchronized with DOS/PDOS).
      - Discrete Fat-Bands scatter plots (standalone & synchronized with DOS/PDOS).
    """

    PALETTE: List[str] = ["#D81B60", "#1E88E5", "#00897B", "#F4511E", "#8E24AA", "#2E8B57"]

    def __init__(self, result: UnfoldingResult, dpi: int = 400) -> None:
        self.res = result
        self.dpi = dpi

    def _setup_canvas_style(self) -> None:
        mpl.rcParams.update({
            "font.family": "serif",
            "font.size": 11.5,
            "axes.labelsize": 12.0,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.size": 5.0,
            "ytick.major.size": 5.0,
            "axes.linewidth": 1.1,
            "mathtext.fontset": "cm",
            "figure.facecolor": "white",
        })

    def _extract_segments(self) -> Tuple[List[Tuple[float, float]], List[float], List[str]]:
        """
        Extracts continuous reciprocal path intervals (xtick0, xtick1) and width ratios
        for segmented GridSpec layout.
        """
        ticks = list(self.res.q_ticks)
        labels = [format_latex_reciprocal_label(lbl) for lbl in self.res.q_labels]

        segments: List[Tuple[float, float]] = []
        width_ratios: List[float] = []
        for i in range(len(ticks) - 1):
            x0, x1 = float(ticks[i]), float(ticks[i + 1])
            if x1 - x0 > 1e-6:
                segments.append((x0, x1))
                width_ratios.append(x1 - x0)

        if not segments:
            x0, x1 = float(self.res.q_path_dist[0]), float(self.res.q_path_dist[-1])
            segments = [(x0, x1)]
            width_ratios = [max(x1 - x0, 1.0)]

        return segments, width_ratios, labels

    def _segment_mask(self, start: float, end: float) -> np.ndarray:
        distances = self.res.q_path_dist
        mask = (distances >= start - 1e-6) & (distances <= end + 1e-6)
        for index in getattr(self.res, "_automatic_path_restarts", ()):
            if abs(distances[index] - start) <= 1e-6:
                mask[index - 1] = False
            if abs(distances[index] - end) <= 1e-6:
                mask[index] = False
        return mask

    def _render_dos_panel(self, ax_dos: plt.Axes, y_limits: Tuple[float, float]) -> None:
        """
        Populates a right-hand DOS/PDOS axis synchronized with the left dispersion panel.
        """
        dos_w = self.res.dos_omega
        tot_dos = self.res.total_dos
        if dos_w is None or tot_dos is None or len(dos_w) == 0:
            return

        ax_dos.plot(tot_dos, dos_w, color="#111111", lw=1.5, label="Total DOS", zorder=4)
        ax_dos.fill_betweenx(dos_w, 0.0, tot_dos, color="#CCCCCC", alpha=0.35, zorder=2)

        if (
            self.res.pdos_channels is not None
            and self.res.pdos_channels.ndim == 2
            and self.res.pdos_channels.shape[0] == len(dos_w)
        ):
            n_ch = self.res.pdos_channels.shape[1]
            for ch_idx in range(n_ch):
                ch_curve = self.res.pdos_channels[:, ch_idx]
                col = self.PALETTE[ch_idx % len(self.PALETTE)]
                lbl = (
                    self.res.pdos_labels[ch_idx]
                    if self.res.pdos_labels and ch_idx < len(self.res.pdos_labels)
                    else f"Channel {ch_idx + 1}"
                )
                ax_dos.plot(
                    ch_curve,
                    dos_w,
                    color=col,
                    linestyle="--",
                    lw=1.3,
                    label=lbl,
                    zorder=5,
                )

        ax_dos.axhline(0.0, color="#666666", linestyle=":", lw=0.8)
        ax_dos.set_ylim(y_limits)
        max_dos = float(np.max(tot_dos)) if len(tot_dos) > 0 else 1.0
        ax_dos.set_xlim(0.0, max_dos * 1.18 if max_dos > 0 else 1.0)
        ax_dos.set_xlabel(r"DOS ($\mathrm{states / THz}$)", fontsize=11.5)
        ax_dos.set_yticklabels([])
        if self.plot_config['separate_figures']:
            from matplotlib.ticker import ScalarFormatter

            ax_dos.yaxis.set_major_formatter(ScalarFormatter())
            ax_dos.set_ylabel(r'Frequency $\nu$ (THz)')
        ax_dos.grid(axis="y", linestyle="--", lw=0.5, alpha=0.4)
        ax_dos.set_title("DOS & PDOS", fontsize=12.0, pad=10)
        ax_dos.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#CCCCCC", fontsize=8.5)

        property_axes('dos', ax_dos)
        ax_dos_cm = ax_dos.twinx()
        property_axes('dos', ax_dos_cm)
        ax_dos_cm.set_ylim(
            y_limits[0] * THZ_TO_CM_MINUS_ONE,
            y_limits[1] * THZ_TO_CM_MINUS_ONE,
        )
        ax_dos_cm.set_ylabel(r"Wavenumber $\tilde{\nu}$ ($\mathrm{cm^{-1}}$)", fontsize=11.5)

    def plot_kdos(
        self,
        filename: Union[str, Path] = "phonon_kdos.pdf",
        cmap: str = "jet",
        vmin_pct: float = 0.0,
        vmax_pct: float = 98.5,
        y_min: Optional[float] = None,
        y_max: Optional[float] = None,
    ) -> Path:
        """
        Renders a standalone continuous k-resolved Density of States (KDOS) heatmap
        using a seamless segmented GridSpec layout and bicubic spline16 interpolation.
        """
        self._setup_canvas_style()

        w_grid = self.res.w_grid
        ebs_map = self.res.ebs_map
        labels = [format_latex_reciprocal_label(lbl) for lbl in self.res.q_labels]

        segments, width_ratios, _ = self._extract_segments()
        nplots = len(segments)

        nonzeros = ebs_map[ebs_map > 0]
        v_min = float(np.percentile(nonzeros, vmin_pct)) if len(nonzeros) > 0 else 0.0
        v_max = float(np.percentile(nonzeros, vmax_pct)) if len(nonzeros) > 0 else 1.0
        # A colorbar may expand a constant range; all segments share that norm.
        normalization = Normalize(v_min, v_max)

        y_bottom = max(-4.0, float(w_grid[0])) if y_min is None else float(y_min)
        y_top = float(w_grid[-1]) if y_max is None else float(y_max)

        fig = plt.figure(figsize=(7.2, 5.0), dpi=self.dpi)
        gs = GridSpec(
            1, nplots + 1,
            figure=fig,
            width_ratios=width_ratios + [sum(width_ratios) * 0.035],
            wspace=0.0,
        )

        last_im = None
        line_color = "#FFFFFF" if cmap in ("jet", "inferno", "magma", "viridis", "turbo") else "#444444"

        for i in range(nplots):
            ax = fig.add_subplot(gs[0, i])
            property_axes('kdos', ax)
            xtick0, xtick1 = segments[i]
            # Zero-length intervals are omitted without renumbering path nodes.
            node = next((j for j in range(len(self.res.q_ticks) - 1)
                         if float(self.res.q_ticks[j]) == xtick0
                         and float(self.res.q_ticks[j + 1]) == xtick1), 0)

            mask_k = self._segment_mask(xtick0, xtick1)
            w_sub = ebs_map[:, mask_k]

            last_im = ax.imshow(
                w_sub,
                cmap=cmap,
                norm=normalization,
                aspect="auto",
                extent=[xtick0, xtick1, w_grid[0], w_grid[-1]],
                interpolation="spline16",
                origin="lower",
                zorder=1,
            )

            ax.axhline(y=0.0, linestyle="--", linewidth=0.6, color=line_color, alpha=0.75, zorder=10)
            if i > 0:
                ax.axvline(x=xtick0, linestyle="--", linewidth=0.65, color=line_color, alpha=0.85, zorder=10)

            ax.set_xlim(xtick0, xtick1)
            ax.set_ylim(y_bottom, y_top)

            if i < nplots - 1:
                ax.set_xticks([xtick0])
                ax.set_xticklabels([labels[node]], fontsize=12.0)
            else:
                ax.set_xticks([xtick0, xtick1])
                ax.set_xticklabels([labels[node], labels[node + 1]], fontsize=12.0)

            if i == 0:
                ax.set_ylabel(r"Frequency $\nu$ (THz)", fontsize=12.0)
            else:
                plt.setp(ax.get_yticklabels(), visible=False)

        fig.suptitle(
            f"Phonon KDOS | {self.res.host_primitive.comment}",
            fontsize=12.5,
            y=0.96,
        )

        cbar_ax = fig.add_subplot(gs[0, nplots])
        cb = add_colorbar(fig, last_im, cax=cbar_ax)
        cb.set_label(r"Spectral Intensity $A(\mathbf{q}, \omega)$", fontsize=11.0)

        out_path = Path(filename).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path = save_plot(fig, out_path, bbox_inches="tight")
        plt.close(fig)
        print(f">>> [UnfoldingPlotter] Continuous KDOS map saved to: '{out_path}'")
        return out_path

    def plot_kdos_with_dos(
        self,
        filename: Union[str, Path] = "phonon_kdos_dos.pdf",
        cmap: str = "jet",
        vmin_pct: float = 0.0,
        vmax_pct: float = 98.5,
        y_min: Optional[float] = None,
        y_max: Optional[float] = None,
    ) -> Path:
        """
        Renders a synchronized dual-panel figure combining the continuous segmented KDOS
        heatmap on the left with the 3D Brillouin-zone integrated DOS/PDOS on the right.
        """
        if self.res.dos_omega is None or self.res.total_dos is None or len(self.res.dos_omega) == 0:
            return self.plot_kdos(filename=filename, cmap=cmap, vmin_pct=vmin_pct, vmax_pct=vmax_pct, y_min=y_min, y_max=y_max)

        self._setup_canvas_style()

        w_grid = self.res.w_grid
        ebs_map = self.res.ebs_map
        labels = [format_latex_reciprocal_label(lbl) for lbl in self.res.q_labels]

        segments, width_ratios, _ = self._extract_segments()
        nplots = len(segments)
        total_path_w = sum(width_ratios)

        nonzeros = ebs_map[ebs_map > 0]
        v_min = float(np.percentile(nonzeros, vmin_pct)) if len(nonzeros) > 0 else 0.0
        v_max = float(np.percentile(nonzeros, vmax_pct)) if len(nonzeros) > 0 else 1.0
        # A colorbar may expand a constant range; all segments share that norm.
        normalization = Normalize(v_min, v_max)

        y_bottom = max(-1.5, float(w_grid[0])) if y_min is None else float(y_min)
        y_top = float(w_grid[-1]) if y_max is None else float(y_max)
        y_limits = (y_bottom, y_top)

        fig = plt.figure(figsize=(10.2, 5.2), dpi=self.dpi)

        # Layout: [nplots KDOS segments (wspace=0)] + [Colorbar] + [Spacer] + [DOS panel]
        all_ratios = width_ratios + [
            total_path_w * 0.032,  # Colorbar width
            total_path_w * 0.110,  # Gap for colorbar ticks & label
            total_path_w * 0.380,  # Right DOS/PDOS panel width
        ]
        gs = GridSpec(1, nplots + 3, figure=fig, width_ratios=all_ratios, wspace=0.0)

        last_im = None
        line_color = "#FFFFFF" if cmap in ("jet", "inferno", "magma", "viridis", "turbo") else "#444444"

        for i in range(nplots):
            ax = fig.add_subplot(gs[0, i])
            property_axes('kdos', ax)
            xtick0, xtick1 = segments[i]
            # Zero-length intervals are omitted without renumbering path nodes.
            node = next((j for j in range(len(self.res.q_ticks) - 1)
                         if float(self.res.q_ticks[j]) == xtick0
                         and float(self.res.q_ticks[j + 1]) == xtick1), 0)

            mask_k = self._segment_mask(xtick0, xtick1)
            w_sub = ebs_map[:, mask_k]

            last_im = ax.imshow(
                w_sub,
                cmap=cmap,
                norm=normalization,
                aspect="auto",
                extent=[xtick0, xtick1, w_grid[0], w_grid[-1]],
                interpolation="spline16",
                origin="lower",
                zorder=1,
            )

            ax.axhline(y=0.0, linestyle="--", linewidth=0.6, color=line_color, alpha=0.75, zorder=10)
            if i > 0:
                ax.axvline(x=xtick0, linestyle="--", linewidth=0.65, color=line_color, alpha=0.85, zorder=10)

            ax.set_xlim(xtick0, xtick1)
            ax.set_ylim(y_limits)

            if i < nplots - 1:
                ax.set_xticks([xtick0])
                ax.set_xticklabels([labels[node]], fontsize=12.0)
            else:
                ax.set_xticks([xtick0, xtick1])
                ax.set_xticklabels([labels[node], labels[node + 1]], fontsize=12.0)

            if i == 0:
                ax.set_ylabel(r"Frequency $\nu$ (THz)", fontsize=12.0)
            else:
                plt.setp(ax.get_yticklabels(), visible=False)

        cbar_ax = fig.add_subplot(gs[0, nplots])
        cb = add_colorbar(fig, last_im, cax=cbar_ax)
        cb.ax.tick_params(labelsize=9.5)
        cb.set_label(r'Spectral Intensity $A(\mathbf{q}, \omega)$')

        spacer_ax = fig.add_subplot(gs[0, nplots + 1])
        spacer_ax.axis("off")

        ax_dos = fig.add_subplot(gs[0, nplots + 2])
        self._render_dos_panel(ax_dos, y_limits)

        zpe_str = f" (ZPE = {self.res.zpe_ev:.4f} eV)" if self.res.zpe_ev is not None else ""
        fig.suptitle(
            f"Unfolded Phonons | {self.res.host_primitive.comment}{zpe_str}",
            fontsize=12.5,
            y=0.98,
        )

        out_path = Path(filename).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path = save_plot(fig, out_path, bbox_inches="tight")
        plt.close(fig)
        print(f">>> [UnfoldingPlotter] Property figures exported; first: '{out_path}'")
        return out_path

    def _populate_fatbands_axis(
        self,
        ax: plt.Axes,
        y_limits: Tuple[float, float],
        bubble_color: str = "#0055D4",
        min_weight: float = 0.03,
        max_bubble_size: float = 42.0,
        show_partial_channels: bool = True,
    ) -> None:
        """Populates an axis with discrete weight-modulated Fat-Band scatter markers."""
        q_dist = self.res.q_path_dist
        freqs = self.res.freqs
        weights = self.res.weights
        ticks = list(self.res.q_ticks)
        labels = [format_latex_reciprocal_label(lbl) for lbl in self.res.q_labels]

        q_coords = np.repeat(q_dist[:, None], freqs.shape[1], axis=1)

        has_partial = (
            show_partial_channels
            and self.res.partial_weights is not None
            and len(self.res.partial_weights) > 0
        )

        if has_partial and self.res.partial_weights is not None:
            n_ch = self.res.partial_weights.shape[0]
            draw_order = list(reversed(range(n_ch))) if n_ch > 1 else [0]

            for ch_idx in draw_order:
                w_ch = self.res.partial_weights[ch_idx]
                color = self.PALETTE[ch_idx % len(self.PALETTE)]
                ch_label = (
                    self.res.channel_labels[ch_idx]
                    if self.res.channel_labels and ch_idx < len(self.res.channel_labels)
                    else f"Channel {ch_idx + 1}"
                )
                mask = w_ch >= float(min_weight)
                if np.any(mask):
                    w_valid = w_ch[mask]
                    sizes = np.clip(w_valid * max_bubble_size, 3.5, max_bubble_size)
                    z_ord = 4 + (n_ch - ch_idx)
                    ax.scatter(
                        q_coords[mask],
                        freqs[mask],
                        s=sizes,
                        c=color,
                        alpha=0.65 if ch_idx == 0 else 0.45,
                        edgecolors="none",
                        label=ch_label,
                        zorder=z_ord,
                    )
        else:
            mask = weights >= float(min_weight)
            if np.any(mask):
                w_valid = weights[mask]
                scatter_sizes = np.clip(w_valid * max_bubble_size, 3.0, max_bubble_size)
                ax.scatter(
                    q_coords[mask],
                    freqs[mask],
                    s=scatter_sizes,
                    c=bubble_color,
                    alpha=0.60,
                    edgecolors="none",
                    label=r"Unfolded Mode $P_M(\mathbf{q})$",
                    zorder=3,
                )

        for t in ticks[1:-1]:
            ax.axvline(x=t, color="#555555", linestyle="--", linewidth=1.1, alpha=0.85, zorder=2)

        ax.axhline(0.0, color="#888888", linestyle=":", linewidth=0.9, alpha=0.75, zorder=2)
        ax.set_xlim(q_dist[0], q_dist[-1])
        ax.set_ylim(y_limits)
        ax.set_xticks(ticks)
        ax.set_xticklabels(labels, fontsize=12.0)
        ax.set_ylabel(r"Frequency $\nu$ (THz)", fontsize=12.0)
        ax.grid(axis="y", linestyle="--", lw=0.5, alpha=0.4)
        ax.legend(
            loc="upper right",
            frameon=True,
            facecolor="#FFFFFF",
            edgecolor="#CCCCCC",
            fontsize=9.0,
        )

    def plot_fatbands(
        self,
        filename: Union[str, Path] = "phonon_fatbands.pdf",
        bubble_color: str = "#0055D4",
        min_weight: float = 0.03,
        max_bubble_size: float = 42.0,
        y_min: Optional[float] = None,
        y_max: Optional[float] = None,
        show_partial_channels: bool = True,
    ) -> Path:
        """
        Renders the standalone discrete Fat-Bands scatter plot.
        """
        self._setup_canvas_style()
        fig, ax = plt.subplots(figsize=(6.8, 5.0), dpi=self.dpi, layout="constrained")

        freqs = self.res.freqs
        y_bottom = max(-4.0, float(np.min(freqs)) - 1.0) if y_min is None else float(y_min)
        y_top = float(np.max(freqs) * 1.08) if y_max is None else float(y_max)

        self._populate_fatbands_axis(
            ax=ax,
            y_limits=(y_bottom, y_top),
            bubble_color=bubble_color,
            min_weight=min_weight,
            max_bubble_size=max_bubble_size,
            show_partial_channels=show_partial_channels,
        )
        ax.set_title(
            f"Unfolded Fat-Bands | {self.res.host_primitive.comment}",
            fontsize=12.5,
            pad=10,
        )

        out_path = Path(filename).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path = save_plot(fig, out_path)
        plt.close(fig)
        print(f">>> [UnfoldingPlotter] Fat-Bands scatter plot saved to: '{out_path}'")
        return out_path

    def plot_fatbands_with_dos(
        self,
        filename: Union[str, Path] = "phonon_fatbands_dos.pdf",
        bubble_color: str = "#0055D4",
        min_weight: float = 0.03,
        max_bubble_size: float = 42.0,
        y_min: Optional[float] = None,
        y_max: Optional[float] = None,
        show_partial_channels: bool = True,
    ) -> Path:
        """
        Renders a synchronized dual-panel figure pairing discrete multi-channel Fat-Bands
        on the left with matching color-coded 3D Brillouin-zone DOS/PDOS on the right.
        """
        if self.res.dos_omega is None or self.res.total_dos is None or len(self.res.dos_omega) == 0:
            return self.plot_fatbands(
                filename=filename,
                bubble_color=bubble_color,
                min_weight=min_weight,
                max_bubble_size=max_bubble_size,
                y_min=y_min,
                y_max=y_max,
                show_partial_channels=show_partial_channels,
            )

        self._setup_canvas_style()
        fig, (ax_band, ax_dos) = plt.subplots(
            1,
            2,
            figsize=(9.8, 5.2),
            dpi=self.dpi,
            layout="constrained",
            gridspec_kw={"width_ratios": [2.5, 1.0], "wspace": 0.05},
        )

        freqs = self.res.freqs
        y_bottom = max(-1.5, min(float(np.min(freqs)) * 1.1, -0.15)) if y_min is None else float(y_min)
        y_top = float(np.max(freqs) * 1.10) if y_max is None else float(y_max)
        y_limits = (y_bottom, y_top)

        self._populate_fatbands_axis(
            ax=ax_band,
            y_limits=y_limits,
            bubble_color=bubble_color,
            min_weight=min_weight,
            max_bubble_size=max_bubble_size,
            show_partial_channels=show_partial_channels,
        )

        zpe_str = f" (ZPE = {self.res.zpe_ev:.4f} eV)" if self.res.zpe_ev is not None else ""
        ax_band.set_title(
            f"Unfolded Fat-Bands | {self.res.host_primitive.comment}{zpe_str}",
            fontsize=12.0,
            pad=10,
        )

        property_axes('fatbands', ax_band)
        self._render_dos_panel(ax_dos, y_limits)

        out_path = Path(filename).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path = save_plot(fig, out_path)
        plt.close(fig)
        print(f">>> [UnfoldingPlotter] Property figures exported; first: '{out_path}'")
        return out_path

    def plot_both(
        self,
        prefix: str = "phonon",
        cmap: str = "jet",
        min_weight: float = 0.03,
        *,
        kdos_file: Union[str, Path, None] = None,
        fatbands_file: Union[str, Path, None] = None,
    ) -> Tuple[Path, Path]:
        """
        Executes production figure exports:
          1. <prefix>_kdos.pdf         (Standalone continuous KDOS map)
          2. <prefix>_fatbands.pdf     (Standalone discrete Fat-Band scatter)
        And when 3D BZ DOS data is populated, also exports:
          3. <prefix>_kdos_dos.pdf     (Dual-panel KDOS + DOS/PDOS)
          4. <prefix>_fatbands_dos.pdf (Dual-panel Fat-Bands + DOS/PDOS)
        """
        kdos_path = Path(kdos_file or f"{prefix}_kdos.pdf")
        fatbands_path = Path(fatbands_file or f"{prefix}_fatbands.pdf")

        kdos_path = self.plot_kdos(filename=kdos_path, cmap=cmap)
        fatbands_path = self.plot_fatbands(
            filename=fatbands_path, min_weight=min_weight
        )

        if self.res.dos_omega is not None and self.res.total_dos is not None and len(self.res.dos_omega) > 0:
            self.plot_kdos_with_dos(filename=Path(f"{prefix}_kdos_dos.pdf"), cmap=cmap)
            self.plot_fatbands_with_dos(filename=Path(f"{prefix}_fatbands_dos.pdf"), min_weight=min_weight)

        return kdos_path, fatbands_path

    def plot_ebs(
        self,
        filename: Union[str, Path] = "phonon_unfolding_ebs.pdf",
        **kwargs,
    ) -> Path:
        """Backward-compatible dispatcher: outputs standard continuous KDOS."""
        return self.plot_kdos(filename=filename, **kwargs)


__all__ = ["UnfoldingPlotter", "format_latex_reciprocal_label"]
