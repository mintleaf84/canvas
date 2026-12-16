"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.crystor.plotter
Author: CANVAS Core Development Team

Publication-quality scientific visualization suite for Crystal Structure Prediction (CSP):
1. Energy-Volume (E-V) / Enthalpy-Volume (H-V) / E-Area / E-Rg Landscape.
2. Relative Energy Ranking Ladder with Thermal Energy Thresholds.
3. Space/Layer/Point Group Basin Hit Frequency Distribution.
4. Radial Distribution Function (RDF) Topological Fingerprint Overlays.
5. Unified 4-Panel Executive CSP Dashboard.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Dict, List, Optional
import numpy as np

# Non-interactive backend initialization for headless computing environments
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


from canvas.io.plot_export import property_axes
from canvas.io.plot_runtime import (
    add_colorbar,
    configured_plotter,
    save_plot,
)


@configured_plotter
class CrystorPlotter:
    """
    Scientific graphics generator tailored for crystal structure prediction analysis.
    """

    def __init__(
        self,
        output_directory: Path,
        output_prefix: str = "crystor",
        dpi: int = 300,
    ) -> None:
        self.output_directory = Path(output_directory).resolve()
        self.output_prefix = output_prefix
        self.dpi = dpi
        self.output_directory.mkdir(parents=True, exist_ok=True)

        plt.rcParams.update({
            "font.size": 11,
            "axes.labelsize": 12,
            "axes.titlesize": 13,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "figure.titlesize": 14,
            "axes.linewidth": 1.2,
            "xtick.major.width": 1.2,
            "ytick.major.width": 1.2,
        })

    def plot_dashboard(
        self,
        all_trials: List[Dict[str, Any]],
        unique_phases: List[Any],
        target_pressure: float = 0.0,
        dimension: str = "3D",
        filename: Optional[str] = None,
    ) -> Path:
        """
        Synthesizes a unified 4-panel executive dashboard summarizing the CSP search.
        """
        if filename is None:
            filename = f"{self.output_prefix}_dashboard.pdf"
        out_path = self.output_directory / filename

        fig, axs = plt.subplots(2, 2, figsize=(14, 11), constrained_layout=True)
        for name, axis in zip(
            ('energy_landscape', 'energy_ranking', 'symmetry', 'fingerprint'),
            axs.flat,
        ):
            property_axes(name, axis)
        fig.suptitle(
            f"Crystal Structure Prediction (AIRSS) Landscape -- {Path(self.output_prefix).name}",
            fontweight="bold",
        )

        metric_name = "Enthalpy" if target_pressure != 0.0 else "Energy"
        metric_key = "enthalpy_per_atom" if target_pressure != 0.0 else "energy_per_atom"

        dim_tag = dimension.upper()
        if dim_tag == "2D":
            geo_axis_label = r"Area per atom ($\mathrm{\AA^2/atom}$)"
            geo_panel_title = f"A. {metric_name}-Area Landscape"
        elif dim_tag == "0D":
            geo_axis_label = r"Radius of Gyration $R_g$ ($\mathrm{\AA}$)"
            geo_panel_title = f"A. {metric_name}-$R_g$ Landscape"
        elif dim_tag == "1D":
            geo_axis_label = r"Axial length per atom ($\mathrm{\AA/atom}$)"
            geo_panel_title = f"A. {metric_name}-Length Landscape"
        else:
            geo_axis_label = r"Volume per atom ($\mathrm{\AA^3/atom}$)"
            geo_panel_title = f"A. {metric_name}-Volume Landscape"

        # ----------------------------------------------------------------------
        # Panel 1: Energy/Enthalpy vs. Geometric Metric Landscape
        # ----------------------------------------------------------------------
        ax_ev = axs[0, 0]
        from canvas.crystor.result import CrystorResult

        all_geos = [t.get("geometric_metric_val", t.get("volume_per_atom")) for t in all_trials if t.get(metric_key) is not None]
        all_vals = [t[metric_key] for t in all_trials if t.get(metric_key) is not None]

        if all_geos and all_vals:
            ax_ev.scatter(
                all_geos, all_vals,
                c="silver", edgecolors="gray", s=45, alpha=0.6,
                label=f"All Evaluated Trials ({len(all_geos)})",
            )

        u_geos = []
        u_vals = []
        for s in unique_phases:
            if getattr(s, "info", {}).get(metric_key) is not None:
                _, g_val = CrystorResult._compute_geometric_metric(s, dimension)
                u_geos.append(g_val)
                u_vals.append(s.info[metric_key])

        if u_geos and u_vals:
            scatter = ax_ev.scatter(
                u_geos, u_vals,
                c=range(1, len(u_geos) + 1), cmap="plasma_r", s=110,
                edgecolors="black", linewidths=1.2, zorder=5,
                label=f"Unique Polymorphs ({len(u_geos)})",
            )
            cbar = add_colorbar(fig, scatter, ax=ax_ev)
            cbar.set_label("Thermodynamic Rank")

            if len(u_geos) >= 1:
                spg_gs = getattr(unique_phases[0], "info", {}).get("space_group", "GS")
                ax_ev.annotate(
                    f"#1 {spg_gs}\n({u_geos[0]:.2f}, {u_vals[0]:.2f})",
                    xy=(u_geos[0], u_vals[0]),
                    xytext=(u_geos[0] + 0.1 * np.ptp(u_geos or [1.0]), u_vals[0] + 0.15),
                    arrowprops=dict(arrowstyle="->", color="darkred", lw=1.2),
                    fontsize=9, fontweight="bold", color="darkred",
                )

        ax_ev.set_xlabel(geo_axis_label)
        ax_ev.set_ylabel(f"{metric_name} (eV/atom)")
        ax_ev.set_title(geo_panel_title)
        ax_ev.grid(True, linestyle="--", alpha=0.5)

        h_ev, l_ev = ax_ev.get_legend_handles_labels()
        if h_ev:
            ax_ev.legend(loc="upper right")

        # ----------------------------------------------------------------------
        # Panel 2: Thermodynamic Energy Ranking Ladder
        # ----------------------------------------------------------------------
        ax_rank = axs[0, 1]
        if unique_phases and u_vals:
            base_val = u_vals[0]
            rel_energies = [(val - base_val) * 1000.0 for val in u_vals]
            ranks = list(range(1, len(rel_energies) + 1))
            spg_labels = [
                getattr(s, "info", {}).get("space_group", f"#{r}")
                for r, s in enumerate(unique_phases, start=1)
            ]

            bars = ax_rank.bar(
                ranks, rel_energies,
                color="#2b5c8f", edgecolor="black", width=0.6, alpha=0.85
            )
            for bar, rel in zip(bars, rel_energies):
                ax_rank.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() + max(10.0, rel * 0.03),
                    f"{rel:.1f}",
                    ha="center", va="bottom", fontsize=8,
                )

            ax_rank.axhline(
                25.85, color="crimson", linestyle="--", linewidth=1.2,
                label=r"Thermal Energy $k_B T$ @ 300 K (25.8 meV)",
            )
            ax_rank.set_xticks(ranks)
            ax_rank.set_xticklabels(spg_labels, rotation=35, ha="right")
            ax_rank.set_ylabel(f"Relative {metric_name} (meV/atom)")
            ax_rank.set_title("B. Polymorph Thermodynamic Hierarchy")
            ax_rank.grid(True, axis="y", linestyle="--", alpha=0.5)
            ax_rank.legend(loc="upper left")

        # ----------------------------------------------------------------------
        # Panel 3: Symmetry Group Basin Hit Distribution
        # ----------------------------------------------------------------------
        ax_sg = axs[1, 0]
        spg_counts: Dict[str, int] = {}
        for trial in all_trials:
            sg = trial.get("relaxed_space_group") or trial.get("initial_space_group", "Unknown")
            spg_counts[sg] = spg_counts.get(sg, 0) + 1

        if spg_counts:
            sorted_sg = sorted(spg_counts.items(), key=lambda x: x[1], reverse=True)[:10]
            sg_names = [k for k, _ in sorted_sg]
            sg_hits = [v for _, v in sorted_sg]

            ax_sg.barh(
                sg_names, sg_hits,
                color="#2e8b57", edgecolor="black", height=0.6, alpha=0.85
            )
            ax_sg.invert_yaxis()
            ax_sg.set_xlabel("Recorded Trial Count (Sampling-Dependent)")
            ax_sg.set_title("C. Symmetry Funnel Sampling Distribution")
            ax_sg.grid(True, axis="x", linestyle="--", alpha=0.5)

        # ----------------------------------------------------------------------
        # Panel 4: RDF Topological Fingerprint Comparison
        # ----------------------------------------------------------------------
        ax_rdf = axs[1, 1]
        from canvas.crystor.fingerprint import compute_rdf_fingerprint
        top_k = min(5, len(unique_phases))
        r_max = 8.0
        num_bins = 80
        r_axis = (np.arange(num_bins)+.5)*r_max/num_bins

        colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
        for i in range(top_k):
            s = unique_phases[i]
            sg_name = getattr(s, "info", {}).get("space_group", f"Phase_{i+1}")
            fp = compute_rdf_fingerprint(s, r_max=r_max, num_bins=num_bins)
            ax_rdf.plot(
                r_axis, fp + i * 0.18,
                label=f"Rank #{i+1} ({sg_name[:12]})",
                color=colors[i % len(colors)], linewidth=1.6,
            )

        ax_rdf.set_xlabel(r"Pair Distance $r$ ($\mathrm{\AA}$)")
        ax_rdf.set_ylabel(r"Smoothed Fingerprint $g(r)$ + Offset")
        ax_rdf.set_title("D. Top Polymorph Structural Fingerprints (RDF)")
        ax_rdf.grid(True, linestyle="--", alpha=0.5)

        h_rdf, l_rdf = ax_rdf.get_legend_handles_labels()
        if h_rdf:
            ax_rdf.legend(loc="upper right")

        out_path = save_plot(fig, out_path, dpi=self.dpi)
        plt.close(fig)

        sys.stdout.write(f">>> [CrystorPlotter] Executive dashboard saved to: '{out_path}'\n")
        sys.stdout.flush()
        return out_path


__all__ = ["CrystorPlotter"]