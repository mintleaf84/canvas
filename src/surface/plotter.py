"""Separate surface-property plots and a frameless Wulff solid."""

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

from canvas.io.plot_export import property_axes
from canvas.io.plot_runtime import configured_plotter, save_plot


@configured_plotter
class SurfacePlotter:
    """Draw one figure for each applicable scalar series."""

    def __init__(self, result, plot_config=None):
        self.result = result

    def plot(self, prefix):
        """Export the data under the active plot configuration."""
        rows = self.result.rows
        files = []

        def save(fig, ax, name):
            property_axes(name, ax)
            try:
                files.append(
                    save_plot(fig, f"{prefix}_{name}.pdf", plot_config=self.plot_config)
                )
            finally:
                plt.close(fig)

        if "shift_a" in rows[0]:
            row = rows[0]
            for key, label in (
                ("change_j_m2", "Separation work (J/m²)"),
                ("traction_gpa", "Normal traction (GPa)"),
            ):
                fig, ax = plt.subplots()
                ax.plot(row["shift_a"], row[key])
                ax.set(xlabel="Rigid displacement (Å)", ylabel=label)
                save(fig, ax, key)
        elif self.result.checks:
            for key, x, label in (
                ("layers", "layers", "Atomic planes"),
                ("vacuum", "vacuum_a", "Vacuum (Å)"),
            ):
                series = [r for r in rows if r["scan"] == key]
                fig, ax = plt.subplots()
                ax.plot([r[x] for r in series], [r["gamma_j_m2"] for r in series], "o-")
                ax.set(xlabel=label, ylabel="Surface energy (J/m²)")
                save(fig, ax, key)
        else:
            single = all("gamma_j_m2" in r for r in rows)
            fig, ax = plt.subplots()
            labels = [
                (
                    "(" + " ".join(map(str, r["hkl"])) + ")"
                    if self.result.shape
                    else r["structure_id"]
                )
                for r in rows
            ]
            colors = self.plot_config["line_colors"]
            ax.bar(
                labels,
                [r["gamma_j_m2" if single else "excess_sum_j_m2"] for r in rows],
                color=[colors[i % len(colors)] for i in range(len(rows))],
            )
            ax.set(
                xlabel="Miller indices" if self.result.shape else "Slab ID",
                ylabel=("Surface energy" if single else "Two-face excess") + " (J/m²)",
            )
            save(fig, ax, "energy")
            if self.result.mode == "stress":
                fig, ax = plt.subplots()
                for offset, (i, j, label) in enumerate(
                    [(0, 0, "xx"), (1, 1, "yy"), (0, 1, "xy")]
                ):
                    data = [
                        r["stress_n_m" if single else "stress_sum_n_m"][i][j]
                        for r in rows
                    ]
                    ax.bar(
                        np.arange(len(rows)) + 0.24 * (offset - 1),
                        data,
                        width=0.22,
                        label=label,
                    )
                ax.set_xticks(np.arange(len(rows)), labels)
                ax.set(
                    xlabel="Slab ID",
                    ylabel=("Surface stress" if single else "Two-face stress")
                    + " (N/m)",
                )
                if self.plot_config["show_legend"]:
                    ax.legend()
                save(fig, ax, "stress")
        if self.result.shape:
            shape = self.result.shape
            vertices = np.array(shape["vertices"])
            colors = self.plot_config["line_colors"]
            fig = plt.figure()
            ax = fig.add_subplot(projection="3d")
            for face in shape["faces"]:
                pts = vertices[face["indices"]]
                ax.add_collection3d(
                    Poly3DCollection(
                        [pts],
                        edgecolors="white",
                        linewidths=0.65,
                        facecolors=colors[face["family"] % len(colors)],
                    )
                )
            r = abs(vertices).max() * 1.03
            ax.set(xlim=(-r, r), ylim=(-r, r), zlim=(-r, r))
            ax.set_box_aspect((1, 1, 1))
            ax.set_axis_off()
            if self.plot_config["show_legend"]:
                handles = [
                    Patch(
                        color=colors[i % len(colors)],
                        label="("
                        + " ".join(map(str, row["hkl"]))
                        + f")  {row['area_fraction']:.1%}",
                    )
                    for i, row in enumerate(rows)
                    if row["area_fraction"] > 0
                ]
                fig.legend(
                    handles=handles,
                    loc="lower center",
                    ncol=min(3, len(handles)),
                    fontsize=9,
                )
            save(fig, ax, "wulff")
        return files
