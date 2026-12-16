"""Interface energy and lateral registry plots."""

import matplotlib.pyplot as plt
import numpy as np

from canvas.io.plot_export import property_axes
from canvas.io.plot_runtime import configured_plotter, save_plot


@configured_plotter
class InterfacePlotter:
    """Display the measured registries without interpolating untested sites."""

    def __init__(self, result, plot_config=None):
        self.result = result

    def plot(self, prefix):
        """Save one PDF per applicable observable."""
        result = self.result
        label = {
            "adhesion": "Work of adhesion",
            "formation": "Interface excess",
            "grain_boundary": "Grain boundary energy",
        }[result.mode]
        files = []
        for key in ("energy", "registry"):
            if key == "registry" and len(result.rows) == 1:
                continue
            fig, ax = plt.subplots()
            try:
                property_axes("interface_" + key, ax)
                if key == "energy":
                    ax.bar(
                        [r["id"] for r in result.rows],
                        [r["value_j_m2"] for r in result.rows],
                        color=self.plot_config["line_colors"][0],
                    )
                    ax.set(xlabel="Registry ID", ylabel=label + " (J/m²)")
                    if len(result.rows) <= 16:
                        ax.set_xticks(range(1, len(result.rows) + 1))
                else:
                    points = np.array([r["shift"] for r in result.rows])
                    artist = ax.scatter(
                        *points.T,
                        c=[r["relative_mj_m2"] for r in result.rows],
                        cmap=self.plot_config["color_map"],
                        marker="s",
                        s=120,
                    )
                    ax.set(
                        xlabel="Fractional shift u",
                        ylabel="Fractional shift v",
                        xlim=(-0.05, 1.05),
                        ylim=(-0.05, 1.05),
                        aspect="equal",
                    )
                    if self.plot_config["display_colorbar"]:
                        fig.colorbar(
                            artist,
                            ax=ax,
                            label="Relative energy (mJ/m²)",
                            shrink=self.plot_config["colorbar_shrink"],
                            orientation=self.plot_config["colorbar_orientation"],
                        )
                files.append(
                    save_plot(
                        fig,
                        f"{prefix}_interface_{key}.pdf",
                        plot_config=self.plot_config,
                    )
                )
            finally:
                plt.close(fig)
        return files
