"""One figure per fracture observable using shared CANVAS styles."""

import matplotlib.pyplot as plt
import numpy as np

from canvas.fracture.analysis import uber
from canvas.io.plot_export import property_axes
from canvas.io.plot_runtime import configured_plotter, save_plot


@configured_plotter
class FracturePlotter:
    """Compare opening scans with the fitted tensile branches."""

    def __init__(self, result, plot_config=None):
        self.result = result

    def plot(self, prefix):
        """Export energy and traction on resolved tensile branches."""
        config = self.plot_config
        colors = config["line_colors"]
        files = []
        for idx, (key, ylabel) in enumerate(
            [
                ("change_j_m2", "Energy change (J/m²)"),
                ("traction_gpa", "Traction (GPa)"),
            ]
        ):
            fig, ax = plt.subplots()
            try:
                prop = ("energy", "traction")[idx]
                property_axes("fracture_" + prop, ax)
                resolved = all(r["uber"] for r in self.result.curves.values())
                for i, (name, r) in enumerate(self.result.curves.items()):
                    color = colors[i % len(colors)]
                    x, y = r["shift_a"], r[key]
                    if resolved:
                        opening = np.asarray(r["opening_a"])
                        mask = opening > 0
                        x = np.r_[0, opening[mask]]
                        values = r["rise_j_m2"] if idx == 0 else r[key]
                        y = np.r_[0, np.asarray(values)[mask]]
                    ax.plot(x, y, color=color, label=name.capitalize())
                    if resolved:
                        grid = np.linspace(0, max(x), 160)
                        fit = uber(
                            grid, r["equilibrium_work_j_m2"], r["uber"]["length_a"]
                        )
                        ax.plot(
                            grid,
                            fit[idx],
                            "--",
                            color=color,
                            label=name.capitalize() + " UBER",
                        )
                xlabel = (
                    "Opening from equilibrium (Å)"
                    if resolved
                    else "Shift from input (Å)"
                )
                if self.result.curves["clean"].get("relax_atoms"):
                    xlabel = "Grip displacement (Å)"
                ax.set(xlabel=xlabel, ylabel=ylabel)
                if config["show_legend"]:
                    ax.legend(loc=config["legend_location"])
                files.append(
                    save_plot(fig, f"{prefix}_fracture_{prop}.pdf", plot_config=config)
                )
            finally:
                plt.close(fig)
        return files
