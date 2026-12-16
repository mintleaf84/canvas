"""Independent energy plots for sampled segregation and binding sites."""

import matplotlib.pyplot as plt

from canvas.io.plot_export import property_axes
from canvas.io.plot_runtime import configured_plotter, save_plot


@configured_plotter
class SegregationPlotter:
    """Display each sampled site without interpolation."""

    def __init__(self, result, plot_config=None):
        self.result = result

    def plot(self, prefix):
        """Save layer and pair-distance figures when applicable."""
        plots = [("segregation", "layer", "Atomic layer")]
        if self.result.vacancy_site:
            plots.append(("binding", "distance_a", "Initial pair distance (Å)"))
        files = []
        for index, (name, key, xlabel) in enumerate(plots):
            fig, ax = plt.subplots()
            try:
                property_axes("segregation_" + name, ax)
                colors = self.plot_config["line_colors"]
                ax.axhline(0, color="0.5", linestyle="--", linewidth=0.8)
                ax.scatter(
                    [r[key] for r in self.result.rows],
                    [r[name + "_ev"] for r in self.result.rows],
                    color=colors[index % len(colors)],
                )
                ax.set(xlabel=xlabel, ylabel=name.capitalize() + " energy (eV)")
                if key == "layer" and len(self.result.layers) <= 16:
                    ax.set_xticks([r["layer"] for r in self.result.layers])
                files.append(
                    save_plot(fig, f"{prefix}_{name}.pdf", plot_config=self.plot_config)
                )
            finally:
                plt.close(fig)
        return files
