"""Separate defect energy plots using the shared CANVAS plot settings."""

import matplotlib.pyplot as plt

from canvas.io.plot_export import property_axes
from canvas.io.plot_runtime import configured_plotter, save_plot


@configured_plotter
class DefectPlotter:
    """Plot representative energies in the same order as the text report."""

    def __init__(self, result, plot_config=None):
        self.result = result

    def plot(self, prefix):
        """Save one figure per available scalar property."""
        files = []
        for key, label in (
            ("formation_ev", "Formation energy"),
            ("binding_ev", "Binding energy"),
            ("forward_ev", "Forward barrier"),
            ("reverse_ev", "Reverse barrier"),
        ):
            rows = self.result.candidates
            if not rows or key not in rows[0]:
                continue
            fig, ax = plt.subplots()
            try:
                x = list(range(1, len(rows) + 1))
                ax.bar(
                    x,
                    [row[key] for row in rows],
                    color=self.plot_config["line_colors"][0],
                )
                if len(x) <= 20:
                    ax.set_xticks(x)
                ax.set_xlabel("Candidate ID")
                ax.set_ylabel(f"{label} (eV)")
                name = key.removesuffix("_ev")
                property_axes(name, ax)
                files.append(
                    save_plot(fig, f"{prefix}_{name}.pdf", plot_config=self.plot_config)
                )
            finally:
                plt.close(fig)
        return files
