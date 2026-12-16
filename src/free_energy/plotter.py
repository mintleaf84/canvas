"""Independent PMF, contour and heat map exports with shared CANVAS settings."""

import numpy as np

from canvas.io.plot_config import colorbar_options, contour_options, load_plot_config
from canvas.io.plot_runtime import save_plot


def plot_profile(data, prefix):
    """Draw the measured support without filling unsampled cells."""
    import matplotlib.pyplot as plt

    config = load_plot_config()
    units = {
        "distance": " (Å)",
        "com_distance": " (Å)",
        "angle": " (rad)",
        "dihedral": " (rad)",
    }
    labels = [
        spec["kind"].replace("_", " ").capitalize() + units.get(spec["kind"], "")
        for spec in data.get("collective_variables", [])
    ] or ["CV 1", "CV 2"]
    free = np.asarray(data["pmf_ev"], dtype=float)
    edges = data["bin_edges"]
    if free.ndim == 1:
        x = np.asarray(edges)
        fig, ax = plt.subplots(layout="constrained")
        ax.plot((x[:-1] + x[1:]) / 2, free, "o-")
        ax.set(xlabel=labels[0], ylabel="Relative free energy (eV)")
        save_plot(fig, f"{prefix}_pmf.pdf", plot_config=config)
        plt.close(fig)
        return
    x, y = map(np.asarray, edges)
    for name in ("heatmap", "contour"):
        fig, ax = plt.subplots(layout="constrained")
        opts = contour_options(config)
        if name == "heatmap":
            opts.pop("levels")
            obj = ax.pcolormesh(x, y, free.T, **opts)
        else:
            if min(free.shape) < 2 or not np.isfinite(free).any():
                plt.close(fig)
                continue
            obj = ax.contourf(
                (x[:-1] + x[1:]) / 2,
                (y[:-1] + y[1:]) / 2,
                free.T,
                corner_mask=False,
                **opts,
            )
        if config["display_colorbar"]:
            fig.colorbar(
                obj,
                ax=ax,
                label="Relative free energy (eV)",
                **colorbar_options(config),
            )
        ax.set(xlabel=labels[0], ylabel=labels[1])
        save_plot(fig, f"{prefix}_{name}.pdf", plot_config=config)
        plt.close(fig)
