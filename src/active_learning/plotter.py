"""Plot recorded force disagreement for offline selection."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from canvas.io.plot_runtime import configured_plot, save_plot


@configured_plot
def plot_uncertainty(result, filename):
    """Save the maximum per-atom force disagreement against input frame index."""
    figure, axis = plt.subplots()
    try:
        for trajectory in result.params["trajectories"]:
            frames = [frame for frame in result.frames if frame.trajectory == trajectory
                      and frame.u_max_ev_per_angstrom is not None]
            if frames:
                axis.plot([frame.frame_index for frame in frames],
                          [frame.u_max_ev_per_angstrom for frame in frames],
                          ".-", label=trajectory)
        for name in ("lower_threshold", "upper_threshold"):
            axis.axhline(result.params[name], linestyle="--", color="gray")
        if axis.get_legend_handles_labels()[0]:
            axis.legend()
        axis.set(xlabel="Input frame index", ylabel="Maximum force disagreement (eV/Å)")
        return save_plot(figure, filename)
    finally:
        plt.close(figure)
