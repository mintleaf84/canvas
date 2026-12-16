"""Export separate growth-velocity and resolved melting-temperature figures."""

from canvas.io.plot_config import load_plot_config
from canvas.io.plot_export import export_properties


def plot_coexistence(summary, directory, params):
    """Plot valid replica averages and the independently resolved bracket."""
    from matplotlib import pyplot as plt

    config = load_plot_config(params, launch_dir=params.get("__config_directory__"))
    rows = [row for row in summary["temperatures"] if row["velocity_m_s"] is not None]
    if not rows:
        return
    with config.context():
        figure, axis = plt.subplots()
        try:
            axis.axhline(0, color="0.5", linestyle="--")
            for row in rows:
                velocity = row["velocity_m_s"]
                interval = row["interval_95_m_s"]
                width = None if interval is None else interval[1] - velocity
                axis.errorbar(row["temperature_k"], velocity, yerr=width,
                              color=config["line_colors"][0], fmt="o", capsize=3)
            axis.set(xlabel="Temperature (K)", ylabel="Growth velocity (m/s)")
            config.apply(figure)
            output = config.output_path(directory / "growth_velocity.pdf")
            export_properties(figure, output, config, {"bbox_inches": "tight"})
        finally:
            plt.close(figure)

        if summary["bracket_k"] is None:
            return
        figure, axis = plt.subplots()
        try:
            lo, hi = summary["bracket_k"]
            estimate = summary["melting_temperature_k"]
            axis.hlines(0, lo, hi, color=config["line_colors"][0],
                        label="Opposite-sign bracket")
            axis.plot(estimate, 0, "o", color=config["marker_colors"][0],
                      label="Interpolated zero")
            axis.set(xlabel="Melting temperature (K)", yticks=[])
            axis.legend()
            config.apply(figure)
            output = config.output_path(directory / "melting_temperature.pdf")
            export_properties(figure, output, config, {"bbox_inches": "tight"})
        finally:
            plt.close(figure)
