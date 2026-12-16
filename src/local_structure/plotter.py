"""Separate site profiles and grain populations using shared CANVAS settings."""

from pathlib import Path

import numpy as np

from canvas.io.plot_runtime import configured_plot, save_plot


@configured_plot
def plot_sites(rows: list, prefix: Path) -> None:
    """Plot available scalar observations by one-based input site, omitting nulls."""
    import matplotlib.pyplot as plt

    labels = {
        "neighbors": "Coordination number",
        "csp_a2": "Centrosymmetry (Å²)",
        "q4": r"Local $q_4$",
        "q6": r"Local $q_6$",
        "rmsd": "PTM RMSD",
        "volume_a3": "Voronoi volume (Å³)",
        "shear_strain": "Local shear strain",
        "hydrostatic_strain": "Hydrostatic strain",
        "d2min_a2": r"$D^2_{\min}$ (Å²)",
        "ws_distance_a": "Reference site distance (Å)",
        "cluster_id": "Cluster ID (0 = excluded)",
        "fault_type": "FCC planar fault code",
        "grain_id": "Grain population (atoms)",
    }
    for key, label in labels.items():
        values = np.array([row.get(key) for row in rows], dtype=float)
        valid = np.isfinite(values)
        if not valid.any():
            continue
        fig, ax = plt.subplots(layout="constrained")
        try:
            if key == "grain_id":
                ids, counts = np.unique(values.astype(int), return_counts=True)
                ax.bar([str(i) if i else "Unassigned" for i in ids], counts)
                ax.set_xlabel("Grain ID")
            else:
                ax.scatter(np.flatnonzero(valid) + 1, values[valid], s=10)
                ax.set_xlabel("Site index")
            ax.set_ylabel(label)
            save_plot(fig, f"{prefix}_{key}.pdf")
        finally:
            plt.close(fig)


@configured_plot
def plot_network(network: dict, prefix: Path) -> None:
    """Draw unwrapped DXA polylines and separate frame observables."""
    import matplotlib.pyplot as plt

    if network["lines"]:
        fig = plt.figure(layout="constrained")
        try:
            ax = fig.add_subplot(projection="3d")
            for line in network["lines"]:
                ax.plot(*np.asarray(line["points_a"]).T)
            ax.set_box_aspect([np.ptp(lim) for lim in (
                ax.get_xlim(), ax.get_ylim(), ax.get_zlim()
            )])
            ax.set_axis_off()
            save_plot(fig, f"{prefix}_dxa_network.pdf")
        finally:
            plt.close(fig)
    frames = network.get("frames", [])
    if not frames:
        return
    for key, label in (
        ("total_length_a", "Dislocation length (Å)"),
        ("density_m2", r"Dislocation density ($\mathrm{m}^{-2}$)"),
        ("junction_count", "Junction count"),
    ):
        if frames[0][key] is None:
            continue
        fig, ax = plt.subplots(layout="constrained")
        try:
            ax.plot(range(1, len(frames) + 1), [f[key] for f in frames], "o-")
            ax.set(xlabel="Snapshot number", ylabel=label)
            save_plot(fig, f"{prefix}_dxa_{key}.pdf")
        finally:
            plt.close(fig)
