"""Separate parity, static energy and drift figures using shared settings."""

import json

import matplotlib.pyplot as plt
import numpy as np

from canvas.io.plot_runtime import save_plot


def replot_comparison(folder):
    """Render saved comparison figures without evaluating a potential."""
    from .scenarios import export_curves

    report = json.loads((folder / "validation_summary.json").read_text())
    result = report.get("material", {})
    if not result.get("series"):
        raise ValueError("A saved multi-property comparison is required")
    destination = folder / "replot"
    destination.mkdir(exist_ok=True)
    _comparison_plots(destination, result)
    export_curves(destination, result["series"], True, tables=False)
    return report


def plot(folder, report):
    """Limit plotted parity samples while retaining every row in the table."""

    def finish(name, x, y):
        ax.set(xlabel=x, ylabel=y)
        save_plot(fig, folder / (name + ".pdf"))
        plt.close(fig)

    for key in report.get("accuracy", {}).get("all", {}):
        name = key.split("_")[0] + "_parity"
        x, y = np.loadtxt(
            folder / (name + ".dat"), skiprows=1, max_rows=50000, ndmin=2
        ).T
        fig, ax = plt.subplots(layout="constrained")
        ax.scatter(x, y, s=6)
        ax.plot([x.min(), x.max()], [x.min(), x.max()], "k--")
        finish(name, "Reference " + key, "Predicted " + key)
    for prefix in ("element", "config"):
        groups = {
            key.split(":", 1)[1]: row["force_eV_A"]["rmse"]
            for key, row in report.get("accuracy", {}).items()
            if key.startswith(prefix + ":") and "force_eV_A" in row
        }
        if groups:
            fig, ax = plt.subplots(layout="constrained")
            ax.bar(list(groups), list(groups.values()))
            ax.tick_params(axis="x", labelrotation=45)
            finish(prefix + "_errors", prefix.title(), "Force RMSE (eV/Å)")
    if "nve" in report:
        fig, ax = plt.subplots(layout="constrained")
        for row in report["nve"]:
            ax.plot(
                row["time_ps"], row["delta_eV_atom"], label=str(row["step_fs"]) + " fs"
            )
        ax.legend()
        finish("nve_energy_drift", "Time (ps)", "Energy change (eV/atom)")
    if "eos_A3_eV_atom" in report and "series" not in report.get("material", {}):
        fig, ax = plt.subplots(layout="constrained")
        ax.plot(*np.asarray(report["eos_A3_eV_atom"]).T, "o-")
        finish("eos", "Volume (Å³/atom)", "Energy (eV/atom)")
    if "precision" in report:
        rows = report["precision"]["measurements"]
        ratios = [row["error"] / row["tolerance"] for row in rows.values()]
        fig, ax = plt.subplots(layout="constrained")
        ax.barh(list(rows), ratios)
        ax.axvline(1, color="black", linestyle="--")
        ax.set_xscale("symlog", linthresh=1)
        finish("precision", "Absolute difference / tolerance", "")
    if "material" in report:
        rows = [
            row for row in report["material"]["comparisons"] if row["delta"] is not None
        ]
        if rows:
            labels = [f"{r['model']} {r['key']}" for r in rows]
            ratios = [abs(r["delta"]) / r["tolerance"] for r in rows]
            fig, ax = plt.subplots(layout="constrained")
            ax.barh(range(len(rows)), ratios)
            ax.set_yticks(range(len(rows)), labels)
            ax.axvline(1, color="black", linestyle="--")
            ax.set_xscale("symlog", linthresh=1)
            finish("properties", "Absolute difference / tolerance", "")
    if "series" in report.get("material", {}):
        _comparison_plots(folder, report["material"])


def _comparison_plots(folder, result):
    """Use one color per model and one common axis per observable."""
    from matplotlib.collections import LineCollection

    from canvas.io.plot_config import load_plot_config
    from canvas.io.plot_runtime import _ACTIVE_CONFIG

    config = _ACTIVE_CONFIG.get() or load_plot_config()
    series = result["series"]
    first = series["primary"]
    labels = [
        row["label"].upper() if row["label"] != "tersoff" else "Tersoff"
        for row in series.values()
    ]
    if len(set(labels)) < len(labels):
        labels = [f"{key} · {label}" for key, label in zip(series, labels)]

    def style(key, i):
        return config[key][i % len(config[key])]

    def finish(name, xlabel, ylabel, legend=True):
        ax.set(xlabel=xlabel, ylabel=ylabel)
        if legend:
            if name == "phonon_comparison":
                ax.margins(y=0.15)
                ax.legend(
                    loc="upper center", ncols=min(5, len(labels) + 1), frameon=False
                )
            else:
                ax.legend()
        try:
            save_plot(fig, folder / (name + ".pdf"), plot_config=config)
        finally:
            plt.close(fig)

    if "eos_A3_eV_atom" in first:
        fig, ax = plt.subplots(layout="constrained")
        for label, item in zip(labels, series.values()):
            volume, energy = np.asarray(sorted(item["eos_A3_eV_atom"])).T
            ax.plot(volume, energy - energy.min(), "o-", label=label)
        finish(
            "eos_comparison",
            "Volume (Å³/atom)",
            "Energy above sampled minimum (eV/atom)",
        )
    if "clamped_stiffness_GPa" in first:
        fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
        i, j = np.triu_indices(6)
        x = np.arange(len(i))
        width = 0.85 / len(series)
        for n, (label, item) in enumerate(zip(labels, series.values())):
            values = np.asarray(item["clamped_stiffness_GPa"])[i, j]
            ax.bar(
                x + width * (n - (len(series) - 1) / 2),
                values,
                width,
                color=style("line_colors", n),
                label=label,
            )
        ax.set_xticks(x, [f"{a+1}{b+1}" for a, b in zip(i, j)])
        finish("elastic_comparison", "Voigt indices", "Clamped stiffness (GPa)")
    if "bands" in first:
        fig, ax = plt.subplots(figsize=(10, 5.5), layout="constrained")
        path = first["bands"]
        distance = np.asarray(path["distance"])
        for n, (label, item) in enumerate(zip(labels, series.values())):
            curves = [
                segment
                for band in np.asarray(item["bands"]["modes"]).T
                for segment in np.split(
                    np.column_stack((distance, band)), path["breaks"]
                )
            ]
            ax.add_collection(
                LineCollection(
                    curves,
                    colors=style("line_colors", n),
                    linewidths=style("line_widths", n),
                    linestyles=style("line_styles", n),
                    alpha=style("line_alpha", n),
                    label=label,
                )
            )
        if "reference_THz" in result:
            y = np.asarray(result["reference_THz"])
            stride = max(1, int(np.ceil(len(y) / 100)))
            ax.scatter(
                np.repeat(distance[::stride], y.shape[1]),
                y[::stride].ravel(),
                s=12,
                edgecolors="black",
                facecolors="none",
                label="Reference",
            )
        if "sparse_points" in result:
            pairs = [
                (x, r)
                for x, group in zip(distance, result["sparse_points"])
                for r in group
            ]
            ax.errorbar(
                [x for x, r in pairs],
                [r["value"] for x, r in pairs],
                yerr=[r["sigma"] for x, r in pairs],
                fmt="o",
                color="black",
                markerfacecolor="none",
                capsize=2,
                label="Reference",
            )
        if path["labels"]:
            ax.set_xticks(
                path["ticks"], [s.replace("GAMMA", "Γ") for s in path["labels"]]
            )
            ax.grid(axis="x", alpha=0.35)
        ax.autoscale_view()
        if len(distance) == 1:
            ax.scatter(
                np.zeros(len(series) * len(first["bands"]["modes"][0])),
                np.asarray([v["bands"]["modes"][0] for v in series.values()]).ravel(),
                c=np.repeat(
                    [style("line_colors", i) for i in range(len(series))],
                    len(first["bands"]["modes"][0]),
                ),
            )
        ax.margins(x=0)
        finish(
            "phonon_comparison",
            "Wave vector" if path["labels"] else "Reference path distance (Å⁻¹)",
            "Frequency (THz)",
        )
    if "dos" in first:
        for element in [None, *first["dos"]["projected"]]:
            if element is not None and not element.isalnum():
                raise ValueError("Invalid projected DOS element")
            fig, ax = plt.subplots(layout="constrained")
            for label, item in zip(labels, series.values()):
                dos = item["dos"]
                y = dos["total"] if element is None else dos["projected"][element]
                ax.plot(dos["frequency"], y, label=label)
            stem = (
                "phonon_dos_comparison" if element is None else f"phonon_pdos_{element}"
            )
            finish(stem, "Frequency (THz)", f"{element or 'Total'} DOS (modes/THz)")
    if "performance" in first:
        fig, ax = plt.subplots(layout="constrained")
        ax.barh(
            labels,
            [item["performance"]["atoms_s"] for item in series.values()],
            color=config["line_colors"],
        )
        finish("performance", "Throughput (atoms/s)", "", False)
    if result["ranking"]:
        fig, ax = plt.subplots(layout="constrained")
        rows = result["ranking"]
        ax.barh(
            [row["model"] for row in rows],
            [row["score"] for row in rows],
            color=config["line_colors"],
        )
        ax.invert_yaxis()
        finish("accuracy_comparison", "Tolerance-normalized RMSE", "", False)
    fig, ax = plt.subplots(figsize=(9, 2 + 0.55 * len(series)), layout="constrained")
    ax.axis("off")
    scores = {row["model"]: row["score"] for row in result["ranking"]}
    rows = []
    for name, item in series.items():
        values = result["models"][name]
        cells = [
            values.get("equilibrium_volume_A3_atom"),
            values.get("bulk_modulus_GPa"),
            values.get("gamma_max_THz"),
            scores.get(name),
            item.get("performance", {}).get("milliseconds"),
        ]
        rows.append(
            [name, item["label"], *["—" if x is None else f"{x:.5g}" for x in cells]]
        )
    ax.table(
        cellText=rows,
        colLabels=[
            "ID",
            "Potential",
            "V₀ (Å³/atom)",
            "B₀ (GPa)",
            "Γ max (THz)",
            "Score",
            "Time (ms)",
        ],
        loc="center",
        cellLoc="center",
    ).scale(1, 1.6)
    ax.set_title(
        "Potential comparison   /   Recommended model   "
        + (result["recommended"] or "undetermined")
    )
    finish("validation_summary", "", "", False)

    if result.get("reliability"):
        fig, ax = plt.subplots(
            figsize=(11, 2 + 0.55 * len(series)), layout="constrained"
        )
        ax.axis("off")
        fields = (
            "reference",
            "ambiguous_points",
            "domain",
            "stability",
            "convergence",
            "milliseconds",
        )
        rows = [
            [
                name,
                *[
                    (
                        "—"
                        if row[k] is None
                        else f"{row[k]:.4g}" if k == "milliseconds" else str(row[k])
                    )
                    for k in fields
                ],
            ]
            for name, row in result["reliability"].items()
        ]
        ax.table(
            cellText=rows,
            colLabels=[
                "ID",
                "Reference",
                "Ambiguous",
                "Domain",
                "Stability",
                "Scan",
                "Time (ms)",
            ],
            loc="center",
            cellLoc="center",
        ).scale(1, 1.6)
        ax.set_title("Evidence by potential")
        finish("reliability", "", "", False)
