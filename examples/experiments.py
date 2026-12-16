"""Compare native calculation results with fixed experimental reference inputs.

Reference values are never fitted, rescaled, or used as numerical pass/fail
thresholds. Mismatched temperature, thermodynamic definitions, and sample
conditions are stated in the reference file and in every comparison report.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from canvas.constants import THZ_TO_CM_MINUS_ONE
from canvas.io.plot_runtime import configured_plot, save_plot

EXPECTED_UNITS = {
    "b0": "GPa",
    "c11": "GPa",
    "c12": "GPa",
    "c44": "GPa",
    "youngs_2d_mean": "N/m",
    "gamma_optical_cm1": "cm^-1",
    "cp": "J/mol-atom/K",
}


def read_reference(path):
    """Validate the local, versioned experimental data file without inference."""
    reference = json.loads(Path(path).read_text())
    if reference.get("reference_version") != "1.0":
        raise ValueError("Unsupported experimental reference version")
    if reference.get("reference_kind") == "validation_plan":
        if not reference.get("checks") or not reference.get("description"):
            raise ValueError("Validation plans require checks and a description")
        return reference
    if not reference.get("comparison_conditions") or not reference.get("sources"):
        raise ValueError("Experimental conditions and sources are required")
    observables = reference.get("observables", [])
    if not observables:
        raise ValueError("An example must declare experimental observables")
    for record in observables:
        name = record["property"]
        if name not in EXPECTED_UNITS or record.get("unit") != EXPECTED_UNITS[name]:
            raise ValueError(f"Unknown observable or incompatible units: {name}")
        if type(record["value"]) not in (int, float) or not np.isfinite(
            record["value"]
        ):
            raise ValueError("Experimental values must be finite numbers")
        uncertainty = record.get("uncertainty")
        if uncertainty is not None and (
            not np.isfinite(uncertainty) or uncertainty <= 0
        ):
            raise ValueError("A reported uncertainty must be positive")
        citation = reference["sources"][record["source_index"]]
        if not citation.get("url") or not citation.get("title"):
            raise ValueError("Experimental sources require a title and URL")
        if name == "cp":
            lower, upper = citation["validity_temperature_k"]
            if not lower <= record["temperature_k"] <= upper:
                raise ValueError(
                    "Heat-capacity reference is outside its validity range"
                )
    return reference


def calculated_value(result, record):
    """Extract the requested physical quantity using native result units."""
    name = record["property"]
    if name == "b0":
        value = float(result.b0_gpa)
    elif name in ("c11", "c12", "c44"):
        if getattr(result, "is_2d", False) or getattr(result, "is_1d", False):
            raise ValueError("Bulk elastic references require a 3D stiffness tensor")
        matrix = np.asarray(result.stiffness_matrix, dtype=float)
        if matrix.shape != (6, 6):
            raise ValueError("Expected a 6x6 bulk stiffness matrix")
        position = {"c11": (0, 0), "c12": (0, 1), "c44": (3, 3)}[name]
        value = float(matrix[position])
    elif name == "youngs_2d_mean":
        if not result.is_2d:
            raise ValueError("Graphene comparison requires native 2D elastic results")
        value = float(np.mean(result.youngs_2d))
    elif name == "gamma_optical_cm1":
        qpoints = np.asarray(result.q_coords_frac, dtype=float)
        wrapped = qpoints - np.rint(qpoints)
        gamma = np.flatnonzero(np.linalg.norm(wrapped, axis=1) < 1e-8)
        if not len(gamma) or result.num_prim != 2 or result.bands.shape[1] != 6:
            raise ValueError("Expected Gamma and a two-atom diamond primitive spectrum")
        optical = np.sort(result.bands[gamma[0]])[-3:]
        if not np.isfinite(optical).all() or np.min(optical) <= 0:
            raise ValueError(
                "Gamma optical modes must have finite positive frequencies"
            )
        value = float(np.mean(optical) * THZ_TO_CM_MINUS_ONE)
    elif name == "cp":
        temperature = np.asarray(result.temperatures, dtype=float)
        heat_capacity = np.asarray(result.cp, dtype=float)
        target = float(record["temperature_k"])
        if (
            len(temperature) < 2
            or heat_capacity.shape != temperature.shape
            or not np.all(np.diff(temperature) > 0)
            or not temperature[0] <= target <= temperature[-1]
        ):
            raise ValueError(
                "Cp comparison requires covered, strictly ordered temperatures"
            )
        if result.num_prim <= 0:
            raise ValueError("The reference cell must contain atoms")
        value = float(np.interp(target, temperature, heat_capacity) / result.num_prim)
    else:
        raise ValueError(name)
    if not np.isfinite(value):
        raise ValueError(f"Non-finite calculated observable: {name}")
    return value


@configured_plot
def plot_comparison(rows, filename):
    """Save one experimental comparison property per PDF using shared presets."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7, 4.5), layout="constrained")
    try:
        calculated = np.array([row["calculated"] for row in rows])
        experimental = np.array([row["experimental"] for row in rows])
        if all(row["property"] == "cp" for row in rows):
            x = np.array([row["temperature_k"] for row in rows])
            axis.plot(x, calculated, "o-", label="QHA lattice Cp")
            axis.plot(x, experimental, "s--", label="NIST total Cp")
            axis.set_xlabel("Temperature (K)")
        else:
            x = np.arange(len(rows))
            axis.bar(x - 0.18, calculated, width=0.36, label="Calculation")
            axis.bar(x + 0.18, experimental, width=0.36, label="Experiment")
            for index, row in enumerate(rows):
                if row["uncertainty"] is not None:
                    axis.errorbar(
                        index + 0.18,
                        experimental[index],
                        yerr=row["uncertainty"],
                        color="black",
                        capsize=3,
                    )
            axis.set_xticks(x, [row["property"] for row in rows])
        axis.set_ylabel(rows[0]["unit"])
        axis.set_title("Experimental comparison; conditions listed in report")
        axis.legend()
        save_plot(figure, filename)
    finally:
        plt.close(figure)


def compare_experiment(results, reference_path, directory):
    """Print and save calculated/reference values and signed differences."""
    reference = read_reference(reference_path)
    if reference.get("reference_kind") == "validation_plan":
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        text = "CANVAS VALIDATION GUIDANCE (NOT EXPERIMENTAL VALIDATION)\n"
        text += reference["comparison_conditions"] + "\n"
        text += "\n".join(reference["checks"]) + "\n"
        print(text)
        (directory / "validation_guidance.txt").write_text(text)
        return {}
    rows = []
    for record in reference["observables"]:
        job = record.get("job")
        if job is None:
            if len(results) != 1:
                raise ValueError("A multi-job reference must identify its result job")
            job = next(iter(results))
        calculated = calculated_value(results[job], record)
        experimental = float(record["value"])
        difference = calculated - experimental
        relative = 100 * difference / experimental if experimental != 0 else np.nan
        rows.append(
            {
                **record,
                "calculated": calculated,
                "experimental": experimental,
                "difference": difference,
                "relative_error_percent": relative,
                "uncertainty": record.get("uncertainty"),
            }
        )
    lines = [
        "CANVAS EXPERIMENTAL COMPARISON",
        reference["description"],
        reference["comparison_conditions"],
        "",
        "Property | T_exp(K) | Calculation | Experiment | Difference | Error(%) | Unit",
    ]
    for row in rows:
        temperature = str(row.get("temperature_k", "not specified"))
        lines.append(
            f"{row['property']} | {temperature} | {row['calculated']:.9g} | "
            f"{row['experimental']:.9g} | {row['difference']:+.6g} | "
            f"{row['relative_error_percent']:+.4f} | {row['unit']}"
        )
    lines += [
        "",
        "Experimental uncertainty is not an algorithm pass/fail tolerance.",
        "Sources:",
    ]
    for source in reference["sources"]:
        lines.append(f"{source['title']} — {source['url']}")
        if source.get("benchmark_url"):
            lines.append(source["benchmark_url"])
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    report = "\n".join(lines) + "\n"
    (directory / "experimental_comparison.txt").write_text(report)
    print("\n" + report)
    plot_comparison(rows, directory / "experimental_comparison.pdf")
    return {
        "calculated": np.array([row["calculated"] for row in rows]),
        "experimental": np.array([row["experimental"] for row in rows]),
        "difference": np.array([row["difference"] for row in rows]),
        "relative_error_percent": np.array(
            [row["relative_error_percent"] for row in rows]
        ),
    }
