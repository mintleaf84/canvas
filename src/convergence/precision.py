"""Precision-aware recommendations for derivatives and physical observables."""

import json
from pathlib import Path

import numpy as np


def stable_step(steps, estimates, target, tolerance):
    """Find a three-point window with bounded spread and derivative error."""
    from .engine import assess_scan

    ordered = sorted(zip(steps, estimates))
    candidates = []
    for start in range(len(ordered) - 2):
        x, y = zip(*ordered[start : start + 3])
        if max(abs(v - target) for v in y) > tolerance:
            continue
        result = assess_scan(x, y, absolute_tolerance=tolerance, relative_tolerance=0)
        if result["status"] == "stable":
            candidates.append((abs(y[1] - target), x[1], list(x)))
    if not candidates:
        return dict(status="unresolved", recommended=None)
    _, center, window = min(candidates)
    return dict(status="stable", recommended=center, window=window)


def paired_scan(structure, potential, params, settings, prefix):
    """Compare the same scalar observable over identical ordered settings."""
    from canvas.potentials.precision import precision_pair

    from .engine import run_convergence

    results = {}
    for dtype, model in precision_pair(potential, structure).items():
        options = dict(
            params,
            compare_precision=False,
            export_settings=False,
            output_prefix=f"{prefix}_{dtype}",
        )
        results[dtype] = run_convergence(structure.copy(), model, options)
    single, double = results.values()
    x = [row["setting"] for row in double["rows"]]
    if x != [row["setting"] for row in single["rows"]]:
        raise ValueError("Precision scans used different settings")
    a, b = [
        np.array([r["mean"] for r in result["rows"]]) for result in results.values()
    ]
    delta = abs(a - b)
    budget = settings["absolute_tolerance"] + settings[
        "relative_tolerance"
    ] * np.maximum(abs(a), abs(b))
    chosen = None
    if double["status"] == "stable":
        chosen = "float64"
        if single["status"] == "stable":
            start = max(single["stable_start"], double["stable_start"])
            if np.all(delta[start:] <= budget[start:]):
                chosen = "float32"
    report = dict(double)
    report.update(
        precision_scans=results,
        absolute_differences=delta.tolist(),
        budgets=budget.tolist(),
        recommended_dtype=chosen,
    )
    if chosen == "float32":
        report.update(single)
        report["stable_start"] = start
        report["recommended"] = x[start]
        from .plan import expanded

        key = settings["scan_parameter"]
        report["recommended_parameters"] = dict(single["recommended_parameters"])
        report["recommended_parameters"][key] = expanded(key, x[start], structure.pbc)
    if settings["export_settings"]:
        report["settings_file"] = None
        if chosen:
            path = Path(f"{prefix}_recommended.in")
            if path.exists() and not path.read_text().startswith(
                "# CANVAS recommended"
            ):
                raise FileExistsError(path)
            lines = [
                "# CANVAS recommended precision and task settings",
                "[potential]",
                f"tensor_dtype = {chosen}",
                f"[{settings['scan_task']}]",
            ]
            lines.extend(
                f"{k} = {json.dumps(v)}"
                for k, v in report["recommended_parameters"].items()
            )
            path.write_text("\n".join(lines) + "\n")
            report["settings_file"] = str(path)
    Path(f"{prefix}_convergence.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )
    return report
