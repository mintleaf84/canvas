"""Export paired CANVAS and LAMMPS results from recorded fracture runs."""

import csv
import json
from pathlib import Path

CONVERSION = 16.02176634


def paired_values(row, reference):
    """Recover direct observables from the stored LAMMPS energies and forces."""
    steps = reference["steps"]
    shifts = row["shift_a"]
    assert len(shifts) == len(steps)
    initial = steps[shifts.index(0.0)]["energy_ev"]
    peak = max(range(len(steps)), key=lambda i: steps[i]["traction_gpa"])
    fragments = reference["halves"]
    actual = reference.get("migrated_fragments") or fragments

    def work(parts):
        return (
            (sum(h["energy_ev"] for h in parts) - initial) * CONVERSION / row["area_a2"]
        )

    pairs = {
        "initial_ev": (row["initial_ev"], initial),
        "work_j_m2": (row["work_j_m2"], work(fragments)),
        "peak_gpa": (row["sampled_peak_gpa"], steps[peak]["traction_gpa"]),
        "peak_a": (
            shifts[row["traction_gpa"].index(row["sampled_peak_gpa"])],
            shifts[peak],
        ),
        "path_fmax_ev_a": (max(row["fmax_ev_a"]), max(s["fmax_ev_a"] for s in steps)),
    }
    if row.get("actual_work_j_m2") is not None:
        pairs["actual_work_j_m2"] = (row["actual_work_j_m2"], work(actual))
    for i, side in enumerate(["lower", "upper"]):
        pairs[side + "_ev"] = (row["isolated_ev"][i], fragments[i]["energy_ev"])
        if row.get("actual_isolated_ev"):
            pairs["actual_" + side + "_ev"] = (
                row["actual_isolated_ev"][i],
                actual[i]["energy_ev"],
            )
    for key, values in pairs.items():
        if key in reference["errors"]:
            assert abs(abs(values[0] - values[1]) - reference["errors"][key]) < 1e-9
    return pairs


def export(root):
    """Write one row per observable and one row per accepted frame."""
    target = root / "adaptive"
    files = [*root.glob("*_comparison.json")]
    for folder in ("standard", "reverse"):
        files.extend((root / "relaxed" / folder).glob("*_comparison.json"))
    files.extend(sorted(target.glob("accept_*/*_comparison.json")))
    with (target / "paired.csv").open("w", newline="") as summary, (
        target / "frames.csv"
    ).open("w", newline="") as frames:
        table = csv.writer(summary)
        points = csv.writer(frames)
        keys = ["energy_ev", "traction_gpa", "gap_a", "fmax_ev_a", "largest_gap_a"]
        ids = ["run", "case", "curve"]
        table.writerow(ids + ["quantity", "CANVAS", "LAMMPS", "abs_difference"])
        points.writerow(
            ids
            + ["shift_a"]
            + [f"{code}_{key}" for key in keys for code in ("CANVAS", "LAMMPS")]
            + ["LAMMPS_static_ev", "LAMMPS_static_fmax_ev_a", "max_force_error_ev_a"]
        )
        for file in files:
            data = json.loads(file.read_text())
            assert data["passed"]
            name = data["case"]
            result = json.loads((file.parent / f"{name}_fracture.json").read_text())
            run = (
                file.parent.relative_to(root).as_posix()
                if file.parent != root
                else "rigid"
            )
            works = []
            for label, ref in data["curves"].items():
                row = result["curves"][label]
                identity = [run, name, label]
                if "steps" in ref:
                    pairs = paired_values(row, ref)
                    for i, step in enumerate(ref["steps"]):
                        values = []
                        for key in keys:
                            if key == "largest_gap_a":
                                value = (
                                    row["plane_trace"][i]["gap_a"]
                                    if "plane_trace" in row
                                    else None
                                )
                            else:
                                value = row[key][i]
                            values.extend([value, step.get(key)])
                        stat = (
                            ref["single_points"][i] if ref.get("single_points") else {}
                        )
                        points.writerow(
                            identity
                            + [row["shift_a"][i]]
                            + values
                            + [
                                stat.get(k)
                                for k in ("energy_ev", "fmax_ev_a", "force_error_ev_a")
                            ]
                        )
                else:
                    pairs = {
                        k: (row[k], v) for k, v in ref["lammps"].items() if k in row
                    }
                    pairs.update(
                        {
                            "uber_" + k: (row["uber"][k], v)
                            for k, v in ref["uber"].items()
                        }
                    )
                    if "equilibrium_potency_ev" in ref:
                        pairs["equilibrium_potency_ev"] = (
                            result["rice_wang"]["equilibrium_potency_ev"],
                            ref["equilibrium_potency_ev"],
                        )
                    for i, shift in enumerate(ref["shift_a"]):
                        assert abs(row["shift_a"][i] - shift) < 1e-9
                        values = []
                        for key in keys:
                            values.extend(
                                [row[key][i], ref[key][i]]
                                if key in ("energy_ev", "traction_gpa")
                                else [None, None]
                            )
                        points.writerow(identity + [shift] + values + [None] * 3)
                works.append(pairs["work_j_m2"][1] * row["area_a2"] / CONVERSION)
                if label == "solute":
                    pairs["potency_ev"] = (
                        result["rice_wang"]["potency_ev"],
                        (works[0] - works[1]) / len(result["solute_sites"]),
                    )
                for key, (a, b) in pairs.items():
                    table.writerow(identity + [key, a, b, abs(a - b)])
                print(
                    run,
                    name,
                    label,
                    *(
                        f"{v:.8f}"
                        for k in (
                            "work_j_m2",
                            "actual_work_j_m2",
                            "peak_gpa",
                            "peak_a",
                            "potency_ev",
                        )
                        for v in pairs.get(k, ())
                    ),
                )


if __name__ == "__main__":
    export(Path(__file__).resolve().parents[2] / "benchmark/fracture")
