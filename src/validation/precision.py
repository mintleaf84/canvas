"""Opt-in local arithmetic, derivative and static-property sensitivity."""

import numpy as np

from canvas.convergence.precision import stable_step
from canvas.potentials.precision import precision_info

from .physics import consistency, transformed


def _gamma(a, b, residual, p):
    """Compare signed sorted frequencies without claiming mode correspondence."""
    tol = p["frequency_tolerance"]
    minima = [float(np.min(v)) for v in (a, b)]
    if residual > p["force_tol"]:
        status = "relax_first"
    elif abs(minima[0] - minima[1]) > tol:
        status = "precision_sensitive"
    elif max(minima) < -tol:
        status = "persistent_negative_verify_supercell_and_displacement"
    elif min(minima) < -tol:
        status = "threshold_sensitive"
    elif min(minima) < 0:
        status = "within_frequency_tolerance"
    else:
        status = "no_negative_gamma"
    return dict(minimum_THz=minima, status=status)


def compare(cell, model, pair, p, report, folder, properties):
    """Compare like-for-like models and leave the user's calculator untouched."""
    result = dict(members=precision_info(model), measurements={}, trials={})
    measurements = result["measurements"]
    outputs = []
    residual = 0.0
    for dtype, candidate in pair.items():
        if candidate is model:
            data = report
        else:
            root = folder / dtype
            root.mkdir(exist_ok=True)
            options = dict(p, auto_plot=False, check_symmetry=False)
            data = properties(cell.copy(), candidate, options, root)
            data["consistency"] = consistency(cell, candidate, options)
        checks = data["consistency"]
        trial = result["trials"][dtype] = dict(
            consistency=checks,
            properties={
                k: data[k]
                for k in (
                    "clamped_stiffness_GPa",
                    "gamma_THz",
                    "sj",
                    "eos_A3_eV_atom",
                    "initial_max_force_eV_A",
                )
                if k in data
            },
            step_advice={},
        )
        for key, curve in checks.get("step_sensitivity", {}).items():
            limit = p["force_tol"] if key == "force_eV_A" else p["stress_tolerance"]
            trial["step_advice"][key] = stable_step(
                curve["steps"], curve["derivatives"], curve["predicted"], limit
            )
        energy, forces, stress = candidate.compute(
            cell, compute_forces=True, compute_stress=p["check_stress"]
        )
        raw_values = energy, forces, stress
        forces = np.asarray(forces, float)
        if forces.shape != (len(cell), 3) or not np.isfinite(forces).all():
            raise ValueError("Precision comparison requires finite atomic forces")
        fmax = float(np.linalg.norm(forces, axis=1).max())
        residual = max(residual, fmax)
        trial["max_force_eV_A"] = fmax
        trial["returned_dtypes"] = {
            key: str(np.asarray(value).dtype)
            for key, value in zip(("energy", "forces", "stress"), raw_values)
            if value is not None
        }
        outputs.append((float(energy), forces, stress))

    def record(key, error, limit):
        if not np.isfinite(error):
            raise ValueError(f"Nonfinite precision error for {key}")
        measurements[key] = dict(
            error=float(error), tolerance=limit, within_budget=bool(error <= limit)
        )

    (ea, fa, sa), (eb, fb, sb) = outputs
    record("energy_eV_atom", abs(ea - eb) / len(cell), p["energy_tolerance"])
    record("force_eV_A", np.linalg.norm(fa - fb, axis=1).max(), p["force_tol"])
    result["relaxation"] = dict(
        max_residual_eV_A=residual,
        force_tol=p["force_tol"],
        below_force_tol=residual <= p["force_tol"],
        precision_compatible=measurements["force_eV_A"]["within_budget"],
    )
    if p["check_stress"]:
        record(
            "stress_eV_A3", abs(np.asarray(sa, float) - sb).max(), p["stress_tolerance"]
        )

    # Probe the most strongly driven coordinate on the same perturbed geometry.
    index = np.unravel_index(np.argmax(abs(fb)), fb.shape)
    shift = np.zeros_like(fb)
    shift[index] = p["displacement"]
    moved = transformed(cell, np.eye(3), shift)
    changes = [float(m.get_energy(moved) - e) for m, e in zip(pair.values(), (ea, eb))]
    result["perturbation"] = dict(
        component_zero_based=list(map(int, index)),
        displacement_A=p["displacement"],
        delta_eV=changes,
        fp32_flat=changes[0] == 0 and changes[1] != 0,
    )
    record(
        "energy_change_eV_atom",
        abs(changes[0] - changes[1]) / len(cell),
        p["energy_tolerance"],
    )
    a, b = [x["properties"] for x in result["trials"].values()]
    for key, limit in (
        ("clamped_stiffness_GPa", "stiffness_tolerance"),
        ("gamma_THz", "frequency_tolerance"),
        ("eos_A3_eV_atom", "energy_tolerance"),
    ):
        if key not in a:
            continue
        x, y = np.asarray(a[key]), np.asarray(b[key])
        if key == "gamma_THz":
            x, y = np.sort(x), np.sort(y)
            result["gamma_diagnostic"] = _gamma(x, y, residual, p)
        if key == "eos_A3_eV_atom":
            x, y = x[:, 1], y[:, 1]
            key = "eos_eV_atom"
        record(key, abs(x - y).max(), p[limit])
    if "sj" in a and "bulk_modulus_GPa" in a["sj"] and "bulk_modulus_GPa" in b["sj"]:
        record(
            "bulk_modulus_GPa",
            abs(a["sj"]["bulk_modulus_GPa"] - b["sj"]["bulk_modulus_GPa"]),
            p["stiffness_tolerance"],
        )

    reasons = []
    if changes[1] == 0:
        reasons.append("unresolved_fp64_energy_change")
    if "applicability_warning" in report:
        reasons.append("direct_heads")
    if "sj" in a and "bulk_modulus_GPa" not in b["sj"]:
        reasons.append("unresolved_fp64_eos")
    if (
        "gamma_diagnostic" in result
        and result["gamma_diagnostic"]["status"] == "relax_first"
    ):
        reasons.append("relax_first")
    preferred = None
    for dtype in ("float32", "float64"):
        trial = result["trials"][dtype]
        checks = trial["consistency"]
        if reasons:
            break
        if dtype == "float32" and (
            not all(v["within_budget"] for v in measurements.values())
            or result["perturbation"]["fp32_flat"]
            or ("sj" in a and "bulk_modulus_GPa" not in a["sj"])
        ):
            continue
        if any(v["status"] != "stable" for v in trial["step_advice"].values()):
            continue
        if (
            checks.get("force_max_error_eV_A", 0) > p["force_tol"]
            or checks.get("stress_max_error_eV_A3", 0) > p["stress_tolerance"]
        ):
            continue
        preferred = dtype
        break
    result["recommended_dtype"] = preferred
    result["unresolved_reasons"] = reasons or (
        [] if preferred else ["check_derivative_steps"]
    )
    with (folder / "precision.dat").open("w") as stream:
        stream.write("# quantity absolute_error tolerance within_budget\n")
        for key, row in measurements.items():
            stream.write(
                f"{key} {row['error']:.16g} {row['tolerance']:.16g} {int(row['within_budget'])}\n"
            )
    return result
