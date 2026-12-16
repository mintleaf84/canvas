"""Compare dimensioned material observables without launching extra workflows."""

import math
import re

import numpy as np

from canvas.core.neighborlist import directed_neighbors

LIMITS = {"volume_A3_atom", "temperature_K", "pressure_GPa", "strain", "coordination"}
IMPORTED = {
    "relative_energy_meV_atom",
    "formation_eV",
    "binding_eV",
    "migration_eV",
    "surface_J_m2",
    "interface_J_m2",
    "adhesion_J_m2",
    "alpha_L_K_inv",
    "alpha_V_K_inv",
    "Cp_J_mol_atom_K",
    "Cv_J_mol_atom_K",
    "melting_K",
    "density_g_cm3",
    "diffusion_cm2_s",
    "rdf_peak_A",
    "rdf_peak_height",
    "liquid_coordination",
}
STATIC = {
    "energy_eV_atom",
    "volume_A3_atom",
    "a_A",
    "b_A",
    "c_A",
    "equilibrium_volume_A3_atom",
    "equilibrium_energy_eV_atom",
    "equilibrium_a_A",
    "equilibrium_b_A",
    "equilibrium_c_A",
    "bulk_modulus_GPa",
    "cohesive_eV_atom",
    "min_stiffness_GPa",
    "universal_anisotropy",
    "dos_peak_THz",
    "B_T_GPa",
    "clean_cleavage_J_m2",
    "solute_cleavage_J_m2",
    "gsfe_mJ_m2",
    "surface_sum_J_m2",
    "rdf",
    "msd_A2",
    "vdos",
    "gamma_min_THz",
    "gamma_max_THz",
}


def number(value):
    """Reject missing, Boolean and non-finite observations."""
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"Expected a finite property value, got {value!r}")
    return value


def _derived(key, inputs):
    """Reduce precomputed totals or a selected linear window to a scalar."""
    from canvas.constants import EV_PER_ANG2_TO_MJ_PER_M2

    if not isinstance(inputs, dict):
        raise ValueError(f"{key} requires an inputs object")

    def fields(*keys):
        if set(inputs) != set(keys):
            raise ValueError(f"{key} requires exactly {keys}")

    if key == "formation_eV":
        from canvas.defect.formation import formation_energy

        fields("perfect_eV", "defect_eV", "delta_atoms", "mu_eV")
        change, mu = inputs["delta_atoms"], inputs["mu_eV"]
        if (
            not isinstance(change, dict)
            or not isinstance(mu, dict)
            or any(type(n) is not int for n in change.values())
        ):
            raise ValueError("Use signed integer atom changes and elemental mu_eV")
        return formation_energy(
            number(inputs["perfect_eV"]),
            number(inputs["defect_eV"]),
            change,
            {symbol: number(value) for symbol, value in mu.items()},
        )
    if key == "binding_eV":
        from canvas.defect.binding import binding_energy

        fields("perfect_eV", "cluster_eV", "isolated_eV")
        return binding_energy(
            number(inputs["perfect_eV"]),
            number(inputs["cluster_eV"]),
            [number(x) for x in inputs["isolated_eV"]],
        )
    if key in {"surface_J_m2", "interface_J_m2", "adhesion_J_m2"}:
        fields("system_eV", "reference_eV", "total_area_A2")
        area = number(inputs["total_area_A2"])
        if area <= 0:
            raise ValueError("Supply positive total_area_A2 across equivalent faces")
        excess = number(inputs["system_eV"]) - number(inputs["reference_eV"])
        if key == "adhesion_J_m2":
            excess = -excess
        return excess * EV_PER_ANG2_TO_MJ_PER_M2 / (1000 * area)
    if key in {"alpha_L_K_inv", "alpha_V_K_inv"}:
        fields("temperature_K", "values")
        t, y = inputs["temperature_K"], inputs["values"]
        if (
            not isinstance(t, list)
            or not isinstance(y, list)
            or len(t) != 3
            or len(y) != 3
        ):
            raise ValueError("Use three temperatures and three lengths or volumes")
        if not all(number(x) > 0 for x in y) or not (
            0 <= number(t[0]) < number(t[1]) < number(t[2])
        ):
            raise ValueError("Expected increasing temperatures and positive values")
        return float(np.gradient(y, t)[1] / y[1])
    if key == "diffusion_cm2_s":
        from canvas.md.transport import fit_diffusion_coefficient

        fields("time_ps", "msd_A2", "dimension")
        time, msd = inputs["time_ps"], inputs["msd_A2"]
        if type(inputs["dimension"]) is not int or not all(
            isinstance(series, list) and all(number(x) >= 0 for x in series)
            for series in (time, msd)
        ):
            raise ValueError(
                "Expected nonnegative time and MSD lists and integer dimension"
            )
        return fit_diffusion_coefficient(time, msd, (0, 1), inputs["dimension"])[0]
    raise ValueError(f"Supply observed for {key} instead of inputs")


def read_properties(path, names):
    """Validate references and model-specific observations before inference."""
    from .sources import property_data

    data = property_data(path)
    allowed = {"properties", "limits", "state", "elements", "cutoff_A", "isolated_eV"}
    if not isinstance(data, dict) or set(data) - allowed:
        raise ValueError(f"Expected a property object with keys {sorted(allowed)}")
    if not any(data.get(k) for k in ("properties", "limits", "elements")):
        raise ValueError("Supply properties, limits or elements")
    elements = data.get("elements", [])
    if not isinstance(elements, list) or not all(
        isinstance(element, str) and element for element in elements
    ):
        raise ValueError("elements must be a list of element symbols")
    for key in ("limits", "state", "isolated_eV"):
        if not isinstance(data.get(key, {}), dict):
            raise ValueError(f"{key} must be an object")
    for key, bounds in data.get("limits", {}).items():
        if key not in LIMITS or not isinstance(bounds, list) or len(bounds) != 2:
            raise ValueError(f"Invalid range for {key}. Use [lower, upper]")
        if number(bounds[0]) > number(bounds[1]):
            raise ValueError(f"Reversed bounds for {key}")
        if key == "coordination" and number(data.get("cutoff_A")) <= 0:
            raise ValueError("Coordination requires positive cutoff_A")
    for key, value in data.get("state", {}).items():
        if key not in {"temperature_K", "pressure_GPa", "strain"}:
            raise ValueError(f"Unknown state variable {key}")
        number(value)
    for name, atoms in data.get("isolated_eV", {}).items():
        if name not in names or not isinstance(atoms, dict):
            raise ValueError(f"Expected isolated_eV by model {names} and element")
        for value in atoms.values():
            number(value)
    if not isinstance(data.get("properties", []), list):
        raise ValueError("properties must be a list")
    for row in data.get("properties", []):
        fields = {
            "key",
            "source",
            "reference",
            "tolerance",
            "model",
            "observed",
            "condition",
            "coordinate",
            "inputs",
        }
        if not isinstance(row, dict) or set(row) - fields:
            raise ValueError(f"Expected a property record with fields {sorted(fields)}")
        key = row.get("key", "")
        if (
            not isinstance(key, str)
            or key not in STATIC | IMPORTED
            and not re.fullmatch(r"C[1-6][1-6]_GPa|gamma_[1-9][0-9]*_THz", key)
        ):
            raise ValueError(f"Unknown property or unit {key!r}")
        if not isinstance(row.get("source"), str) or not row["source"].strip():
            raise ValueError(f"Supply the reference source for {key}")
        number(row.get("reference"))
        if number(row.get("tolerance")) <= 0:
            raise ValueError(f"Expected positive absolute tolerance for {key}")
        if "model" in row and row["model"] not in names:
            raise ValueError(f"Unknown model. Choose from {names}")
        if "condition" in row and not isinstance(row["condition"], str):
            raise ValueError("condition must be a string")
        if "coordinate" in row:
            number(row["coordinate"])
        if key in IMPORTED and ("observed" in row or "inputs" in row):
            if (
                "model" not in row
                or not isinstance(row.get("condition"), str)
                or not row["condition"].strip()
            ):
                raise ValueError(f"{key} requires model and condition")
            if "inputs" in row:
                if "observed" in row:
                    raise ValueError(f"Choose inputs or observed for {key}")
                row["observed"] = _derived(key, row["inputs"])
            number(row.get("observed"))
        elif "observed" in row or "inputs" in row:
            raise ValueError(f"{key} is calculated directly, omit observed")
    return data


def domain(cell, data):
    """Check supplied state and every site's coordination against inclusive bounds."""
    result = {}
    if data.get("elements"):
        extra = sorted(set(cell.elements) - set(data["elements"]))
        result["elements"] = dict(unsupported=extra, within=not extra)
    for key, bounds in data.get("limits", {}).items():
        value = data.get("state", {}).get(key)
        if key == "volume_A3_atom" and all(cell.pbc):
            value = float(cell.volume / len(cell))
        if key == "coordination":
            i = directed_neighbors(cell, data["cutoff_A"])[0]
            counts = np.bincount(i, minlength=len(cell))
            value = [int(counts.min()), int(counts.max())]
        ok = (
            None
            if value is None
            else bool(bounds[0] <= np.min(value) and np.max(value) <= bounds[1])
        )
        result[key] = dict(value=value, limits=bounds, within=ok)
    return result


def observables(cell, report, isolated):
    """Collect static values from the same cell, EOS branch and energy zero."""
    energy = report["consistency"]["energy_eV_atom"]
    values = {"energy_eV_atom": energy}
    if "dos" in report:
        values["dos_peak_THz"] = report["dos"]["peak_THz"]
    if "universal_anisotropy" in report:
        values["universal_anisotropy"] = report["universal_anisotropy"]
    if all(cell.pbc):
        volume = float(cell.volume / len(cell))
        values["volume_A3_atom"] = volume
        fit = report.get("sj", {})
        for axis, length in zip("abc", np.linalg.norm(cell.lattice, axis=1)):
            values[axis + "_A"] = float(length)
            if "volume_A3_atom" in fit:
                scale = np.cbrt(fit["volume_A3_atom"] / volume)
                values[f"equilibrium_{axis}_A"] = float(length * scale)
        if "volume_A3_atom" in fit:
            values.update(
                equilibrium_volume_A3_atom=fit["volume_A3_atom"],
                equilibrium_energy_eV_atom=fit["energy_eV_atom"],
                bulk_modulus_GPa=fit["bulk_modulus_GPa"],
            )
    if set(cell.elements) <= isolated.keys():
        values["cohesive_eV_atom"] = (
            sum(isolated[s] for s in cell.elements) / len(cell) - energy
        )
    if "clamped_stiffness_GPa" in report:
        stiffness = np.asarray(report["clamped_stiffness_GPa"])
        for (i, j), component in np.ndenumerate(stiffness):
            values[f"C{i+1}{j+1}_GPa"] = float(component)
        symmetric = (stiffness + stiffness.T) / 2
        values["min_stiffness_GPa"] = float(np.linalg.eigvalsh(symmetric)[0])
    if "gamma_THz" in report:
        modes = sorted(report["gamma_THz"])
        values.update(gamma_min_THz=modes[0], gamma_max_THz=modes[-1])
        values.update({f"gamma_{i}_THz": f for i, f in enumerate(modes, 1)})
    return values


def compare_properties(cell, data, reports, folder, frequency_tolerance):
    """Keep individual comparisons and avoid combining incompatible energy zeros."""
    rows = []
    table = ["# model key observed reference delta tolerance status"]
    models = {}
    screens = {}
    for name, report in reports.items():
        current = cell[name] if isinstance(cell, dict) else cell
        values = observables(current, report, data.get("isolated_eV", {}).get(name, {}))
        models[name] = values
        screening = {}
        if "min_stiffness_GPa" in values:
            screening["positive_definite"] = values["min_stiffness_GPa"] > 0
        if "gamma_min_THz" in values:
            screening["negative_gamma_modes"] = sum(
                f < -frequency_tolerance for f in report["gamma_THz"]
            )
            screening["frequency_tolerance_THz"] = frequency_tolerance
        if "initial_max_force_eV_A" in report:
            screening["initial_max_force_eV_A"] = report["initial_max_force_eV_A"]
        if screening:
            screens[name] = screening
        if not data.get("properties"):
            for key, value in values.items():
                table.append(f"{name} {key} {value} None None None unscored")
        for row in data.get("properties", []):
            if row.get("model", name) != name:
                continue
            key = row["key"]
            actual = row.get("observed", values.get(key))
            curve = report.get("curves", {}).get(key)
            if curve and "observed" not in row:
                if "coordinate" in row:
                    matches = np.flatnonzero(
                        np.isclose(curve["x"], row["coordinate"], rtol=0, atol=1e-8)
                    )
                    if len(matches) == 1:
                        actual = curve["y"][int(matches[0])]
                elif len(curve["y"]) == 1:
                    actual = curve["y"][0]
            ref, tol = row["reference"], row["tolerance"]
            delta = None if actual is None else number(actual) - ref
            status = (
                "unavailable"
                if delta is None
                else ("pass" if abs(delta) <= tol else "outside")
            )
            rows.append(
                dict(
                    row,
                    model=name,
                    observed=actual,
                    delta=delta,
                    status=status,
                    imported="observed" in row,
                    derived="inputs" in row,
                )
            )
            table.append(f"{name} {key} {actual} {ref} {delta} {tol} {status}")
    (folder / "properties.dat").write_text("\n".join(table) + "\n")
    return dict(
        models=models,
        screens=screens,
        comparisons=rows,
        domain=domain(cell["primary"] if isinstance(cell, dict) else cell, data),
        settings={k: v for k, v in data.items() if k != "properties"},
    )
