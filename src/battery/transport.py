"""Single mobile species transport with a stationary background."""

from canvas.battery.schema import resolve_battery_params
from canvas.constants import BOLTZMANN_CONSTANT_J_K, ELEMENTARY_CHARGE_SI
from canvas.md.transport import compute_arrhenius_analysis


def transport_series(params):
    """Compare tracer and independently measured charge transport in SI."""
    p = resolve_battery_params(params)
    charge = p["electrons_per_ion"] * ELEMENTARY_CHARGE_SI
    rows = []
    for point in sorted(p["transport_points"], key=lambda r: r["temperature_k"]):
        t = point["temperature_k"]
        n = point["density_a3_inv"] * 1e30
        d = point["diffusion_cm2_s"] * 1e-4
        sigma = n * charge**2 * d / (BOLTZMANN_CONSTANT_J_K * t)
        row = dict(point, sigma_ne_s_m=sigma)
        if "sigma_charge_s_m" in point:
            row["haven_ratio_ne_over_charge"] = sigma / point["sigma_charge_s_m"]
        rows.append(row)
    if not rows:
        raise ValueError("Supply transport_points.")
    data = {"points": rows}
    if len(rows) >= 3:
        for key in ("diffusion_cm2_s", "sigma_ne_s_m", "sigma_charge_s_m"):
            if not all(key in r for r in rows):
                continue
            t = [r["temperature_k"] for r in rows]
            values = [
                r[key] if key == "diffusion_cm2_s" else r[key] * r["temperature_k"]
                for r in rows
            ]
            fit = compute_arrhenius_analysis(t, values)
            name = "diffusion" if key == "diffusion_cm2_s" else key + "_times_T"
            data[name] = {
                k: fit[k]
                for k in (
                    "activation_energy_ev",
                    "activation_energy_stderr_ev",
                    "r_squared",
                )
            }
    return data
