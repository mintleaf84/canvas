"""Normal force roots, tensile maxima and universal binding energy fits."""

import numpy as np
from scipy.optimize import brentq, least_squares, minimize_scalar

from canvas.surface.energy import evaluate
from canvas.surface.stress import J_M2


def uber(opening, work, length):
    """Return energy rise in J/m² and tensile traction in GPa for lengths in Å."""
    x = np.asarray(opening) / length
    decay = np.exp(-x)
    return work * (1 - (1 + x) * decay), 10 * work * x * decay / length


def fit_uber(opening, rise, work, peak):
    """Fit one positive length at fixed asymptote on the tensile branch."""
    fit = least_squares(
        lambda v: uber(opening, work, v[0])[0] - rise,
        [peak],
        bounds=(1e-10, np.inf),
        ftol=1e-13,
        gtol=1e-13,
        xtol=1e-13,
    )
    if not fit.success:
        raise RuntimeError(f"UBER fit failed: {fit.message}")
    length = float(fit.x[0])
    return dict(
        length_a=length,
        strength_gpa=float(10 * work / (np.e * length)),
        rmse_j_m2=float(np.sqrt(np.mean(fit.fun**2))),
    )


def characterize(stack, potential, row):
    """Bracket equilibrium and refine sampled tensile peaks by force evaluation."""
    shifts = np.asarray(row["shift_a"])
    energy = np.asarray(row["energy_ev"])
    stress = np.asarray(row["traction_gpa"])
    upper = np.array(row["group_ids"], dtype=bool)
    xyz = stack.cartesian_coords.copy()
    scale = J_M2 / row["area_a2"]

    def measure(shift):
        stack.cartesian_coords = xyz + np.outer(upper, [0, 0, shift])
        total, forces, _ = evaluate(potential, stack)
        return total, float(-10 * scale * forces[upper, 2].sum())

    i = int(energy.argmin())
    row.update(
        equilibrium_shift_a=None,
        equilibrium_work_j_m2=None,
        critical_opening_a=None,
        strength_gpa=None,
        uber=None,
    )
    if not 0 < i < len(shifts) - 1 or not stress[i - 1] < 0 < stress[i + 1]:
        row["status"] = "Equilibrium not bracketed"
        return
    equilibrium = brentq(
        lambda x: measure(x)[1], shifts[i - 1], shifts[i + 1], xtol=1e-9
    )
    minimum, _ = measure(equilibrium)
    work = (sum(row["isolated_ev"]) - minimum) * scale
    opening = shifts - equilibrium
    rise = (energy - minimum) * scale
    row.update(
        equilibrium_shift_a=equilibrium,
        equilibrium_work_j_m2=work,
        opening_a=opening.tolist(),
        rise_j_m2=rise.tolist(),
    )
    if work <= 0 or not row["separation_converged"]:
        row["status"] = "Nonpositive binding or unconverged energy tail"
        return
    peaks = []
    for j in range(1, len(shifts) - 1):
        if opening[j] <= 0 or not (
            stress[j] > 0 and stress[j - 1] < stress[j] >= stress[j + 1]
        ):
            continue
        opt = minimize_scalar(
            lambda x: -measure(x)[1],
            bounds=(max(shifts[j - 1], equilibrium), shifts[j + 1]),
            method="bounded",
            options={"xatol": 1e-8},
        )
        if not opt.success:
            raise RuntimeError("Traction peak search failed")
        peaks.extend(
            [(-float(opt.fun), float(opt.x)), (float(stress[j]), float(shifts[j]))]
        )
    mask = opening > 0
    if not peaks or mask.sum() < 4 or max(peaks)[0] < max(stress[mask]):
        row["status"] = "Tensile maximum unresolved"
        return
    strength, shift = max(peaks)
    peak = shift - equilibrium
    row.update(
        strength_gpa=strength,
        critical_opening_a=peak,
        status="OK",
        uber=fit_uber(opening[mask], rise[mask], work, peak),
    )
