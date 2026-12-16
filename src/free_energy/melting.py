"""Fixed-pressure melting from paired Gibbs data or enthalpy integration."""

import numpy as np
from scipy.optimize import brentq


def melting(p):
    """Locate supported sign changes of G_liquid minus G_solid per atom."""
    paired = p["gibbs_table"]
    raw = np.asarray(paired or p["enthalpy_table"])
    width = 3 if paired else 2
    if (
        bool(paired) == bool(p["enthalpy_table"])
        or raw.ndim != 2
        or raw.shape[1] != width
        or len(raw) < 2
        or raw.dtype.kind not in "iuf"
        or not np.isfinite(raw).all()
    ):
        raise ValueError(
            "Use either [T, G_s, G_l] or [T, H_l-H_s] with at least two rows."
        )
    t = raw[:, 0].astype(float)
    if t[0] <= 0 or np.any(np.diff(t) <= 0):
        raise ValueError("Temperatures must be positive and strictly increasing.")
    if paired:
        if p["reference_delta_g"]:
            raise ValueError("Only enthalpy integration uses reference_delta_g.")
        dg = raw[:, 2].astype(float) - raw[:, 1]

        def delta(i, x):
            return np.interp(x, t, dg)
    else:
        ref = np.asarray(p["reference_delta_g"])
        if ref.shape != (1,) or ref.dtype.kind not in "iuf" or not np.isfinite(ref[0]):
            raise ValueError(
                "Give reference_delta_g = [G_l-G_s] at the first temperature."
            )
        slopes = np.diff(raw[:, 1].astype(float)) / np.diff(t)
        intercept = raw[:-1, 1] - t[:-1] * slopes
        dg = np.empty_like(t)
        dg[0] = ref[0]

        def delta(i, x):
            integral = slopes[i] * np.log(x / t[i]) + intercept[i] * (1 / t[i] - 1 / x)
            return x * (dg[i] / t[i] - integral)

        for i in range(len(slopes)):
            dg[i + 1] = delta(i, t[i + 1])
    # Delta G / T is monotone between successive zeros of Delta H.
    roots = []
    for i, (lo, hi) in enumerate(zip(t, t[1:])):
        knots = [lo, hi]
        if not paired and slopes[i]:
            stationary = -intercept[i] / slopes[i]
            if lo < stationary < hi:
                knots.insert(1, stationary)
        for a, b in zip(knots, knots[1:]):
            if delta(i, a) * delta(i, b) < 0:
                x = brentq(lambda y: delta(i, y), a, b)
                roots.append((x, delta(i, a) > 0))
    for i in range(1, len(t) - 1):
        if dg[i] == 0 and dg[i - 1] * dg[i + 1] < 0:
            roots.append((t[i], dg[i - 1] > 0))
    roots.sort()
    tm = roots[0][0] if len(roots) == 1 and roots[0][1] else None
    result = dict(
        estimator="melting",
        temperatures_k=t.tolist(),
        delta_g_ev_atom=dg.tolist(),
        crossings_k=[x for x, _ in roots],
        melting_temperature_k=tm,
    )
    if p["growth_rates"]:
        from canvas.coexistence.analysis import melting_bracket

        speeds = {}
        for row in p["growth_rates"]:
            if (
                not isinstance(row, list)
                or len(row) < 2
                or any(type(x) not in (int, float) or not np.isfinite(x) for x in row)
                or row[0] <= 0
                or row[0] in speeds
            ):
                raise ValueError("Provide [T, v1, ...] in K and m/s at distinct T.")
            speeds[row[0]] = row[1:]
        summary = melting_bracket(speeds)
        result["coexistence"] = summary
        bounds = summary["bracket_k"]
        result["inside_coexistence_bracket"] = (
            bool(bounds[0] <= tm <= bounds[1]) if bounds and tm is not None else None
        )
    return result
