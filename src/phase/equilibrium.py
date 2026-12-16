"""Relaxed-volume Gibbs envelopes on common isotherms."""

from itertools import combinations

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq, linprog

from canvas.constants import EV_PER_ANGSTROM_CUBED_TO_GPA as GPA


def _vector(values, label):
    a = np.asarray(values)
    if (
        a.ndim != 1
        or not a.size
        or a.dtype.kind not in "iuf"
        or not np.isfinite(a).all()
    ):
        raise ValueError(f"Supply a finite numeric vector for {label}.")
    return a.astype(float)


def prepare(p):
    """Check common temperature coverage and convex stable branches."""
    from canvas.phase.schema import resolve_phase_params

    entries = p["thermal_phases"]
    ts = _vector(p["temperatures_k"], "temperatures_k")
    if np.any(ts < 0) or np.any(np.diff(ts) <= 0):
        raise ValueError("Temperatures must be nonnegative and increase strictly.")
    if not isinstance(entries, list) or not entries or p["phases"]:
        raise ValueError("Use thermal_phases separately from static phases.")
    phases = []
    curves = []
    for row in entries:
        if not isinstance(row, dict) or set(row) != {
            "name",
            "composition",
            "volumes_a3",
            "free_energies_ev",
        }:
            raise ValueError(
                "Supply name, composition, volumes_a3 and free_energies_ev per phase."
            )
        v = _vector(row["volumes_a3"], "volumes_a3")
        if len(v) < 4 or v[0] <= 0 or np.any(np.diff(v) <= 0):
            raise ValueError(
                "Provide at least four increasing positive volumes per cell."
            )
        table = np.asarray(row["free_energies_ev"])
        if (
            table.shape != (len(ts), len(v))
            or table.dtype.kind not in "iuf"
            or not np.isfinite(table).all()
        ):
            raise ValueError(
                "Expected a finite T by V free-energy table. Exclude unstable samples."
            )
        spline = CubicSpline(v, table, axis=1, extrapolate=False)
        if np.any(spline(v, 2) <= 0):
            raise ValueError(
                f"{row['name']}: nonconvex branch. Check volume grid and stability."
            )
        curves.append(spline)
        phases.append(
            dict(name=row["name"], composition=row["composition"], energy_ev=0.0)
        )
    resolve_phase_params(dict(phases=phases))
    target = p["target_composition"]
    if target:
        if (
            not isinstance(target, list)
            or len(target) != 1
            or not isinstance(target[0], dict)
        ):
            raise ValueError(
                "Use target_composition = [{...}] with positive integer counts."
            )
        elements = set().union(*(r["composition"] for r in phases))
        if (
            not target[0]
            or set(target[0]) - elements
            or any(type(x) is not int or x <= 0 for x in target[0].values())
        ):
            raise ValueError(
                "Target counts must be positive integers for supplied elements."
            )
    return ts, phases, curves


def _mixture(rows, elements, target):
    counts = np.array([target.get(el, 0) for el in elements], float)
    matrix = np.array([r["fractions"] for r in rows]).T
    g = np.array([r["gibbs_ev_atom"] for r in rows])
    result = linprog(
        g, A_eq=matrix, b_eq=counts / counts.sum(), bounds=(0, None), method="highs"
    )
    if not result.success or not np.allclose(
        matrix @ result.x, counts / counts.sum(), atol=1e-8, rtol=0
    ):
        raise ValueError("Cannot balance the requested composition.")
    return dict(
        composition=target,
        gibbs_ev_atom=float(result.fun),
        atom_fractions={
            r["name"]: float(w) for r, w in zip(rows, result.x) if w > 1e-10
        },
    )


def _pressure_knots(curves, phases, pair, it, grid):
    """Split pressure intervals at extrema of the Gibbs difference.

    d(G_i-G_j)/dP vanishes at equal atomic volumes. On a common volume
    interval, the difference of the two spline derivatives is quadratic.
    """
    if len(grid) < 2:
        return grid
    i, j = pair
    ni, nj = (sum(phases[k]["composition"].values()) for k in pair)
    a, b = curves[i], curves[j]
    left = max(a.x[0] / ni, b.x[0] / nj)
    right = min(a.x[-1] / ni, b.x[-1] / nj)
    if left >= right:
        return grid
    knots = np.unique(np.r_[a.x / ni, b.x / nj])
    knots = knots[(knots >= left) & (knots <= right)]
    extra = []
    for lo, hi in zip(knots, knots[1:]):
        start = (lo + hi) / 2
        coefficients = [
            (
                a(start * ni, m)[it] * ni ** (m - 1)
                - b(start * nj, m)[it] * nj ** (m - 1)
            )
            for m in (3, 2, 1)
        ]
        coefficients[0] *= 0.5
        for x in np.roots(coefficients):
            v = start + x.real
            if np.isreal(x) and lo - 1e-12 <= v <= hi + 1e-12:
                q = float(-GPA * a(v * ni, 1)[it])
                if grid[0] < q < grid[-1] and all(abs(q - z) > 1e-9 for z in extra):
                    extra.append(q)
    return sorted(set(grid + extra))


def thermal_diagram(p):
    """Minimize F+PV without extrapolation, then compare competing mixtures."""
    from canvas.phase.engine import phase_diagram

    ts, phases, curves = prepare(p)
    pressures = sorted(set([p["pressure_gpa"], *p["pressure_grid_gpa"]]))

    def branch(i, t, pressure):
        curve = curves[i]

        def at(v, order):
            return float(np.interp(t, ts, curve(v, order)))

        def derivative(v):
            return at(v, 1) + pressure / GPA

        left, right = curve.x[[0, -1]]
        if derivative(left) >= 0 or derivative(right) <= 0:
            raise ValueError(
                f"{phases[i]['name']}: equilibrium outside sampled volumes at {t:g} K, {pressure:g} GPa."
            )
        v = brentq(derivative, left, right)
        n = sum(phases[i]["composition"].values())
        return (at(v, 0) + v * pressure / GPA) / n, v / n, v * at(v, 2) * GPA

    def point(t, pressure):
        samples = [branch(i, t, pressure) for i in range(len(phases))]
        inputs = [
            dict(r, energy_ev=g * sum(r["composition"].values()))
            for r, (g, _, _) in zip(phases, samples)
        ]
        hull = phase_diagram(inputs)
        hull.update(pressure_gpa=float(pressure), temperature_k=float(t))
        for r, (g, v, b) in zip(hull["phases"], samples):
            r.pop("enthalpy_ev_atom")
            r.update(gibbs_ev_atom=g, volume_a3_atom=v, bulk_gpa=b)
        if p["target_composition"]:
            hull["equilibrium"] = _mixture(
                hull["phases"], hull["elements"], p["target_composition"][0]
            )
        return hull

    grid = {(t, q): point(t, q) for t in ts for q in pressures}
    transitions = []
    for axis, scan, fixed in [
        ("pressure", pressures, ts),
        ("temperature", ts, pressures),
    ]:
        for index, value in enumerate(fixed):

            def coords(s):
                return (value, s) if axis == "pressure" else (s, value)

            for i, j in combinations(range(len(phases)), 2):
                rows = grid[coords(scan[0])]["phases"]
                if rows[i]["fractions"] != rows[j]["fractions"]:
                    continue

                def gap(x):
                    return branch(i, *coords(x))[0] - branch(j, *coords(x))[0]

                knots = (
                    _pressure_knots(curves, phases, (i, j), index, scan)
                    if axis == "pressure"
                    else scan
                )
                signs = [gap(x) for x in knots]
                nonzero = [k for k, y in enumerate(signs) if abs(y) > 1e-12]
                for a, b in zip(nonzero, nonzero[1:]):
                    if signs[a] * signs[b] >= 0:
                        continue
                    if b - a > 2:
                        raise ValueError("Extended degeneracy. Refine the P-T grid.")
                    t, q = coords(brentq(gap, knots[a], knots[b]))
                    rows_at = point(t, q)["phases"]
                    low, high = (
                        (rows_at[i], rows_at[j])
                        if signs[a] < 0
                        else (rows_at[j], rows_at[i])
                    )
                    if low["on_hull"] and high["on_hull"]:
                        transitions.append(
                            dict(
                                axis=axis,
                                temperature_k=float(t),
                                pressure_gpa=float(q),
                                before=low["name"],
                                after=high["name"],
                                delta_volume_a3_atom=high["volume_a3_atom"]
                                - low["volume_a3_atom"],
                            )
                        )
    return dict(grid=list(grid.values()), transitions=transitions)
