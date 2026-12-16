"""Binary substitutional regular and subregular solutions at fixed pressure."""

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, xlogy

from canvas.constants import BOLTZMANN_CONSTANT_EV_K
from canvas.phase.equilibrium import _vector


def solution_inputs(p):
    """Validate the model and requested state points."""
    coeff = _vector(p["solution_ev_atom"], "solution_ev_atom")
    temperatures = _vector(p["temperatures_k"], "temperatures_k")
    fractions = _vector(p["solute_fractions"], "solute_fractions")
    if (
        len(coeff) > 2
        or np.any(temperatures <= 0)
        or np.any(np.diff(temperatures) <= 0)
        or np.any((fractions < 0) | (fractions > 1))
    ):
        raise ValueError(
            "Supply [L0] or [L0,L1], increasing positive T and fractions in [0,1]."
        )
    return coeff, temperatures, fractions


def solution_diagram(p):
    """Find binodals from equal tangent slopes and intercepts without a grid."""
    coeff, temperatures, fractions = solution_inputs(p)
    l0 = coeff[0]
    l1 = coeff[1] if len(coeff) == 2 else 0.0
    x = np.polynomial.Polynomial([0.0, 1.0])
    excess = x * (1 - x) * (l0 + l1 * (1 - 2 * x))
    derivative = excess.deriv()
    stability = -x * (1 - x) * excess.deriv(2)

    def interior(poly):
        return sorted(
            r.real for r in poly.roots() if abs(r.imag) < 1e-12 and 0 < r.real < 1
        )

    maxima = interior(stability.deriv())
    peak = max(maxima, key=stability, default=0.0)
    critical = max(0.0, stability(peak)) / BOLTZMANN_CONSTANT_EV_K
    grid = []
    for t in temperatures:
        kt = BOLTZMANN_CONSTANT_EV_K * t

        def gibbs(z):
            return excess(z) + kt * (xlogy(z, z) + xlogy(1 - z, 1 - z))

        spinodal = []
        gap = []
        if t < critical:
            spinodal = interior(stability - kt)
            if len(spinodal) != 2:
                raise ValueError("Spinodal roots unresolved at this temperature.")
            low, high = np.log(np.array(spinodal) / (1 - np.array(spinodal)))

            def slope(y):
                return kt * y + derivative(expit(y))

            def contacts(mu):
                def residual(y):
                    return slope(y) - mu

                return expit([brentq(residual, -745, low), brentq(residual, high, 745)])

            def difference(mu):
                a, b = contacts(mu)
                return gibbs(b) - gibbs(a) - mu * (b - a)

            mu = brentq(difference, slope(high), slope(low), xtol=1e-15)
            a, b = contacts(mu)
            if not 0 < a < b < 1:
                raise ValueError("Solubility below floating-point resolution.")
            gap = [a, b]
        points = []
        for z in fractions:
            split = bool(gap and gap[0] < z < gap[1])
            sites = gap if split else [z]
            if split:
                fraction = (z - a) / (b - a)
                weights = [1 - fraction, fraction]
            else:
                weights = [1.0]
            points.append(
                dict(
                    x=z,
                    phase_compositions=sites,
                    phase_fractions=weights,
                    homogeneous_ev_atom=gibbs(z),
                    equilibrium_ev_atom=float(np.dot(weights, gibbs(np.array(sites)))),
                    unstable=bool(spinodal and spinodal[0] < z < spinodal[1]),
                )
            )
        grid.append(
            dict(temperature_k=t, binodal=gap, spinodal=spinodal, points=points)
        )
    return dict(
        critical_temperature_k=critical,
        critical_fraction=peak if critical else None,
        solution_ev_atom=coeff.tolist(),
        grid=grid,
    )
