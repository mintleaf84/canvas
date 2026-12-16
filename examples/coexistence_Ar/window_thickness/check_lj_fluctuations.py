"""Quantify finite-window bias and test interface-mode conventions without MD."""

import argparse
import csv
from pathlib import Path

import numpy as np

from audit_lj_fluctuations import DT, acf, modes, msd, remove_drift
from plan_lj_sampling import save


def random_walk_reference(n, seed):
    """Compute the OLS residual-MSD bias for independent unit-diffusivity walks."""
    t = np.arange(n) * DT
    cumulative = np.tri(n, n - 1, -1)
    kernel = remove_drift(t, cumulative)
    rng = np.random.default_rng(seed)
    dt = np.sqrt(2 * DT)
    data = np.vstack((np.zeros(4096), (rng.normal(size=(n - 1, 4096)) * dt)
                      .cumsum(axis=0)))
    residual = remove_drift(t, data)
    rows = []
    for lag in (1, 5, 10, 20, 40):
        # The squared weight norm times increment variance gives expected MSD.
        weights = kernel[lag:] - kernel[:-lag]
        expected = (weights**2).sum(axis=1).mean() / lag
        sampled = np.mean((residual[lag:] - residual[:-lag])**2) / (2 * lag * DT)
        assert abs(expected - sampled) < .035
        rows.append(dict(duration_ps=t[-1], lag_ps=lag * DT, expected_D=expected,
                         sampled_D=sampled, true_D=1.))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out.resolve()
    t = np.arange(161) * DT
    signal = np.column_stack((t, -t))
    np.testing.assert_allclose(modes(signal)[:, 2], 0)
    np.testing.assert_allclose(modes(abs(signal))[:, 3], 0)
    np.testing.assert_allclose(msd(signal, 40)[:, 0], t[1:41]**2)
    np.testing.assert_allclose(remove_drift(t, signal), 0, atol=1e-12)
    for n in (161, 241):
        y = np.random.default_rng(n).normal(size=(n, 4))
        y -= y.mean(axis=0)
        exact = np.stack([(y[:n - k] * y[k:]).sum(axis=0) for k in range(41)])
        np.testing.assert_allclose(acf(y, 40), exact / exact[0], atol=1e-12)
    rows = random_walk_reference(161, 120414) + random_walk_reference(241, 120415)
    save(out / "finite_window.csv", rows)
    with (out / "channels.csv").open() as stream:
        observed = list(csv.DictReader(stream))
    for key in sorted({r["source"] for r in observed}):
        group = [r for r in observed if r["source"] == key and r["channel"] == "growth"]
        assert len(group) == 8
        for name in ("D_app_1ps", "D_app_8ps", "position_e_ps"):
            values = [float(r[name]) for r in group]
            print(key, name, min(values), max(values))
    print("Verified imposed modes, drift removal, direct ACF and finite-time bias.")


if __name__ == "__main__":
    main()
