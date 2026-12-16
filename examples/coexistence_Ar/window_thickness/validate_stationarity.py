"""Compare archived and current stationarity intervals without running MD."""

import argparse
import inspect
import json
from pathlib import Path
import platform

import numpy as np
import scipy

from canvas.coexistence import analysis

import audit_uncertainty as audit

SEED = 2026121202
FIT = analysis.fit_interface_displacement
BASELINE = audit.analysis.fit_interface_displacement


def compare(grid, x, window):
    """Keep classification, the API and the measured slopes under test."""
    old = BASELINE(grid, x, window)
    new = FIT(grid, x, window)
    assert old.keys() == new.keys()
    for key in (
        "raw_velocity_m_s", "interface_velocities_m_s",
        "half_window_interface_velocities_m_s", "half_window_velocity_m_s",
        "stationarity_spread_m_s", "stationarity_tolerance_m_s",
    ):
        assert new[key] == old[key], key
    for fit in (old, new):
        accepted = fit["stationarity_status"] == "steady"
        assert fit["velocity_m_s"] == (fit["raw_velocity_m_s"] if accepted else None)
    return old, new


def controls(grid, signal, target, steps, scale, weights):
    """Use identical noisy observations for both estimators, with independent OLS."""
    truth = weights @ np.diff(signal, axis=0)
    trajectories = np.zeros((len(steps), len(grid), 2))
    trajectories[:, 1:] = np.cumsum(steps, axis=1)
    trajectories = signal + scale * trajectories
    values = np.empty((len(steps), 4, 2))
    half = np.empty((2, *values.shape))
    calls = np.empty((2, len(steps)), dtype=int)
    window = grid[[0, -1]]
    for i, x in enumerate(trajectories):
        pair = compare(grid, x, window)
        values[i] = audit.estimates(pair[1])
        for j, fit in enumerate(pair):
            half[j, i] = audit.widths(fit)
            calls[j, i] = audit.STATES.index(fit["stationarity_status"])
    np.testing.assert_allclose(values, truth + scale * (weights @ steps),
                               atol=1e-9, rtol=0)
    row = dict(scale=scale, signal=audit.STATES[target], draws=len(steps))
    for name, widths, statuses in zip(("old", "new"), half, calls):
        np.testing.assert_array_equal(audit.classify(values, widths), statuses)
        row[name] = audit.metrics(values, truth, widths, target)
    return row


def validate(path, index):
    """Replay every archived window and run controls on the primary time grid."""
    grid, x, _, _ = audit.replay(path)
    raw = audit.read(path)
    windows = []
    for saved in raw["windows"]:
        old, new = compare(raw["tracked_time_ps"], raw["displacement_A"],
                           saved["window_ps"])
        windows.append(dict(window=saved["window_ps"], old=old, new=new))
    weights = audit.linear_map(grid)
    elapsed = grid - grid[0]
    signals = (10 * elapsed, -20 * elapsed + 30 * elapsed**2 / elapsed[-1])
    increments = np.diff(x, axis=0)
    increments -= increments.mean(axis=0)
    rows = []
    noises = [*audit.BLOCKS, "0", "0.85"] if index % 2 == 0 else audit.BLOCKS
    for target, curve in enumerate(signals):
        signal = np.column_stack((curve, curve)) / 100
        clean = compare(grid, signal, grid[[0, -1]])
        assert all(r["stationarity_status"] == audit.STATES[target] for r in clean)
        for j, noise in enumerate(noises):
            empirical = isinstance(noise, int)
            cases = [(1., 500), (.1, 200), (.005, 200)] if empirical else [(1., 1000)]
            for k, (scale, count) in enumerate(cases):
                seed = np.random.SeedSequence([SEED, index, j, k, target])
                steps = audit.generate(np.random.default_rng(seed), increments,
                                       noise, count)
                row = controls(grid, signal, target, steps, scale, weights)
                rows.append(dict(noise=noise, **row))
            print(index, target, noise, flush=True)
    return dict(sha256=audit.digest(path), windows=windows, controls=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    assert inspect.signature(FIT) == inspect.signature(BASELINE)
    assert analysis.DEFAULT_STEADY_VELOCITY_TOLERANCE_M_S == 1.
    assert analysis.DEFAULT_STEADY_VELOCITY_RELATIVE_TOLERANCE == .25
    paths = sorted(audit.SOURCE.glob("*K/*-analysis.json"))
    assert len(paths) == 4
    sources = [Path(p) for p in (analysis.__file__, audit.analysis.__file__,
                                 audit.__file__, __file__)]
    hashes = {p.name: audit.digest(p) for p in sources}
    records = {}
    for index, path in enumerate(paths):
        key = f"{path.parent.name}/{path.stem.split('-')[0]}"
        records[key] = validate(path, index)
    assert sum(len(r["windows"]) for r in records.values()) == 14
    assert hashes == {p.name: audit.digest(p) for p in sources}
    result = dict(seed=SEED, python=platform.python_version(), numpy=np.__version__,
                  scipy=scipy.__version__, sha256=hashes, records=records)
    (out / "validation.json").write_text(json.dumps(result, indent=2,
                                                   allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
