"""Offline coverage and power audit of paired LJ interface velocity intervals.

The only inputs are archived lattice-corrected displacements. Noise and signal
generation use Å, ps and m/s. All decision counts come from the production fit
or a labelled sensitivity calculation with alternative interval widths.
"""

import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import platform
import time

import numpy as np
import scipy
from scipy.stats import norm, t

ARCHIVE = Path(__file__).resolve().parents[3] / "benchmark/coexistence"
SOURCE = ARCHIVE / "lj-liquid-long-20261212"
SEED = 12122026
CALIBRATION = 4096
TRIALS = 1000
BLOCKS = (4, 8, 16, 32)
SCALES = (1.0, 0.1, 0.01, 0.005)
STATES = ("steady", "nonstationary", "insufficient_data")
CONTRASTS = ("late_minus_early", "early_minus_full", "late_minus_full")


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def archived_analysis():
    """Replay the frozen estimator used to produce the original LJ audit."""
    path = ARCHIVE / "lj-stationarity-refit-20261212" / "analysis_before.py"
    expected = "1f2d97085e4d07000ebfc1d7231fef1889994ec41ff123b945a2af10b4c1a171"
    if digest(path) != expected:
        raise ValueError("Unexpected baseline estimator digest.")
    spec = importlib.util.spec_from_file_location("lj_baseline", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


analysis = archived_analysis()


def fit(grid, distance):
    """Use the archived estimator without changing either velocity tolerance."""
    return analysis.fit_interface_displacement(grid, distance, grid[[0, -1]])


def estimates(result):
    """Return full slopes and the three correlated contrasts for both faces."""
    full = np.array(result["interface_velocities_m_s"])
    early, late = np.array(result["half_window_interface_velocities_m_s"])
    return np.stack((full, late - early, early - full, late - full))


def widths(result):
    intervals = [result["interface_velocity_ci_m_s"]]
    intervals.extend(result["stationarity_contrast_ci_m_s"][k] for k in CONTRASTS)
    return np.diff(intervals, axis=-1)[..., 0] / 2


def linear_map(grid):
    """Independent OLS map from increments to all four slope quantities."""
    early = grid <= (grid[0] + grid[-1]) / 2 + 1e-10
    cumulative = np.tri(len(grid), len(grid) - 1, k=-1)
    slopes = []
    for mask in (np.ones(len(grid), bool), early, ~early):
        design = np.column_stack((grid[mask], np.ones(mask.sum())))
        slopes.append(100 * np.linalg.lstsq(design, cumulative[mask], rcond=None)[0][0])
    full, first, last = slopes
    return np.stack((full, last - first, first - full, last - full))


def classify(values, half):
    """Apply the two physical margins to a batch of candidate intervals."""
    full = abs(values[:, 0])
    lower = np.maximum(1.0, 0.25 * (full - half[:, 0]))
    upper = np.maximum(1.0, 0.25 * (full + half[:, 0]))
    epsilon = 1e-12 * np.maximum(1.0, 0.25 * full)
    change = abs(values[:, 1:])
    steady = np.all(change + half[:, 1:] <= (lower + epsilon)[:, None], axis=(1, 2))
    transient = np.any(change - half[:, 1:] > (upper + epsilon)[:, None], axis=(1, 2))
    return np.where(transient, 1, np.where(steady, 0, 2))


def generate(rng, increments, noise, count):
    """Draw circular paired blocks or stationary Gaussian increments."""
    n = len(increments)
    if isinstance(noise, int):
        starts = rng.integers(n, size=(count, (n + noise - 1) // noise))
        indices = (starts[..., None] + np.arange(noise)) % n
        return increments[indices.reshape(count, -1)[:, :n]]
    rho = float(noise)
    draws = rng.normal(size=(count, n, 2))
    draws[:, 1:] *= np.sqrt(1 - rho**2)
    for j in range(1, n):
        draws[:, j] += rho * draws[:, j - 1]
    return draws * 0.5


def calibrated_widths(increments, noise, weights, seed):
    """Calibrate a conditional max-error reference before seeing test draws."""
    steps = generate(np.random.default_rng(seed), increments, noise, CALIBRATION)
    errors = weights @ steps
    sigma = errors.std(axis=0, ddof=1)
    max_error = np.max(np.abs(errors) / sigma, axis=(1, 2))
    cutoff = np.quantile(max_error, 0.95)
    return sigma * cutoff, float(cutoff)


def remove_floor(grid, distances, weights, result, critical):
    """Evaluate the original Bartlett variance with the lag-zero floor disabled."""
    early = grid <= (grid[0] + grid[-1]) / 2 + 1e-10
    residual = distances.copy()
    for mask in (early, ~early):
        design = np.column_stack((grid[mask], np.ones(mask.sum())))
        residual[:, mask] -= design @ (np.linalg.pinv(design) @ distances[:, mask])
    step = np.diff(residual, axis=1)
    scores = weights[None, :, :, None] * step[:, None, :, :]
    diagonal = (scores**2).sum(axis=2)
    variance = diagonal.copy()
    span = result["stationarity_bandwidth_ps"] / (grid[1] - grid[0])
    for lag in range(1, int(np.ceil(span))):
        cross = (scores[:, :, lag:] * scores[:, :, :-lag]).sum(axis=2)
        variance += 2 * (1 - lag / span) * cross
    m = min(early.sum(), (~early).sum()) - 1
    factor = critical * np.sqrt(m / (m - 1))
    return factor * np.sqrt(variance), factor * np.sqrt(np.maximum(variance, diagonal))


def metrics(values, truth, half, target):
    """Count simultaneous coverage and separate incorrect and unresolved calls."""
    calls = classify(values, half)
    included = np.all(np.abs(values - truth) <= half + 1e-10, axis=(1, 2))
    return dict(
        covered=int(included.sum()),
        correct=int((calls == target).sum()),
        wrong=int((calls == 1 - target).sum()),
        unresolved=int((calls == 2).sum()),
        median_change_halfwidth=float(np.median(half[:, 1])),
    )


def controls(grid, signal, target, weights, steps, reference, scale, observed):
    """Run all test cases through CANVAS and verify the OLS centers independently."""
    truth = weights @ np.diff(signal, axis=0)
    walks = np.zeros((TRIALS, len(grid), 2))
    walks[:, 1:] = np.cumsum(steps, axis=1)
    data = signal + scale * walks
    values = np.empty((TRIALS, 4, 2))
    half = np.empty_like(values)
    calls = np.empty(TRIALS, dtype=int)
    for i, trajectory in enumerate(data):
        result = fit(grid, trajectory)
        values[i] = estimates(result)
        half[i] = widths(result)
        calls[i] = STATES.index(result["stationarity_status"])
    np.testing.assert_allclose(
        values, truth + scale * (weights @ steps), atol=1e-9, rtol=0
    )
    np.testing.assert_array_equal(calls, classify(values, half))
    ref = np.broadcast_to(reference * scale, half.shape)
    row = dict(
        production=metrics(values, truth, half, target),
        calibrated=metrics(values, truth, ref, target),
        ratio_late_early=float(np.median(half[:, 1] / ref[:, 1])),
    )
    if scale == 1:
        critical = t.ppf(1 - 0.05 / 16, observed["stationarity_df"])
        normal_ratio = norm.ppf(1 - 0.05 / 16) / critical
        unfloored, check = remove_floor(grid, data, weights, observed, critical)
        np.testing.assert_allclose(half, check, rtol=1e-9, atol=1e-9)
        for name, width in (
            ("normal_only", half * normal_ratio),
            ("no_floor", unfloored),
            ("both", unfloored * normal_ratio),
        ):
            row[name] = metrics(values, truth, width, target)
    return row


def replay(path):
    """Reproduce archived estimates, intervals and labels for every saved window."""
    record = read(path)
    times = np.array(record["tracked_time_ps"])
    distance = np.array(record["displacement_A"])
    for old in record["windows"]:
        new = analysis.fit_interface_displacement(times, distance, old["window_ps"])
        for key in ("stationarity_status", "stationarity_reason", "velocity_m_s"):
            assert new[key] == old[key]
        np.testing.assert_allclose(estimates(new), estimates(old), atol=1e-10, rtol=0)
        np.testing.assert_allclose(widths(new), widths(old), atol=1e-10, rtol=0)
    lo, hi = record["windows"][0]["window_ps"]
    mask = (times >= lo - 1e-10) & (times <= hi + 1e-10)
    grid, x = times[mask], distance[mask]
    np.testing.assert_allclose(np.diff(grid), 0.2, atol=1e-10, rtol=0)
    return grid, x, record["windows"][0], len(record["windows"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    paths = sorted(SOURCE.glob("*K/*-analysis.json"))
    assert len(paths) == 4
    assert analysis.DEFAULT_STEADY_VELOCITY_TOLERANCE_M_S == 1.0
    assert analysis.DEFAULT_STEADY_VELOCITY_RELATIVE_TOLERANCE == 0.25
    archive = read(SOURCE / "summary.json")
    implementation = Path(analysis.__file__)
    assert digest(implementation) == archive["sha256"]["src/coexistence/analysis.py"]
    result = dict(
        seed=SEED,
        draws=TRIALS,
        calibration_draws=CALIBRATION,
        blocks=BLOCKS,
        scales=SCALES,
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        source_sha256=digest(implementation),
        script_sha256=digest(Path(__file__)),
        trajectories={},
        controls=[],
    )
    for i, path in enumerate(paths):
        key = f"{path.parent.name}/{path.stem.split('-')[0]}"
        grid, x, observed, replayed = replay(path)
        weights = linear_map(grid)
        elapsed = grid - grid[0]
        signals = (10 * elapsed, -20 * elapsed + 30 * elapsed**2 / elapsed[-1])
        increments = np.diff(x, axis=0)
        increments -= increments.mean(axis=0)
        entry = dict(
            sha256=digest(path),
            window=observed["window_ps"],
            replayed=replayed,
            status=observed["stationarity_status"],
            raw_m_s=observed["raw_velocity_m_s"],
            widths=widths(observed).tolist(),
            df=observed["stationarity_df"],
            estimates=estimates(observed).tolist(),
            references=[],
            noiseless=[],
        )
        result["trajectories"][key] = entry
        for target, signal in enumerate(signals):
            clean = fit(grid, np.column_stack((signal, signal)) / 100)
            assert clean["stationarity_status"] == STATES[target]
            entry["noiseless"].append(clean["stationarity_status"])
        # The Gaussian stress tests are independent of the archived noise.
        noises = [*BLOCKS, "0", "0.85"] if i % 2 == 0 else BLOCKS
        for j, noise in enumerate(noises):
            seed = np.random.SeedSequence([SEED, i, j])
            calibration, test = seed.spawn(2)
            reference, cutoff = calibrated_widths(
                increments, noise, weights, calibration
            )
            empirical = isinstance(noise, int)
            if empirical:
                values = estimates(observed)[None]
                status = classify(values, reference[None])[0]
                entry["references"].append(
                    dict(
                        block=noise,
                        widths=reference.tolist(),
                        cutoff=cutoff,
                        status=STATES[status],
                        mean_bounds=(
                            values[0, 0].mean()
                            + np.array([-1, 1]) * reference[0].mean()
                        ).tolist(),
                    )
                )
            for target, signal in enumerate(signals):
                for scale in SCALES if empirical else [1.0]:
                    rng = np.random.default_rng(test.spawn(1)[0])
                    steps = generate(rng, increments, noise, TRIALS)
                    row = controls(
                        grid,
                        np.column_stack((signal, signal)) / 100,
                        target,
                        weights,
                        steps,
                        reference,
                        scale,
                        observed,
                    )
                    result["controls"].append(
                        dict(
                            source=key,
                            noise=noise,
                            scale=scale,
                            truth=STATES[target],
                            **row,
                        )
                    )
            print(key, noise, round(time.monotonic() - start, 2), flush=True)
        temp = out / "audit.tmp"
        temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        temp.replace(out / "audit.json")


if __name__ == "__main__":
    main()
