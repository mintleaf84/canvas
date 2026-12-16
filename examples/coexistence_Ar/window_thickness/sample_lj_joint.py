"""Build independent groups of paired noise paths for offline joint screening."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from canvas.coexistence import analysis

from plan_lj_sampling import BASE, DRIFT, digest, load_sources

SEED = 2026121204
GROUPS = 64
SIZE = 24
SIZES = (3, 6, 12, SIZE)
SCALES = (1., .1, .03, .005)


def features(fit):
    """Store the same eight estimates and radii as the production fit."""
    full = np.array(fit["interface_velocities_m_s"])
    early, late = np.array(fit["half_window_interface_velocities_m_s"])
    values = np.stack((full, late - early, early - full, late - full))
    intervals = [fit["interface_velocity_ci_m_s"],
                 *fit["stationarity_contrast_ci_m_s"].values()]
    return values, np.ptp(intervals, axis=2) / 2


def walks(x, block, seed):
    """Draw matched face increments or stationary AR increments, never MD."""
    rng = np.random.default_rng(seed)
    dx = np.diff(x, axis=0)
    dx -= dx.mean(axis=0)
    n = len(dx)
    for _ in range(GROUPS * SIZE):
        if block:
            starts = rng.integers(n, size=(n + block - 1) // block)
            idx = (starts[:, None] + np.arange(block)).ravel()[:n] % n
            noise = dx[idx]
        else:
            noise = rng.normal(0, .5, size=dx.shape)
            noise[1:] *= np.sqrt(1 - .85**2)
            noise = lfilter([1.], [1., -.85], noise, axis=0)
        yield np.vstack((np.zeros(2), noise.cumsum(axis=0)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    manifest = json.loads((BASE / "lj-fluctuations-20261212/manifest.json").read_text())
    assert manifest["estimator"] == digest(Path(analysis.__file__))
    sources = load_sources()
    observed = {}
    for i, (key, records) in enumerate(sources.items()):
        archive = DRIFT / f"{key}-drifts.npz"
        assert manifest["input_sha256"][key] == digest(archive)
        old = records["original"]["original"]["fits"][0]
        lo, hi = old["sampled_window_ps"]
        with np.load(archive) as data:
            time = data["time_ps"]
            use = (time >= lo - 1e-10) & (time <= hi + 1e-10)
            x = data["original_original_x_A"][use]
            t = time[use]
        fit = analysis.fit_interface_displacement(t, x, [lo, hi])
        np.testing.assert_allclose(features(fit), features(old), atol=1e-8, rtol=0)
        assert fit["stationarity_status"] == old["stationarity_status"]
        observed[key] = fit
        for block in ((4, 16, 32, 0) if i % 2 == 0 else (4, 16, 32)):
            seed = np.random.SeedSequence([SEED, i, block])
            samples = np.empty((GROUPS * SIZE, 2, 4, 2))
            examples = []
            for j, y in enumerate(walks(x, block, seed)):
                result = analysis.fit_interface_displacement(t, y, [lo, hi])
                samples[j] = features(result)
                if j < 3:
                    examples.append(y)
            name = f"{key}-{block}" if block else f"{key.split('-')[0]}-AR-0"
            np.savez_compressed(out / f"{name}.npz", t=t, examples=examples,
                                samples=samples.reshape(GROUPS, SIZE, 2, 4, 2))
            print(name, len(samples), flush=True)
    record = dict(seed=SEED, groups=GROUPS, size=SIZE, observed=observed,
                  estimator=manifest["estimator"], inputs=manifest["input_sha256"],
                  sampler=digest(Path(__file__)))
    (out / "replay.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
