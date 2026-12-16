"""Reproduce previous failures and build fresh independent noise groups offline."""

import argparse
import json
from pathlib import Path
import platform

import numpy as np
import scipy

from canvas.coexistence import analysis

from audit_lj_joint import measure, scenarios
from plan_lj_sampling import BASE, DRIFT, digest, load_sources
from sample_lj_joint import GROUPS, SIZE, features, walks

PREVIOUS = BASE / "lj-joint-screen-20261212"
SEED = 2026121205


def replay_failures():
    """Check the previous held-out group counts before sampling new paths."""
    checks = json.loads((PREVIOUS / "checksums.json").read_text())
    targets = {"opposed_edge": [0, 704, 0, 0], "minority_edge": [0, 704, 704, 0],
               "single_edge": [0, 699, 699, 97]}
    counts = {name: np.zeros(4, dtype=int) for name in targets}
    for path in sorted(PREVIOUS.glob("*K-*-*.npz")):
        assert digest(path) == checks[path.name]
        if path.stem == "70K-canvas-4" or "-AR-" in path.stem:
            continue
        with np.load(path) as data:
            t, samples = data["t"], data["samples"]
        for name, truth, _ in scenarios(t):
            if name in targets:
                v = truth + .03 * samples[:, :, 0]
                w = .03 * samples[:, :, 1]
                counts[name] += [r["false_accept"] for r in measure(name, truth, v, w)]
    for name, row in counts.items():
        np.testing.assert_array_equal(row, targets[name])
    print("Archived false acceptances reproduced", targets, flush=True)
    return targets


def sample(t, x, block, seed):
    """Use production marginal standard errors before the simultaneous cutoff."""
    split = int((t <= (t[-1] + t[0]) / 2 + 1e-10).sum())
    shorter = min(split, len(t) - split) - 1
    length = min(round(np.sqrt(2 * (len(t) - 2))), shorter // 3)
    norms = analysis._joint_normal_draws(len(t) - 1, split)[0]
    dt = np.ptp(t) / (len(t) - 1)
    samples = np.empty((GROUPS * SIZE, 3, 4, 2))
    examples = []
    for i, y in enumerate(walks(x, block, seed)):
        fit = analysis.fit_interface_displacement(t, y, t[[0, -1]])
        samples[i, :2] = features(fit)
        parts = (np.diff(y[:split], axis=0), np.diff(y[split:], axis=0))
        covariance, _ = analysis._tapered_covariance(parts, length)
        samples[i, 2] = norms[:, None] * np.sqrt(covariance.diagonal()) / dt
        if i < 3:
            examples.append(y)
    ratios = samples[:, 1] / samples[:, 2]
    assert np.max(np.ptp(ratios, axis=(1, 2))) < 1e-7
    assert np.min(ratios) > 1.96
    return samples.reshape(GROUPS, SIZE, 3, 4, 2), examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    previous = json.loads((PREVIOUS / "replay.json").read_text())
    assert SEED != previous["seed"]
    assert previous["estimator"] == digest(Path(analysis.__file__))
    observed = {}
    replayed = replay_failures()
    for i, (key, records) in enumerate(load_sources().items()):
        archive = DRIFT / f"{key}-drifts.npz"
        assert previous["inputs"][key] == digest(archive)
        lo, hi = records["original"]["original"]["fits"][0]["sampled_window_ps"]
        with np.load(archive) as data:
            time = data["time_ps"]
            use = (time >= lo - 1e-10) & (time <= hi + 1e-10)
            x, t = data["original_original_x_A"][use], time[use]
        fit = analysis.fit_interface_displacement(t, x, [lo, hi])
        old = previous["observed"][key]
        np.testing.assert_allclose(features(fit), features(old), atol=1e-8, rtol=0)
        assert fit["stationarity_status"] == old["stationarity_status"]
        observed[key] = fit
        for block in ((4, 16, 32, 0) if i % 2 == 0 else (4, 16, 32)):
            seed = np.random.SeedSequence([SEED, i, block])
            samples, examples = sample(t, x, block, seed)
            name = f"{key}-{block}" if block else f"{key.split('-')[0]}-AR-0"
            np.savez_compressed(out / f"{name}.npz", t=t, samples=samples,
                                examples=examples)
            print(name, GROUPS * SIZE, flush=True)
    result = dict(seed=SEED, groups=GROUPS, size=SIZE, replayed=replayed,
                  estimator=previous["estimator"], inputs=previous["inputs"],
                  observed=observed, python=platform.python_version(),
                  numpy=np.__version__, scipy=scipy.__version__,
                  sampler=digest(Path(__file__)))
    (out / "replay.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
