"""Estimate conditional steady-screen power from existing paired LJ increments."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.stats import binom

from canvas.coexistence import analysis

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "benchmark/coexistence"
DRIFT = BASE / "lj-lattice-drift-20261212"
POSITION = BASE / "lj-interface-noise-20261212"
SEED = 2026121203
DRAWS = 300


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_sources():
    record = json.loads((DRIFT / "drift.json").read_text())
    assert Path(analysis.__file__).resolve() == ROOT / "src/coexistence/analysis.py"
    assert all(digest(ROOT / k) == v for k, v in record["sha256"].items())
    assert analysis.DEFAULT_STEADY_VELOCITY_TOLERANCE_M_S == 1.
    assert analysis.DEFAULT_STEADY_VELOCITY_RELATIVE_TOLERANCE == .25
    return record["records"]


def paired_noise(x, block, seed):
    """Keep the two increments from each time step together in circular blocks."""
    rng = np.random.default_rng(seed)
    dx = np.diff(x, axis=0)
    dx -= dx.mean(axis=0)
    size = len(dx)
    for _ in range(DRAWS):
        starts = rng.integers(size, size=(size + block - 1) // block)
        idx = (starts[:, None] + np.arange(block)).ravel()[:size] % size
        yield np.vstack((np.zeros(2), dx[idx].cumsum(axis=0)))


def response(time, x, block, seed, sign):
    """Measure intervals once per draw, then verify the affine rescaling."""
    centers, radii, changes, paths = [], [], [], []
    for y in paired_noise(x, block, seed):
        fit = analysis.fit_interface_displacement(time, y, time[[0, -1]])
        centers.append(fit["interface_velocities_m_s"])
        radii.append(np.ptp(fit["interface_velocity_ci_m_s"], axis=1) / 2)
        ci = np.asarray(list(fit["stationarity_contrast_ci_m_s"].values()))
        changes.append(np.abs(ci).max(axis=(0, 2)))
        paths.append(y)
    centers, radii, changes = map(np.array, (centers, radii, changes))
    for speed in (10., 25., 40.):
        def steady(factor):
            scale = np.sqrt(factor)
            lower = np.maximum(1., .25 * (abs(sign * speed + centers / scale)
                                          - radii / scale))
            return (changes / scale <= lower + 1e-12).all(axis=1)

        row = dict(speed_m_s=sign * speed, draws=DRAWS)
        for factor in (1, 4, 16, 64, 256, 1024, 4096):
            decisions = steady(factor)
            row[f"steady_x{factor}"] = int(decisions.sum())
            for call in (False, True):
                idx = np.flatnonzero(decisions == call)
                if idx.size:
                    y = sign * speed * (time - time[0])[:, None] / 100
                    y = y + paths[idx[0]] / np.sqrt(factor)
                    fit = analysis.fit_interface_displacement(time, y, time[[0, -1]])
                    assert (fit["stationarity_status"] == "steady") == call
        # Evaluate a geometric grid, without assuming an exact power law in p.
        for factor in np.geomspace(1, 1e6, 601):
            if steady(factor).mean() >= .8:
                row["variance_factor_80"] = float(factor)
                break
        assert "variance_factor_80" in row
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, (source, record) in enumerate(load_sources().items()):
        fit = record["original"]["original"]["fits"][0]
        lo, hi = fit["sampled_window_ps"]
        with np.load(DRIFT / (source + "-drifts.npz")) as data:
            t = data["time_ps"]
            use = (t >= lo - 1e-10) & (t <= hi + 1e-10)
            x = data["original_original_x_A"][use]
        sign = 1 if source.startswith("70") else -1
        for block in (4, 16, 32):
            seed = np.random.SeedSequence([SEED, i, block])
            for result in response(t[use], x, block, seed, sign):
                rows.append(dict(source=source, block=block, **result))
            print(source, block, flush=True)
    save(out / "power.csv", rows)
    counts = []
    for p in (.2, .5, .8, .9):
        n = next(n for n in range(3, 500) if binom.sf(2, n, p)**2 >= .95)
        counts.append(dict(assumed_probability=p, per_temperature=n,
                           joint_probability=binom.sf(2, n, p)**2))
    save(out / "replicas.csv", counts)


if __name__ == "__main__":
    main()
