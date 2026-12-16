"""Isolate spatial interface localization errors on four archived LJ paths."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import logit

from canvas.coexistence import analysis as model

from extract_lj_order import ARCHIVE, ROOT, digest

BINS = 48
SEED = 121220261
# Solid threshold (0 means a ramp), mesh refinement, Gaussian width, fit.
METHODS = {
    "original": (7, 1, 1., False),
    "hard6": (6, 1, 1., False),
    "hard8": (8, 1, 1., False),
    "soft": (0, 1, 1., False),
    "tanh": (7, 1, 1., True),
    "fine": (7, 4, 1., False),
    "wide": (7, 1, 1.5, False),
    "wider": (7, 1, 2., False),
    "soft_fine": (0, 4, 1., False),
    "soft_fine_wide": (0, 4, 1.5, False),
    "soft_fine_tanh": (0, 4, 1., True),
    "soft_fine_wide_tanh": (0, 4, 1.5, True),
}


def profile(z, bonds, threshold, refinement, width):
    """Smooth the score and particle density separately on the periodic axis."""
    scores = bonds >= threshold if threshold else np.clip((bonds - 2) / 9, 0, 1)
    size = BINS * refinement
    coordinate = z * size - (0.5 if refinement > 1 else 0)
    index = np.floor(coordinate).astype(int)
    fraction = coordinate - index
    rows = np.arange(len(z))[:, None] * size

    def deposit(weights):
        def add(offset, values):
            locations = rows + (index + offset) % size
            return np.bincount(locations.ravel(), values.ravel(),
                               minlength=len(z) * size).reshape(len(z), size)

        if refinement == 1:
            grid = add(0, weights)
        else:
            grid = add(0, weights * (1 - fraction)) + add(1, weights * fraction)
        return gaussian_filter1d(grid, width * refinement, axis=1, mode="wrap")

    density = deposit(np.ones_like(z))
    return deposit(scores) / np.where(density > 0, density, np.nan)


def tanh_centers(p, edges, refinement):
    """Fit logit(p) = a + b*x locally, down-weighting near-saturated tails."""
    size = p.shape[1]
    offsets = np.arange(-3 * refinement, 3 * refinement + 1)
    index = np.floor(edges * size).astype(int)[:, :, None] + offsets
    x = ((index + .5) / size - edges[:, :, None]) * BINS
    prob = p[np.arange(len(p))[:, None, None], index % size]
    weights = prob * (1 - prob) * (np.abs(x) <= 2.5)
    denom = weights.sum(axis=2, keepdims=True)
    weights /= np.where(denom > 0, denom, np.nan)
    y = logit(np.clip(prob, 1e-8, 1 - 1e-8))
    center = (weights * x).sum(axis=2)
    xc = x - center[:, :, None]
    variance = (weights * xc**2).sum(axis=2)
    slope = (weights * xc * y).sum(axis=2) / np.where(variance > 0, variance, np.nan)
    valid = slope * [1., -1.] > 0
    shift = center - (weights * y).sum(axis=2) / np.where(valid, slope, np.nan)
    return edges + np.where(abs(shift) <= 1, shift, np.nan) / BINS


def locate(z, bonds, method):
    """Keep the same two-crossing requirement and minimum physical separation."""
    threshold, refinement, width, fit = METHODS[method]
    p = profile(z, bonds, threshold, refinement, width)
    high = p >= .5
    change = high != np.roll(high, -1, axis=1)
    valid = (change.sum(axis=1) == 2) & np.isfinite(p).all(axis=1)
    idx = np.stack([(change & mask).argmax(axis=1) for mask in (~high, high)], 1)
    row = np.arange(len(z))[:, None]
    delta = p[row, (idx + 1) % p.shape[1]] - p[row, idx]
    frac = (.5 - p[row, idx]) / np.where(delta != 0, delta, 1.)
    edges = (idx + .5 + frac) / p.shape[1]
    for stage in range(1 + int(fit)):
        if stage:
            edges = tanh_centers(p, edges, refinement)
        thickness = (edges[:, 1] - edges[:, 0]) % 1
        valid &= np.minimum(thickness, 1 - thickness) > 4 / BINS
    edges[~valid] = np.nan
    return edges % 1


def track(z, bonds, height, edges):
    """Reuse both original local lattice references, stopping at the first loss."""
    drift = []
    solid = bonds >= 7
    for i, pair in enumerate(edges):
        if not np.isfinite(pair).all():
            return i, drift, "interface_not_resolved"
        if i:
            step, _, reason = model._local_lattice_steps(
                z[i - 1], z[i], edges[i - 1], pair, solid[i - 1] & solid[i],
                height[i - 1:i + 1], 4.8, BINS,
            )
            if reason:
                return i, drift, reason
            drift.append(step)
    return len(edges), drift, None


def perturb(z, bonds, height, edges, method, subsets):
    """Measure grid-phase sensitivity and complementary half-sample disagreement."""
    offsets = np.arange(5) / (5 * BINS)
    errors = []
    for shift in offsets:
        shifted = locate((z + shift) % 1, bonds, method)
        error = model._periodic_delta(shifted - shift - edges)
        errors.append(error * height[:, None])
    errors = np.array(errors)
    phase_ok = np.isfinite(errors).all(axis=(0, 2))
    phase = errors[:, phase_ok].std(axis=0)
    pairs = []
    for indices in np.split(subsets, 2, axis=-1):
        rows = np.arange(0, len(z), 5)[None, :, None]
        half_z = z[rows, indices].reshape(-1, indices.shape[-1])
        half_bonds = bonds[rows, indices].reshape(half_z.shape)
        pairs.append(locate(half_z, half_bonds, method))
    heights = np.tile(height[::5], len(subsets))
    split = model._periodic_delta(pairs[0] - pairs[1]) * heights[:, None] / 2
    split_ok = np.isfinite(split).all(axis=1)
    return dict(phase_rms_A=rms(phase), phase_lost=int((~phase_ok).sum()),
                phase_total=len(phase_ok), split_rms_A=rms(split[split_ok]),
                split_lost=int((~split_ok).sum()), split_total=len(split_ok))


def rms(values):
    return float(np.sqrt(np.mean(values**2))) if values.size else None


def halfwidth(fit):
    ci = fit["stationarity_contrast_ci_m_s"]["late_minus_early"]
    return (np.ptp(ci, axis=1) / 2).tolist()


def compare(out, path, seed):
    """Replay archived windows without selecting or interpolating time samples."""
    temp, engine = path.stem.split("-")
    record = json.loads((ARCHIVE / temp / f"{engine}-analysis.json").read_text())
    with np.load(path) as data:
        t, z, bonds, h = (data[k] for k in ("time", "z", "bonds", "height"))
    windows = [r["window_ps"] for r in record["windows"]]
    start, end = windows[0]
    use = (t >= start - 1e-10) & (t <= end + 1e-10)
    rng = np.random.default_rng(seed)
    subsets = rng.random((4, *z[use][::5].shape)).argsort(axis=-1)
    results, series = {}, {}
    for method in METHODS:
        edges = locate(z, bonds, method)
        count, drift, reason = track(z, bonds, h, edges)
        row = perturb(z[use], bonds[use], h[use], edges[use], method, subsets)
        row.update(frames=count, tracking_loss=reason,
                   failure_ps=float(t[count]) if reason else None)
        results[method] = row
        if count < 2:
            continue
        x = model.interface_displacements(edges[:count], h[:count], drift)
        if method == "original":
            np.testing.assert_allclose(x, record["displacement_A"], atol=1e-9, rtol=0)
            baseline_drift, baseline_edges = drift, edges
        series[method + "_edges"] = edges
        series[method + "_x"] = x
        fits = [model.fit_interface_displacement(t[:count], x, w) for w in windows]
        row["fits"] = fits
        if reason:
            continue
        fixed = model.interface_displacements(edges, h, baseline_drift)
        fixed_fit = model.fit_interface_displacement(t, fixed, windows[0])
        diff = model._periodic_delta(edges - baseline_edges) * h[:, None]
        row.update(
            rough_A=rms(np.diff(x[use], n=2, axis=0)) / np.sqrt(6),
            fixed_rough_A=rms(np.diff(fixed[use], n=2, axis=0)) / np.sqrt(6),
            offset_A=diff[use].mean(axis=0).tolist(),
            velocity=fits[0]["raw_velocity_m_s"],
            fixed_velocity=fixed_fit["raw_velocity_m_s"],
            fixed_faces=fixed_fit["interface_velocities_m_s"],
            halfwidth=halfwidth(fits[0]), fixed_halfwidth=halfwidth(fixed_fit),
            status=fits[0]["stationarity_status"],
        )
    np.savez_compressed(out / (path.stem + "-tracks.npz"), time=t, **series)
    return results


def moving_profile():
    """Translate analytic fronts across the box seam with fixed lattice sites."""
    time = np.arange(241) / 5
    height = np.full(len(time), 84.)
    z = np.broadcast_to((np.arange(960) + .5) / 960, (len(time), 960))
    left = .03 - .1 * time / height
    right = .47 + .2 * time / height
    center = (left + right) / 2
    distance = (right - left)[:, None] / 2 - abs(
        model._periodic_delta(z - center[:, None])
    )
    bonds = np.rint(6.5 + 4.5 * np.tanh(distance * 84 / 2)).astype(int)
    truth = np.column_stack((left, right))
    checks = {}
    for name in METHODS:
        edges = locate(z, bonds, name)
        count, drift, reason = track(z, bonds, height, edges)
        assert not reason and count == len(time), (name, reason)
        x = model.interface_displacements(edges, height, drift)
        fit = model.fit_interface_displacement(time, x, [0., 48.])
        error = model._periodic_delta(edges - truth) * height[:, None]
        checks[name] = dict(speed=fit["interface_velocities_m_s"],
                            offset_A=error.mean(axis=0).tolist(),
                            scatter_A=error.std(axis=0).tolist(),
                            status=fit["stationarity_status"])
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out.resolve()
    sources = json.loads((out / "sources.json").read_text())
    for path, expected in sources.items():
        assert digest(ROOT / path) == expected, path
    prior = ARCHIVE.parent / "lj-stationarity-refit-20261212/validation.json"
    reference = json.loads(prior.read_text())
    assert digest(Path(model.__file__)) == reference["sha256"]["analysis.py"]
    checks = moving_profile()
    results = {}
    paths = [out / f"{temp}K-{engine}.npz" for temp in (70, 79)
             for engine in ("canvas", "lammps")]
    for path, seed in zip(paths, np.random.SeedSequence(SEED).spawn(4)):
        rows = compare(out, path, seed)
        baseline = rows["original"]["fits"]
        archive = reference["records"][path.stem.replace("-", "/")]["windows"]
        assert len(archive) == len(baseline)
        for old, new in zip(archive, baseline):
            assert old["new"]["stationarity_status"] == new["stationarity_status"]
            for key in ("interface_velocities_m_s", "interface_velocity_ci_m_s",
                        "half_window_interface_velocities_m_s"):
                np.testing.assert_allclose(old["new"][key], new[key], atol=1e-8, rtol=0)
            np.testing.assert_allclose(halfwidth(old["new"]), halfwidth(new),
                                       atol=1e-8, rtol=0)
        print(path.stem, "baseline reproduced", flush=True)
        results[path.stem] = rows
    report = dict(seed=SEED, methods=METHODS, moving=checks, observed=results,
                  sha256=digest(Path(__file__)))
    (out / "positions.json").write_text(json.dumps(report, allow_nan=False,
                                                  indent=2) + "\n")
    with (out / "positions.csv").open("w", newline="") as stream:
        keys = [k for k in results[paths[0].stem]["original"] if k != "fits"]
        writer = csv.DictWriter(stream, fieldnames=["source", "method", *keys])
        writer.writeheader()
        for key, rows in results.items():
            for name, row in rows.items():
                values = {k: row.get(k) for k in keys}
                writer.writerow(dict(source=key, method=name, **values))


if __name__ == "__main__":
    main()
