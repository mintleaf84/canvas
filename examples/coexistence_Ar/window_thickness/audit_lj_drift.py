"""Compare four local solid-motion estimators on archived FCC LJ trajectories."""

import argparse
import json
from pathlib import Path
import platform

import numpy as np
import scipy

from canvas.coexistence import analysis as model

from extract_lj_order import ARCHIVE, ROOT, digest

SOURCE = ARCHIVE.parent / "lj-interface-noise-20261212"
METHODS = ("original", "taper", "huber", "phase")
PROFILES = ("original", "soft_fine_tanh")
GUARD = 2 / 48
CUTOFF = 4.8


def line(depth, step, weight):
    """Fit an intercept at zero depth and a linear normal strain."""
    w = weight / weight.sum()
    center = w @ depth
    slope = (w * (depth - center)) @ step / (w @ (depth - center)**2)
    return w @ step - slope * center, slope


def huber(depth, step):
    """Use a fixed MAD scale from the initial unweighted residuals."""
    a, b = line(depth, step, np.ones_like(step))
    residual = step - a - b * depth
    mad = np.median(abs(residual - np.median(residual)))
    cutoff = max(1e-12, 1.345 * mad / .67448975)
    for _ in range(80):
        w = cutoff / np.maximum(abs(residual), cutoff)
        a, b = line(depth, step, w)
        updated = step - a - b * depth
        if np.max(abs(updated - residual)) < 1e-10:
            return a
        residual = updated
    return np.nan


def phase_shift(z, depth, step, period, split):
    """Track the complex density mode in two bands of the same material."""
    shifts, centers = [], []
    for use in (depth < split, depth >= split):
        if use.sum() < 4:
            return np.nan
        displacement = step[use]
        initial = np.exp(2j * np.pi * z[use] / period)
        old = initial.mean()
        new = (initial * np.exp(2j * np.pi * displacement / period)).mean()
        if min(abs(old), abs(new)) < .2:
            return np.nan
        shift = np.angle(new * old.conjugate()) * period / (2 * np.pi)
        shift += period * np.rint((np.median(displacement) - shift) / period)
        shifts.append(shift)
        centers.append(depth[use].mean())
    span = centers[1] - centers[0]
    if span < 1 / 48:
        return np.nan
    return shifts[0] - centers[0] * (shifts[1] - shifts[0]) / span


def pair_steps(z, edges, solid, heights, spacing):
    """Return fractional lattice steps for each method and face."""
    keep = solid[0] & solid[1]
    baseline, counts, reason = model._local_lattice_steps(
        z[0], z[1], edges[0], edges[1], keep, heights, CUTOFF, 48
    )
    result = np.full((len(METHODS), 2), np.nan)
    if reason:
        return result
    result[0] = baseline
    width = (edges[:, 1] - edges[:, 0]) % 1
    limit = np.minimum(width / 2, GUARD + 2 * CUTOFF / heights)
    period = spacing / heights.mean()
    for side, sign in enumerate((1, -1)):
        depth = (sign * (z - edges[:, side, None])) % 1
        inside = (depth > GUARD) & (depth <= limit[:, None])
        use = keep & inside.all(axis=0)
        assert use.sum() == counts[side]
        depths = depth[:, use]
        mid = depths.mean(axis=0)
        shift = z[1, use] - z[0, use]
        step = model._periodic_delta(shift[0]) + model._periodic_delta(
            shift - shift[0]
        )
        # Support is continuous at either boundary of either frame.
        margin = np.minimum(depths - GUARD, limit[:, None] - depths).min(axis=0)
        weight = np.sin(.5 * np.pi * np.clip(48 * margin, 0, 1))**2
        if (weight.sum()**2 >= 4 * (weight @ weight)
                and np.ptp(mid[weight > 0]) >= 1 / 48):
            result[1, side] = line(mid, step, weight)[0]
        result[2, side] = huber(mid, step)
        result[3, side] = phase_shift(
            sign * depths[0], mid, step, period, (GUARD + limit.mean()) / 2
        )
        relative = model._periodic_delta(np.diff(edges[:, side])[0] - result[:, side])
        result[np.isclose(abs(relative), .5, rtol=0, atol=1e-12), side] = np.nan
    return model._periodic_delta(result)


def controls():
    """Impose affine motion at two faces and independently impose conversion."""
    height, spacing = 84., 2.8
    heights = np.full(2, height)
    sign = np.array([1., -1.])
    edge0 = np.array([.0005, .49])
    rows = {}
    for name, lattice, gradient, conversion in (
        ("translation", [.13, .13], [0, 0], [0, 0]),
        ("strain", [-.12, .18], [.01, -.015], [0, 0]),
        ("growth", [-.12, .18], [.01, -.015], [.02, .04]),
        ("outlier", [-.12, .18], [.01, -.015], [.02, .04]),
    ):
        edges = np.stack((edge0, (edge0 + (lattice - sign * conversion) / height) % 1))
        # Choose symmetric layer depths about the exact material midpoint.
        mid = np.repeat([4.2, 7., 9.8, 12.6], 16)
        delta = np.array(lattice)[:, None] + np.outer(gradient, mid)
        change = sign[:, None] * (delta - np.array(lattice)[:, None])
        depth0 = mid - .5 * (change + np.array(conversion)[:, None])
        old = edge0[:, None] + sign[:, None] * depth0 / height
        if name == "outlier":
            delta[:, 0] += .9 * sign
        z = np.stack((old.ravel(), (old + delta / height).ravel())) % 1
        solid = np.ones_like(z, dtype=bool)
        steps = pair_steps(z, edges, solid, heights, spacing)
        errors = (steps * height - lattice) * sign * 500
        if name != "outlier":
            np.testing.assert_allclose(errors, 0, atol=1e-7, rtol=0)
        rows[name] = dict(expected_m_s=(np.array(conversion) * 500).tolist(),
                          error_m_s=errors.tolist())
        solid[:, :len(mid)] = False
        assert np.isnan(pair_steps(z, edges, solid, heights, spacing)).all()
    # Uniform phases within each band provide no resolvable density mode.
    depth = np.repeat([.08, .13], 8)
    z = np.tile(np.arange(8) / 8, 2)
    assert np.isnan(phase_shift(z, depth, np.zeros_like(z), 1., .1))
    return rows


def fit_windows(time, displacement, windows):
    """Check production full-window slopes against independent least squares."""
    fits = []
    for lo, hi in windows:
        fit = model.fit_interface_displacement(time, displacement, [lo, hi])
        if fit["raw_velocity_m_s"] is not None:
            use = (time >= lo - 1e-10) & (time <= hi + 1e-10)
            design = np.column_stack((time[use], np.ones(use.sum())))
            slopes = np.linalg.lstsq(design, displacement[use], rcond=None)[0][0]
            np.testing.assert_allclose(slopes * 100, fit["interface_velocities_m_s"],
                                       atol=1e-9, rtol=0)
        assert (fit["velocity_m_s"] is not None) == (
            fit["stationarity_status"] == "steady"
        )
        fits.append(fit)
    return fits


def replay(key, reference, out, hashes):
    """Replay fixed spatial tracks and never bridge an unresolved reference."""
    state = ARCHIVE / key.split("-")[0] / "initial.json"
    data = SOURCE / f"{key}.npz"
    tracks = SOURCE / f"{key}-tracks.npz"
    for path in (state, data, tracks):
        hashes[str(path.relative_to(ROOT))] = digest(path)
    spacing = json.loads(state.read_text())["lattice"][0][0] / 8
    with np.load(data) as saved:
        t, z, h, bonds = (saved[k] for k in ("time", "z", "height", "bonds"))
    solid = bonds >= 7
    results, series = {}, dict(time_ps=t)
    with np.load(tracks) as saved:
        np.testing.assert_array_equal(t, saved["time"])
        for profile in PROFILES:
            edges = saved[profile + "_edges"]
            prior = reference[profile]["fits"]
            windows = [r["sampled_window_ps"] for r in prior]
            pairs = [slice(i, i + 2) for i in range(len(t) - 1)]
            drifts = np.stack([
                pair_steps(z[p], edges[p], solid[p], h[p], spacing) for p in pairs
            ])
            results[profile] = {}
            for index, name in enumerate(METHODS):
                drift = drifts[:, index]
                bad = np.flatnonzero(~np.isfinite(drift).all(axis=1))
                count = int(bad[0] + 1) if len(bad) else len(t)
                x = model.interface_displacements(
                    edges[:count], h[:count], drift[:count - 1]
                )
                fits = fit_windows(t[:count], x, windows)
                if name == "original":
                    np.testing.assert_allclose(x, saved[profile + "_x"], atol=1e-9,
                                               rtol=0)
                    for old, new in zip(prior, fits):
                        assert old["stationarity_status"] == new["stationarity_status"]
                        for field in ("interface_velocity_ci_m_s",
                                      "interface_velocities_m_s"):
                            np.testing.assert_allclose(old[field], new[field],
                                                       atol=1e-8, rtol=0)
                        for k, ci in old["stationarity_contrast_ci_m_s"].items():
                            np.testing.assert_allclose(
                                ci, new["stationarity_contrast_ci_m_s"][k],
                                atol=1e-8, rtol=0,
                            )
                tag = profile + "_" + name
                series[tag + "_drift_A"] = drift[:count - 1] * (
                    .5 * (h[1:count] + h[:count - 1])[:, None]
                )
                series[tag + "_x_A"] = x
                results[profile][name] = dict(
                    first_loss_ps=float(t[count]) if len(bad) else None,
                    frames=count, fits=fits,
                )
            print(key, profile, "verified", flush=True)
    np.savez_compressed(out / f"{key}-drifts.npz", **series)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    hashes = json.loads((SOURCE / "sources.json").read_text())
    assert Path(model.__file__).resolve() == ROOT / "src/coexistence/analysis.py"
    assert model.DEFAULT_STEADY_VELOCITY_TOLERANCE_M_S == 1.
    assert model.DEFAULT_STEADY_VELOCITY_RELATIVE_TOLERANCE == .25
    for path in (Path(__file__).resolve(), SOURCE / "positions.json"):
        hashes[str(path.relative_to(ROOT))] = digest(path)
    assert all(digest(ROOT / k) == v for k, v in hashes.items())
    checks = controls()
    print("Analytic checks passed", flush=True)
    archived = json.loads((SOURCE / "positions.json").read_text())["observed"]
    results = {k: replay(k, row, out, hashes) for k, row in archived.items()}
    assert all(digest(ROOT / k) == v for k, v in hashes.items())
    report = dict(methods=METHODS, controls=checks, records=results, sha256=hashes,
                  python=platform.python_version(), numpy=np.__version__,
                  scipy=scipy.__version__)
    (out / "drift.json").write_text(json.dumps(report, indent=2,
                                              allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
