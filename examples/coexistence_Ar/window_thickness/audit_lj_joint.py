"""Offline group-level equivalence screens for independent synthetic replicas."""

import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.stats import t as student

from canvas.coexistence import analysis

from plan_lj_sampling import digest, save
from sample_lj_joint import GROUPS, SCALES, SIZE, SIZES, features

METHODS = ("individual", "joint", "guarded", "maximum")


def screen(values, widths):
    """Apply both CANVAS margins to each face, including full-slope uncertainty."""
    speed = abs(values[..., 0, :])
    lo = np.maximum(1., .25 * np.maximum(speed - widths[..., 0, :], 0))
    hi = np.maximum(1., .25 * (speed + widths[..., 0, :]))
    eps = 1e-12 * np.maximum(1., speed)
    change = abs(values[..., 1:, :])
    half = widths[..., 1:, :]
    steady = (change + half <= (lo + eps)[..., None, :]).all(axis=(-1, -2))
    transient = (change - half > (hi + eps)[..., None, :]).any(axis=(-1, -2))
    return steady, transient, lo + eps


@lru_cache(maxsize=2)
def critical(family):
    """One t interval for the baseline direction, nine for joint inference."""
    return student.ppf(1 - .025 / family, np.maximum(2, np.arange(SIZE + 1) - 1))


def aggregate(values, mask, family):
    """Compute unweighted means and t intervals with one row per preparation."""
    n = mask.sum(axis=1)
    weights = mask[:, :, None, None] / np.maximum(n, 1)[:, None, None, None]
    avg = (weights * values).sum(axis=1)
    deviations = values - avg[:, None]
    rms = np.sqrt((weights * deviations**2).sum(axis=1))
    multiplier = critical(family)[n] / np.sqrt(np.maximum(n - 1, 1))
    radius = rms * multiplier[:, None, None]
    mean = avg[:, 0].mean(axis=1)
    noise = deviations[:, :, 0].mean(axis=2)
    half = np.sqrt((weights[:, :, 0, 0] * noise**2).sum(axis=1)) * multiplier
    sign = np.where(abs(mean) > half + 1e-12, np.sign(mean), 0)
    return n, avg, radius, rms, sign


def decisions(values, widths, valid):
    """Never turn an unresolved single fit into a steady individual velocity."""
    steady, transient, _ = screen(values, widths)
    eligible = valid & ~transient
    keep = valid & steady
    count, _, _, _, direction = aggregate(values, keep, 1)
    baseline = count >= 3
    n, avg, radius, rms, direction_joint = aggregate(values, eligible, 9)
    equivalent, changing, margin = screen(avg, radius)
    admitted = (n >= 3) & equivalent
    rejected = (n >= 3) & changing
    # RMS of the observed contrasts, not just their signed means.
    magnitude = np.hypot(rms[:, 1:], avg[:, 1:])
    agreement = ((magnitude <= margin[:, None, :]).all(axis=(1, 2))
                 & (rms[:, 0] <= margin).all(axis=1))
    point_ok = screen(values, np.zeros_like(values))[0]
    spread = abs(values[:, :, 0] - avg[:, None, 0])
    compatible = (spread <= margin[:, None, :]).all(axis=2)
    maximum = (~eligible | (point_ok & compatible)).all(axis=1)
    return (
        (baseline, np.zeros_like(baseline), keep, direction),
        (admitted, rejected, eligible, direction_joint),
        (admitted & agreement, rejected, eligible, direction_joint),
        (admitted & maximum, rejected, eligible, direction_joint),
    )


def scenarios(time):
    """Create signals with prescribed late-minus-early slopes on this exact grid."""
    u = time - time[0]
    early = u <= u[-1] / 2 + 1e-10
    curve = u * (u - u[-1])
    slopes = [np.polyfit(u[p], curve[p], 1)[0] for p in (early, ~early)]
    curve /= slopes[1] - slopes[0]
    ones = np.ones((SIZE, 2))
    alternating = np.where(np.arange(SIZE)[:, None] % 2, -1., 1.)
    minority = (np.arange(SIZE)[:, None] % 4 == 0)
    for name, speed, change in (
        ("growth", 25., 0.), ("melting", -25., 0.), ("zero", 0., 0.),
        ("ramp", 25., 30.), ("one_face", 25., [30., 0.]),
        ("opposed_faces", 25., [30., -30.]),
        ("opposed_replicas", 25., 30. * alternating),
        ("edge_inside", 25., 6.25 * .95),
        ("edge_outside", 25., 6.25 * 1.05),
        ("opposed_edge", 25., 6.25 * 1.05 * alternating),
        ("minority", 25., 30. * minority),
        ("minority_edge", 25., 6.25 * 1.05 * minority),
        ("single_edge", 25., 6.25 * 1.05 * (np.arange(SIZE)[:, None] == 0)),
        ("opposed_speeds", 25. * alternating, 0.),
    ):
        signal = (u[None, :, None] * (speed * ones)[:, None]
                  + curve[None, :, None] * (change * ones)[:, None]) / 100
        fits = []
        for mask in (np.ones(len(u), bool), early, ~early):
            design = np.column_stack((u[mask], np.ones(mask.sum())))
            fits.append(100 * (np.linalg.pinv(design)[0] @ signal[:, mask]))
        full, first, last = fits
        truth = np.stack((full, last - first, first - full, last - full), axis=1)
        np.testing.assert_allclose(full, speed * ones, atol=1e-10, rtol=0)
        np.testing.assert_allclose(last - first, change * ones, atol=1e-10, rtol=0)
        yield name, truth, signal


def verify_affine(t, samples, examples, signal, truth, scale, index):
    """Check optimized replay against direct production evaluation."""
    j = index % len(examples)
    fit = analysis.fit_interface_displacement(
        t, signal[j] + scale * examples[j], t[[0, -1]]
    )
    v = truth[j] + scale * samples[0, j, 0]
    w = scale * samples[0, j, 1]
    np.testing.assert_allclose(features(fit), [v, w], atol=1e-8, rtol=1e-10)
    steady, transient, _ = screen(v, w)
    status = "steady" if steady else "insufficient_data"
    if transient:
        status = "nonstationary"
    assert status == fit["stationarity_status"]
    if status == "insufficient_data":
        assert fit["stationarity_reason"] == "uncertainty_overlaps_tolerance"


def measure(name, truth, values, widths):
    """Distinguish retained contamination from valid recovery after exclusion."""
    _, bad, _ = screen(truth, np.zeros_like(truth))
    valid = np.ones(values.shape[:2], bool)
    _, transient, _ = screen(values, widths)
    expected = 0 if name == "zero" else (-1 if name == "melting" else 1)
    for method, result in zip(METHODS, decisions(values, widths, valid)):
        accepted, rejected, mask, direction = result
        contaminated = (bad & mask).any(axis=1)
        if name == "opposed_speeds":
            contaminated[:] = True
        wrong = accepted & contaminated
        good = accepted & ~contaminated
        resolved = accepted & (direction != 0)
        yield dict(
            method=method, groups=len(accepted), accepted=int(accepted.sum()),
            rejected=int(rejected.sum()), unresolved=int((~accepted & ~rejected).sum()),
            clean_accepted=int(good.sum()), false_accept=int(wrong.sum()),
            directed=int(resolved.sum()),
            wrong_sign=int((resolved & (direction != expected)).sum())
            if name in ("growth", "melting", "zero") else 0,
            unsafe_direction=int((resolved & contaminated).sum()),
            transient_total=int(bad.sum() * len(accepted)),
            transient_removed=int((bad & transient).sum()),
            steady_total=int((~bad).sum() * len(accepted)),
            steady_removed=int((~bad & transient).sum()),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out.resolve()
    replay = json.loads((out / "replay.json").read_text())
    assert replay["estimator"] == digest(Path(analysis.__file__))
    assert replay["sampler"] == digest(Path(__file__).with_name("sample_lj_joint.py"))
    rows, checks = [], 0
    paths = sorted(out.glob("*K-*-*.npz"))
    assert len(paths) == 14
    for index, path in enumerate(paths):
        source, block = path.stem.rsplit("-", 1)
        family = "AR" if block == "0" else "LJ"
        with np.load(path) as data:
            t, samples, examples = (data[k] for k in ("t", "samples", "examples"))
        assert samples.shape == (GROUPS, SIZE, 2, 4, 2)
        for j, (name, truth, signal) in enumerate(scenarios(t)):
            for k, scale in enumerate(SCALES):
                verify_affine(t, samples, examples, signal, truth, scale, index + j + k)
                checks += 1
                v = truth + scale * samples[:, :, 0]
                w = scale * samples[:, :, 1]
                for n in SIZES:
                    for metrics in measure(name, truth[:n], v[:, :n], w[:, :n]):
                        rows.append(dict(family=family, source=source, block=block,
                                         signal=name, scale=scale, replicas=n,
                                         **metrics))
        print(path.stem, checks, flush=True)
    save(out / "groups.csv", rows)
    grouped = {}
    for row in rows:
        if row["source"] == "70K-canvas" and row["block"] == "4":
            continue
        keys = ("family", "signal", "scale", "replicas", "method")
        key = tuple(row[k] for k in keys)
        total = grouped.setdefault(key, dict(zip(keys, key)))
        for field, value in row.items():
            if field not in (*keys, "block", "source"):
                total[field] = total.get(field, 0) + value
    save(out / "summary.csv", list(grouped.values()))


if __name__ == "__main__":
    main()
