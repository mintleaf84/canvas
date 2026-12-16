"""Track two periodic solid-liquid interfaces in the solid reference frame."""

from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import ndtr, ndtri, stdtrit
from scipy.stats import qmc, t as student_t

from canvas.coexistence.schema import (
    DEFAULT_STEADY_VELOCITY_RELATIVE_TOLERANCE,
    DEFAULT_STEADY_VELOCITY_TOLERANCE_M_S,
    validate_steady_velocity_tolerances,
)
from canvas.md.ordering import compute_crystallinity


def _periodic_delta(value):
    return value - np.rint(value)


def interface_displacements(edges, heights, solid_drift):
    """Integrate outward displacement in Å in the local solid reference frame.

    Drift is the fractional lattice displacement along +c at each face, with
    shape (steps, 2). A vector of length steps denotes common rigid translation.
    """
    edges = np.asarray(edges, dtype=float)
    heights = np.asarray(heights, dtype=float)
    drift = np.asarray(solid_drift, dtype=float)
    if edges.ndim != 2 or edges.shape[1] != 2 or heights.shape != (len(edges),):
        raise ValueError("Provide two edges and one box height per frame.")
    nsteps = len(edges) - 1
    if drift.shape == (nsteps,):
        drift = drift[:, None]
    if drift.shape not in ((nsteps, 1), (nsteps, 2)):
        raise ValueError("Expected one shared or two local shifts per frame pair.")
    steps = _periodic_delta(np.diff(edges, axis=0) - drift)
    steps *= ((heights[1:] + heights[:-1]) / 2)[:, None]
    return np.vstack((np.zeros(2), np.cumsum(steps * [-1, 1], axis=0)))


def _crossings(s, solid, bins, level):
    indices = np.floor(s * bins).astype(int) % bins
    counts = np.bincount(indices, minlength=bins)
    ordered = np.bincount(indices, solid, minlength=bins)
    denominator = gaussian_filter1d(counts.astype(float), 1., mode="wrap")
    if np.any(denominator <= 0):
        return None, []
    profile = gaussian_filter1d(ordered, 1., mode="wrap") / denominator
    above = profile >= level
    starts = np.flatnonzero(~above & np.roll(above, -1))
    ends = np.flatnonzero(above & ~np.roll(above, -1))
    if len(starts) != 1 or len(ends) != 1:
        return None, profile.tolist()
    left = np.array([starts[0], ends[0]])
    edges = (left + .5 + (level - profile[left])
             / (profile[(left + 1) % bins] - profile[left])) / bins
    thickness = (edges[1] - edges[0]) % 1
    if min(thickness, 1 - thickness) <= 4 / bins:
        return None, profile.tolist()
    return edges % 1, profile.tolist()


def _local_lattice_steps(old_s, new_s, old_edges, new_edges, persistent, heights,
                         cutoff, bins):
    """Extrapolate each solid-side material displacement to its moving face.

    Depth is measured inward from the corresponding edge at both times. Keep
    persistent atoms beyond the two-bin interface layer, within two further
    neighbour cutoffs and on the same half of the solid at both times. The
    fit needs four atoms spanning at least one profile bin. Its intercept
    removes local translation and linear normal strain. Midpoint depth treats
    the two frames symmetrically.
    """
    guard = 2.0 / bins
    old_width = (old_edges[1] - old_edges[0]) % 1
    new_width = (new_edges[1] - new_edges[0]) % 1
    old_limit = min(old_width / 2, guard + 2 * cutoff / heights[0])
    new_limit = min(new_width / 2, guard + 2 * cutoff / heights[1])
    steps, counts = [], []
    for side, name in enumerate(("left", "right")):
        inward = 1 if side == 0 else -1
        old_depth = (inward * (old_s - old_edges[side])) % 1
        new_depth = (inward * (new_s - new_edges[side])) % 1
        use = (persistent & (old_depth > guard) & (old_depth <= old_limit)
               & (new_depth > guard) & (new_depth <= new_limit))
        depth = (old_depth[use] + new_depth[use]) / 2
        if depth.size < 4:
            reason = f"{depth.size} persistent atoms (need at least 4)"
            return None, None, f"{name} solid lattice reference unresolved: {reason}"
        span_bins = np.ptp(depth) * bins
        if span_bins < 1.0:
            reason = f"depth spans {span_bins:.3f} bins (need at least 1)"
            return None, None, f"{name} solid lattice reference unresolved: {reason}"

        shift = new_s[use] - old_s[use]
        relative = _periodic_delta(shift - shift[0])
        if np.ptp(relative) >= 0.5:
            return None, None, f"{name} solid lattice displacement is ambiguous"
        centered = depth - depth.mean()
        gradient = (centered @ (relative - relative.mean())) / (centered @ centered)
        drift = _periodic_delta(shift[0] + relative.mean() - gradient * depth.mean())
        edge_step = _periodic_delta(new_edges[side] - old_edges[side] - drift)
        if np.isclose(abs(edge_step), 0.5, rtol=0, atol=1e-12):
            return None, None, f"{name} periodic interface displacement is ambiguous"
        steps.append(float(drift))
        counts.append(int(depth.size))
    return steps, counts, None


def measure_velocity(
    times_fs, coords, cells, cutoff, fit_window_ps, bins, level, *,
    steady_velocity_tolerance_m_s=DEFAULT_STEADY_VELOCITY_TOLERANCE_M_S,
    steady_velocity_relative_tolerance=DEFAULT_STEADY_VELOCITY_RELATIVE_TOLERANCE,
):
    """Track two interfaces and fit outward velocities in m/s for one replica."""
    labels = compute_crystallinity(coords, cells, cutoff)["solid_like"]
    cells = np.broadcast_to(cells, (len(labels), 3, 3))
    normals = cells[:, 2] / np.linalg.norm(cells[:, 2], axis=1)[:, None]
    heights = np.linalg.norm(cells[:, 2], axis=1)
    fractional = np.einsum("tij,tj->ti", coords, normals) / heights[:, None] % 1
    edges = []
    drift = []
    reference_counts = []
    profiles = []
    stop_reason = None

    for i, (s, solid) in enumerate(zip(fractional, labels)):
        edge, profile = _crossings(s, solid, bins, level)
        profiles.append(profile)
        if edge is None:
            stop_reason = "two separated interfaces not resolved"
            break
        if i:
            steps, counts, stop_reason = _local_lattice_steps(
                fractional[i - 1], s, edges[-1], edge, labels[i - 1] & solid,
                heights[i - 1:i + 1], cutoff, bins,
            )
            if stop_reason:
                break
            drift.append(steps)
            reference_counts.append(counts)
        edges.append(edge)

    count = len(edges)
    times = np.asarray(times_fs) / 1000
    result = {
        "time_ps": times.tolist(), "valid_frames": count,
        "solid_fraction": labels.mean(axis=1).tolist(),
        "profile": profiles, "interface_fractional": np.asarray(edges).tolist(),
        "lattice_step_fractional": drift, "lattice_reference_atoms": reference_counts,
        "stop_reason": stop_reason, "fit_window_ps": list(fit_window_ps),
        "velocity_m_s": None, "raw_velocity_m_s": None,
        "stationarity_status": "insufficient_data",
        "stationarity_reason": "interface_tracking_incomplete",
    }
    if count < 2:
        return result
    displacements = interface_displacements(
        np.asarray(edges), heights[:count], np.asarray(drift),
    )
    result["displacement_angstrom"] = displacements.tolist()
    fit = fit_interface_displacement(
        times[:count], displacements, fit_window_ps,
        steady_velocity_tolerance_m_s=steady_velocity_tolerance_m_s,
        steady_velocity_relative_tolerance=steady_velocity_relative_tolerance,
    )
    return {**result, **fit}


def _slopes_m_s(time_ps, displacement_angstrom):
    """Return both ordinary least squares slopes, converting Å/ps to m/s."""
    elapsed = time_ps - time_ps[0]
    centered = elapsed - elapsed.mean()
    distance = displacement_angstrom - displacement_angstrom[0]
    return 100 * (centered @ distance) / (centered @ centered)


def _slope_weights(time):
    """Return the coefficients of successive Å increments in an OLS slope (m/s).

    With centered times x in ps, the weight of increment j is
    -100 * sum(x[:j+1]) / sum(x**2).
    """
    centered = time - time[0]
    centered -= centered.mean()
    return -100 * np.cumsum(centered)[:-1] / (centered @ centered)


@lru_cache(maxsize=128)
def _simultaneous_critical_value(df):
    """Bonferroni critical value for four two-sided intervals on two faces."""
    return student_t.ppf(1 - .05 / (2 * 8), df)


@lru_cache(maxsize=16)
def _joint_normal_draws(steps, split):
    """Integrate the Gaussian contrast law on a regular grid reproducibly."""
    time = np.arange(steps + 1, dtype=float)
    full = _slope_weights(time)
    first = np.zeros_like(full)
    last = np.zeros_like(full)
    first[:split - 1] = _slope_weights(time[:split])
    last[split:] = _slope_weights(time[split:])
    weights = np.stack((full, last - first, first - full, last - full))
    norms = np.linalg.norm(weights, axis=1)
    normalized = weights / norms[:, None]
    # The contrasts are linearly dependent. Use a symmetric PSD square root.
    values, vectors = np.linalg.eigh(normalized @ normalized.T)
    root = (vectors * np.sqrt(np.maximum(values, 0))) @ vectors.T
    uniform = qmc.Sobol(8, scramble=True, seed=7391).random_base2(12)
    draws = ndtri(uniform).reshape(-1, 2, 4) @ root
    return norms, draws[:, 0], draws[:, 1]


def _tapered_covariance(parts, block):
    """Estimate paired long-run step covariance from overlapping sine tapers.

    Fit a linear trend to increments within each half, retaining acceleration
    and any midpoint jump in the measured slopes. Prewhiten persistent steps
    before blocking and restore their zero-frequency gain afterwards.
    """
    residuals = []
    numerator = np.zeros(2)
    denominator = np.zeros(2)
    count = sum(map(len, parts))
    for increments in parts:
        index = np.arange(len(increments), dtype=float)
        index -= index.mean()
        trend = (index @ increments) / (index @ index)
        residual = increments - increments.mean(axis=0) - index[:, None] * trend
        residuals.append((residual, index))
        numerator += (residual[1:] * residual[:-1]).sum(axis=0)
        denominator += (residual[:-1] ** 2).sum(axis=0)

    rho = np.divide(numerator, denominator, out=np.zeros(2), where=denominator > 0)
    # Only prewhiten detectable persistence. Approximate the downward lag-one
    # bias from fitting two intercepts and two slopes in the two halves.
    rho = np.where(rho > 2 / np.sqrt(count), rho + (4 + 6 * rho) / count, 0)
    rho = np.minimum(rho, 1 - 1 / count)
    taper = np.sin(np.pi * np.arange(1, block + 1) / (block + 1))
    taper /= np.linalg.norm(taper)
    covariance = np.zeros((2, 2))
    normalization = 0.
    for residual, index in residuals:
        residual[1:] -= rho * residual[:-1]
        residual[0] *= np.sqrt(1 - rho**2)
        sums = np.column_stack([np.convolve(x, taper, 'valid') for x in residual.T])
        covariance += sums.T @ sums
        # Squared taper norm after projecting out the intercept and trend.
        centers = (index[block - 1:] + index[:len(sums)]) / 2
        normalization += len(sums) - taper.sum()**2 * (
            len(sums) / len(index) + (centers @ centers) / (index @ index)
        )
    return covariance / normalization / np.outer(1 - rho, 1 - rho), rho


def _velocity_uncertainties(time, distance, early, halves):
    """Return approximate simultaneous 95% half-widths on both interfaces.

    Regular grids use a stationary long-run increment covariance and a
    Gaussian copula with Student margins. Short or irregular windows retain
    the elapsed-time Bartlett estimator.
    """
    split = int(early.sum())
    shorter = min(split, len(time) - split) - 1
    spacing = np.diff(time)
    dt = (time[-1] - time[0]) / len(spacing)
    if shorter < 16 or not np.allclose(spacing, dt, rtol=1e-9, atol=0):
        return _bartlett_uncertainties(time, distance, early, halves)

    parts = (np.diff(distance[:split], axis=0), np.diff(distance[split:], axis=0))
    count = len(time) - 2
    block = min(round(np.sqrt(2 * count)), shorter // 3)
    covariance, rho = _tapered_covariance(parts, block)
    sigma = np.sqrt(np.diag(covariance))
    scale = sigma.prod()
    correlation = min(1., abs(covariance[0, 1]) / scale) if scale else 0.
    norms, left, independent = _joint_normal_draws(len(spacing), split)
    right = correlation * left + np.sqrt(1 - correlation**2) * independent
    maxima = np.maximum(np.abs(left), np.abs(right)).max(axis=1)
    rank = int(np.ceil(.95 * len(maxima))) - 1
    quantile = np.partition(maxima, rank)[rank]
    # Approximate effective sample size for overlapping blocks. Charge the
    # longer AR correlation time to both faces when estimating persistence.
    persistence = (1 + rho.max()) / (1 - rho.max()) if rho.any() else 0.
    df = max(1, int(count / (2 * block / 3 + persistence)))
    critical = stdtrit(df, ndtr(quantile))
    return critical * norms[:, None] * sigma / dt, float(block * dt), df


def _bartlett_uncertainties(time, distance, early, halves):
    """Estimate joint-contrast half-widths from correlated displacement steps.

    A freely fitted intercept on each half leaves a mid-window jump in the
    measured contrasts. Bartlett weights use elapsed time, including for
    irregular sampling. The lag-zero estimate is a floor on the variance.
    The bandwidth spans sqrt(m) typical steps, capped at one third of the
    shorter temporal span. Here m is the smaller half-window step count.
    The effective degrees of freedom reflect the number of such blocks
    that fit into the shorter span. Both are finite-sample approximations.
    """
    n = int(early.sum())
    weights = np.zeros((len(time) - 1, 3))
    weights[:, 0] = _slope_weights(time)
    weights[:n - 1, 1] = _slope_weights(time[:n])
    weights[n:, 2] = _slope_weights(time[n:])
    full, first, last = weights.T
    contrasts = np.column_stack((full, last - first, first - full, last - full))

    residual = np.empty_like(distance)
    for mask, slope in zip((early, ~early), halves):
        elapsed = time[mask] - time[mask][0]
        offsets = distance[mask] - distance[mask][0] - elapsed[:, None] * slope / 100
        residual[mask] = offsets - offsets.mean(axis=0)
    scores = contrasts[:, :, None] * np.diff(residual, axis=0)[:, None, :]

    short_steps = min(n, len(time) - n) - 1
    short_span = min(time[n - 1] - time[0], time[-1] - time[n])
    bandwidth = min(np.sqrt(short_steps) * np.median(np.diff(time)), short_span / 3)
    df = max(1, min(short_steps - 1, int(round(short_span / bandwidth, 10)) - 1))
    middle = time[:-1] - time[0] + np.diff(time) / 2
    lag = (middle - middle[0]) / bandwidth
    start = np.searchsorted(lag, lag - 1)
    # Prefix sums evaluate the triangular kernel over all earlier steps in O(n).
    prefix = np.concatenate((np.zeros_like(scores[:1]), np.cumsum(scores, axis=0)))
    weighted = np.concatenate((np.zeros_like(scores[:1]),
                               np.cumsum(scores * lag[:, None, None], axis=0)))
    earlier = ((1 - lag)[:, None, None] * (prefix[:-1] - prefix[start])
               + weighted[:-1] - weighted[start])
    diagonal = np.sum(scores**2, axis=0)
    variance = np.maximum(diagonal, diagonal + 2 * np.sum(scores * earlier, axis=0))
    half_width = _simultaneous_critical_value(df) * np.sqrt(
        variance * short_steps / (short_steps - 1)
    )
    return half_width, float(bandwidth), df


def fit_interface_displacement(
    time_ps, displacement_angstrom, fit_window_ps, *,
    steady_velocity_tolerance_m_s=DEFAULT_STEADY_VELOCITY_TOLERANCE_M_S,
    steady_velocity_relative_tolerance=DEFAULT_STEADY_VELOCITY_RELATIVE_TOLERANCE,
):
    """Fit the full window and screen its velocity for melting inference.

    Compare full-, early- and late-window slopes separately on both faces.
    A contrast interval inside the tolerance supports equivalent velocities.
    An interval entirely beyond the tolerance supports a transient. Overlap
    is inconclusive. Raw slopes are retained for measurable windows.
    """
    validate_steady_velocity_tolerances(
        steady_velocity_tolerance_m_s, steady_velocity_relative_tolerance
    )
    valid_time = np.asarray(time_ps, dtype=float)
    displacements = np.asarray(displacement_angstrom, dtype=float)
    result = {
        "velocity_m_s": None, "raw_velocity_m_s": None,
        "stationarity_status": "insufficient_data",
        "stationarity_reason": "incomplete_fit_window",
    }
    if not valid_time.size:
        return result
    if (valid_time.ndim != 1 or displacements.shape != (len(valid_time), 2)
            or not np.all(np.isfinite(valid_time)) or np.any(np.diff(valid_time) <= 0)):
        raise ValueError("Expected increasing times and two displacements per frame.")
    start, end = fit_window_ps
    fit = (valid_time >= start - 1e-10) & (valid_time <= end + 1e-10)
    if (np.count_nonzero(fit) < 6 or valid_time[-1] < end - 1e-10
            or valid_time[0] > start + 1e-10):
        return result
    fit_time = valid_time[fit]
    fit_displacement = displacements[fit]
    if not np.all(np.isfinite(fit_displacement)):
        result["stationarity_reason"] = "nonfinite_displacement"
        return result
    slopes = _slopes_m_s(fit_time, fit_displacement)
    result.update(
        sampled_window_ps=fit_time[[0, -1]].tolist(),
        interface_velocities_m_s=slopes.tolist(),
        raw_velocity_m_s=float(slopes.mean()),
    )
    early = fit_time <= (start + end) / 2 + 1e-10
    samples = [int(early.sum()), int((~early).sum())]
    result["half_window_samples"] = samples
    if min(samples) < 3:
        result["stationarity_reason"] = "too_few_samples_in_half"
        return result
    if np.diff(np.r_[start, fit_time, end]).max() > (end - start) / 4 + 1e-10:
        result["stationarity_reason"] = "gap_in_fit_window"
        return result
    halves = np.array([_slopes_m_s(fit_time[part], fit_displacement[part])
                       for part in (early, ~early)])
    spread = np.ptp(np.vstack((slopes, halves)), axis=0)
    tolerance = np.maximum(steady_velocity_tolerance_m_s,
                           steady_velocity_relative_tolerance * np.abs(slopes))
    change = np.array([halves[1] - halves[0], halves[0] - slopes, halves[1] - slopes])
    width, bandwidth, df = _velocity_uncertainties(fit_time, fit_displacement,
                                                    early, halves)
    # Bound the relative margin with the full-slope interval on the same face.
    min_abs = np.maximum(0, np.abs(slopes) - width[0])
    lower_margin = np.maximum(steady_velocity_tolerance_m_s,
                              steady_velocity_relative_tolerance * min_abs)
    upper_margin = np.maximum(steady_velocity_tolerance_m_s,
                              steady_velocity_relative_tolerance
                              * (np.abs(slopes) + width[0]))
    epsilon = 1e-12 * np.maximum(1., np.abs(slopes))
    steady = np.all(np.abs(change) + width[1:] <= lower_margin + epsilon, axis=0)
    transient = np.any(np.abs(change) - width[1:] > upper_margin + epsilon, axis=0)
    faces = np.where(transient, "nonstationary", np.where(steady, "steady",
                                                         "insufficient_data"))
    if transient.any():
        status, reason = "nonstationary", "contrast_beyond_tolerance"
    elif steady.all():
        status, reason = "steady", "all_contrasts_within_tolerance"
    else:
        status, reason = "insufficient_data", "uncertainty_overlaps_tolerance"
    result.update(
        half_window_velocity_m_s=halves.mean(axis=1).tolist(),
        half_window_interface_velocities_m_s=halves.tolist(),
        stationarity_spread_m_s=spread.tolist(),
        stationarity_tolerance_m_s=tolerance.tolist(),
        interface_velocity_ci_m_s=np.stack((slopes - width[0], slopes + width[0]),
                                           axis=-1).tolist(),
        stationarity_contrast_ci_m_s={
            name: np.stack((value - w, value + w), axis=-1).tolist()
            for name, value, w in zip(("late_minus_early", "early_minus_full",
                                       "late_minus_full"), change, width[1:])
        },
        stationarity_tolerance_bounds_m_s=np.column_stack(
            (lower_margin, upper_margin)).tolist(),
        stationarity_bandwidth_ps=bandwidth, stationarity_df=df,
        stationarity_confidence=0.95, stationarity_by_interface=faces.tolist(),
        nonstationary_interfaces=[side for side, bad in zip(("left", "right"),
                                                           transient) if bad],
        stationarity_status=status, stationarity_reason=reason,
        velocity_m_s=result["raw_velocity_m_s"] if status == "steady" else None,
    )
    return result


def melting_bracket(estimates):
    """Bracket pre-screened independent replica speeds; None denotes rejection."""
    rows = []
    accepted = {}
    for temperature, entries in sorted(estimates.items()):
        samples = [v for v in entries if v is not None and np.isfinite(v)]
        accepted[temperature] = samples
        n = len(samples)
        mean = float(np.mean(samples)) if n else None
        interval = None
        if n >= 3:
            half = student_t.ppf(.975, n - 1) * np.std(samples, ddof=1) / np.sqrt(n)
            interval = [float(mean - half), float(mean + half)]
        sign = 0 if interval is None else int(interval[0] > 0) - int(interval[1] < 0)
        rows.append(dict(temperature_k=temperature, replicas=n, velocity_m_s=mean,
                         interval_95_m_s=interval, sign=sign))
    result = dict(temperatures=rows, bracket_k=None, melting_temperature_k=None,
                  melting_status="unresolved")
    growing = [row for row in rows if row["sign"] == 1]
    melting = [row for row in rows if row["sign"] == -1]
    if not growing or not melting:
        return result
    cold = growing[-1]
    hot = melting[0]
    lo, hi = cold["temperature_k"], hot["temperature_k"]
    if lo >= hi:
        result["melting_status"] = "inconsistent_growth_signs"
        return result
    vg, vm = cold["velocity_m_s"], hot["velocity_m_s"]
    rng = np.random.default_rng(0)
    cold_samples = np.asarray(accepted[lo])
    hot_samples = np.asarray(accepted[hi])
    cold_means = rng.choice(cold_samples, (4096, len(cold_samples))).mean(axis=1)
    hot_means = rng.choice(hot_samples, (4096, len(hot_samples))).mean(axis=1)
    valid = (cold_means > 0) & (hot_means < 0)
    roots = lo + (hi - lo) * cold_means[valid] / (cold_means[valid] - hot_means[valid])
    result.update(
        bracket_k=[lo, hi], melting_status="bracketed",
        melting_temperature_k=lo + (hi - lo) * vg / (vg - vm),
        melting_temperature_bootstrap_95_k=np.quantile(roots, [.025, .975]).tolist(),
        bootstrap_bracket_fraction=float(valid.mean()),
        kinetic_coefficient_m_s_k=(vg - vm) / (hi - lo),
    )
    return result


def next_temperature(summary, width, preparation):
    """Bisect the widest unsampled gap or extend a one-sided sign grid."""
    rows = summary["temperatures"]
    grid = [row["temperature_k"] for row in rows]
    if summary["bracket_k"]:
        lo, hi = summary["bracket_k"]
        if hi - lo <= width:
            return None
        inside = [t for t in grid if lo <= t <= hi]
        a, b = max(zip(inside, inside[1:]), key=lambda pair: pair[1] - pair[0])
        value = (a + b) / 2
    elif len(grid) >= 2 and all(row["sign"] == 1 for row in rows):
        value = min(2 * grid[-1] - grid[-2], (grid[-1] + preparation) / 2)
    elif len(grid) >= 2 and all(row["sign"] == -1 for row in rows):
        value = max(2 * grid[0] - grid[1], grid[0] / 2)
    else:
        return None
    return value if value not in grid and 0 < value < preparation else None


def screen_plateaus(branches, *, width_k, pressure_tolerance_gpa,
                    span_mev_atom, target_pressure_gpa=0.0):
    """Screen independent NPH preparations using two final temperature blocks."""
    limits = [width_k, pressure_tolerance_gpa, span_mev_atom]
    if not np.isfinite(target_pressure_gpa):
        raise ValueError("Require finite target pressure.")
    if not all(np.isfinite(v) and v > 0 for v in limits):
        raise ValueError("Require positive finite plateau tolerances.")
    temperatures = []
    failures = []
    identities = set()
    for row in branches:
        blocks = np.asarray(row["blocks_K"], float)
        pressure = np.asarray(row["tail_P_GPa"], float)
        fraction = np.asarray(row["blocks_solid"], float)
        if (blocks.shape != (2,) or fraction.shape != (2,) or pressure.shape != (3,)
                or not np.isfinite(np.r_[blocks, pressure, fraction]).all()
                or min(blocks) <= 0 or not np.isfinite(row["span_meV_atom"])
                or row["span_meV_atom"] < 0):
            raise ValueError("Invalid NPH window summary.")
        identity = row["preparation_id"]
        if not identity or identity in identities:
            failures.append("shared_preparation")
        identities.add(identity)
        if (row["first_loss_ps"] is not None or row["frames"] < 2
                or row["resolved"] != row["frames"]
                or not np.all((fraction > 0) & (fraction < 1))):
            failures.append("interface_loss")
        if np.max(abs(pressure-target_pressure_gpa)) > pressure_tolerance_gpa:
            failures.append("residual_pressure")
        if row["span_meV_atom"] > span_mev_atom:
            failures.append("enthalpy_span")
        if abs(blocks[1]-blocks[0]) > width_k:
            failures.append("temperature_drift")
        temperatures.append(float(blocks[-1]))
    if len(identities) < 3:
        failures.append("insufficient_preparations")
    spread = float(np.ptp(temperatures)) if temperatures else None
    if spread is not None and spread > width_k:
        failures.append("temperature_spread")
    return dict(reasons=sorted(set(failures)), spread_k=spread,
                plateau_k=None if failures else float(np.mean(temperatures)))
