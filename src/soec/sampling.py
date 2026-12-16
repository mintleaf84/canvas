"""Correlated trajectory diagnostics for thermal stiffness estimates."""

import json
from pathlib import Path

import numpy as np
from scipy.stats import t


def effective_samples(values):
    """Estimate the smallest effective count across fluctuating stress components."""
    x = np.asarray(values, float)
    n = len(x)
    centered = x - x.mean(axis=0)
    power = abs(np.fft.rfft(centered, n=2 * n, axis=0)) ** 2
    corr = np.fft.irfft(power, n=2 * n, axis=0)[:n]
    counts = []
    for series in corr.T:
        if series[0] <= 0:
            continue
        pairs = series[: 2 * (n // 2)].reshape(-1, 2).sum(axis=1) / series[0]
        stop = next((i for i, v in enumerate(pairs) if v <= 0), len(pairs))
        counts.append(n / max(1.0, 2 * pairs[:stop].sum() - 1))
    return float(min(counts)) if counts else None


def stress_blocks(samples, strains):
    """Fit matched contiguous time blocks across all strain trajectories."""
    # Axes are deformation, strain, time and stress component.
    data = np.asarray(samples).reshape(6, len(strains), -1, 6)
    if data.shape[2] < 16:
        return []
    centered = strains - strains.mean()
    blocks = []
    for block in np.array_split(data, 4, axis=2):
        slope = np.einsum("i,aib->ba", centered, block.mean(axis=2)) / (
            centered @ centered
        )
        blocks.append((slope + slope.T) / 2)
    return blocks


def save_sampling(result, prefix, trajectories, blocks, volume_equilibrium):
    """Report block errors separately from the full-trajectory point estimate."""
    if not trajectories:
        return
    counts = [effective_samples(x) for x in trajectories]
    n = len(trajectories[0])
    minimum = min((x for x in counts if x is not None), default=None)
    eigen = np.linalg.eigvalsh(result.stiffness_matrix)
    output = dict(
        samples_per_state=n,
        minimum_effective_samples=minimum,
        minimum_eigenvalue_gpa=float(eigen.min()),
        positive_definite=bool(eigen.min() > 0),
        blocks=len(blocks),
        status="insufficient_samples",
    )
    if len(blocks) == 4:
        b = np.asarray(blocks)
        error = b.std(axis=0, ddof=1) / 2
        half = t.ppf(0.975, 3) * error
        drift = b[2:].mean(axis=0) - b[:2].mean(axis=0)
        reasons = []
        if volume_equilibrium is False:
            reasons.append("volume_not_equilibrated")
        if minimum is None or minimum < 16:
            reasons.append("short_correlated_record")
        if np.any(abs(drift) > 2 * half):
            reasons.append("early_late_drift")
        if np.any(abs(b.mean(axis=0) - result.stiffness_matrix) > half + 1e-10):
            reasons.append("block_bias")
        output.update(
            standard_error_gpa=error.tolist(),
            half_width_95_gpa=half.tolist(),
            early_late_change_gpa=drift.tolist(),
            reasons=reasons,
            status="unresolved" if reasons else "candidate",
        )
    output["npt_volume_equilibrated"] = volume_equilibrium
    result.sampling_statistics = output
    Path(f"{prefix}_sampling.json").write_text(
        json.dumps(output, indent=2, allow_nan=False)
    )
