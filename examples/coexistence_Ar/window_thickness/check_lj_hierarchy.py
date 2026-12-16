"""Verify offline shrinkage calculations, classification and independence."""

import argparse
from pathlib import Path

import numpy as np
from scipy.stats import norm

from audit_lj_hierarchy import hierarchical, pool, signals
from audit_lj_joint import screen
from check_lj_joint import check_clean, check_independent, real_inputs
from sample_lj_joint import SIZE


def check_posterior():
    """Compare scalar updates with dense Gaussian conditioning at fixed tau."""
    rng = np.random.default_rng(2026121206)
    v = rng.normal(size=(3, 7, 4, 2))
    v[0] = 25.
    s2 = rng.uniform(.01, .3, v.shape)
    mask = np.arange(7)[None, :] >= np.arange(3)[:, None]
    post, half, flag, own, tau = pool(v, s2, mask)
    assert (tau[0] == 0).all() and np.any(tau > 0)
    for g, take in enumerate(mask):
        n = take.sum()
        eye, unit = np.eye(n), np.ones(n)
        cutoff = norm.isf(.05 / (16 * n))
        for k, side in np.ndindex(4, 2):
            y = v[g, take, k, side]
            var = s2[g, take, k, side]
            noise = np.diag(var)
            inv = np.linalg.inv(noise)
            a = inv @ unit
            proj = inv - np.outer(a, a) / a.sum()
            between = max(0., (y @ proj @ y - n + 1) / proj.trace())
            np.testing.assert_allclose(tau[g, 0, k, side], between, atol=1e-12)
            total = noise + between * eye
            b = np.linalg.solve(total, between * eye)
            weight = np.linalg.solve(total, unit)
            mu = weight @ y / weight.sum()
            estimate = mu + b @ (y - mu)
            residual = (eye - b) @ unit
            cov = between * (eye - b) + np.outer(residual, residual) / weight.sum()
            radius = cutoff * np.sqrt(cov.diagonal())
            np.testing.assert_allclose(post[g, take, k, side], estimate, atol=1e-12)
            np.testing.assert_allclose(half[g, take, k, side], radius)
    v[~mask] = 1e6
    reverse = pool(v[:, ::-1], s2[:, ::-1], mask[:, ::-1])
    for ref, alt in zip((post, half, flag, own), reverse):
        np.testing.assert_allclose(ref[mask], alt[:, ::-1][mask], atol=1e-12)


def check_limits(t):
    """Require clean signs, transient removal and the minimum replica count."""
    eligible = {
        "growth", "heterogeneous", "melting", "zero", "edge_inside",
        "minority", "minority_edge", "single_edge", "single_face_edge",
    }
    for name, values, _ in signals(t):
        truth = values[None]
        zeros = np.zeros_like(truth)
        ok, transient, _ = screen(truth, zeros)
        passed, external, sign, _ = hierarchical(truth, zeros, ~transient, ok)
        assert passed[0] == external[0] == (name in eligible), name
        if passed[0]:
            assert sign[0] == np.sign(values[1, 0].mean()), name
        for n in range(3):
            mask = (np.arange(SIZE)[None, :] < n) & ~transient
            assert not hierarchical(truth, zeros, mask, ok)[0][0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out.resolve()
    check_posterior()
    print("Dense Gaussian reference, masked exclusion and permutation passed.")
    for temp in ("70K", "79K"):
        with np.load(out / f"{temp}-canvas-4.npz") as data:
            check_clean(data["t"])
            check_independent(data["samples"])
            check_limits(data["t"])
        print(temp, "analytic limits, exclusions and grouped t checks passed.")
    real_inputs(out)
    print("Matched initial states verified. Both real groups remain unresolved.")


if __name__ == "__main__":
    main()
