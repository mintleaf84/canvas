"""Offline empirical-Bayes comparison for signed LJ interface velocities."""

import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtri

from canvas.coexistence import analysis

from audit_lj_joint import aggregate, decisions, scenarios, screen, verify_affine
from plan_lj_sampling import digest, save
from sample_lj_hierarchy import SEED
from sample_lj_joint import GROUPS, SCALES, SIZE, SIZES


@lru_cache(maxsize=1)
def cutoffs():
    """Two-sided simultaneous marginal cutoffs for up to 24 preparations."""
    return ndtri(1 - .05 / (16 * np.maximum(1, np.arange(SIZE + 1))))


def pool(values, variance, mask):
    """Fit independent marginal random effects, with no face replication."""
    include = mask[:, :, None, None]
    count = mask.sum(axis=1)[:, None, None, None]

    def total(x):
        return np.where(include, x, 0.).sum(axis=1, keepdims=True)

    # A zero-weight dummy denominator is used only for empty, ineligible groups.
    s2 = np.maximum(variance, 1e-24)
    w = 1 / s2
    mass = np.where(count > 0, total(w), 1.)
    common = total(w * values) / mass
    q = total(w * (values - common)**2)
    c = mass - total(w**2) / mass
    tau2 = np.maximum(0., q - (count - 1)) / np.where(c > 0, c, 1.)
    tau2 = np.where(count >= 2, tau2, 0.)
    weight = 1 / (s2 + tau2)
    mu_var = 1 / np.where(count > 0, total(weight), 1.)
    mu = total(weight * values) * mu_var
    own = tau2 * weight
    post = mu + own * (values - mu)
    post_var = own * s2 + (1 - own)**2 * mu_var
    critical = cutoffs()[count]
    half = critical * np.sqrt(post_var)

    # Check each observation against peers without reusing it in the reference.
    peers = np.maximum(1, count - 1)
    difference = values - (total(values) - values) / peers
    null_var = s2 + np.maximum(total(s2) - s2, 0.) / peers**2
    flag = (abs(difference) > critical * np.sqrt(null_var)).any(axis=(2, 3))
    return post, half, flag & mask, own, tau2


def hierarchical(values, variance, mask, confirmed):
    """Require group equivalence and individual posterior equivalence together."""
    n, center, radius, _, sign = aggregate(values, mask, 9)
    group_ok, _, margin = screen(center, radius)
    post, half, flags, own, tau2 = pool(values, variance, mask)
    path_ok = screen(post, half)[0]
    spread = abs(post[:, :, 0] - center[:, None, 0])
    common = (spread <= margin[:, None]).all(axis=2)
    passed = (n >= 3) & group_ok & (~mask | (path_ok & common)).all(axis=1)
    external = passed & (~flags | confirmed).all(axis=1)
    diagnostics = dict(post=post, half=half, flags=flags, own=own, tau2=tau2)
    return passed, external, sign, diagnostics


def signals(t):
    """Add a sparse single-face challenge and a benign spread of velocities."""
    for name, truth, signal in scenarios(t):
        yield name, truth, signal
        if name == "single_edge":
            single = signal.copy()
            single[0, :, 1] = single[1, :, 1]
            target = truth.copy()
            target[0, :, 1] = target[1, :, 1]
            yield "single_face_edge", target, single
        if name == "growth":
            shift = ((np.arange(SIZE) % 3 - 1)[:, None] * 1.25 + [-.5, .5])
            target = truth.copy()
            target[:, 0] += shift
            yield "heterogeneous", target, signal + (t - t[0])[None, :, None] * (
                shift[:, None, :] / 100
            )


def evaluate(name, truth, v, w, se):
    """Score false admission in all groups and among accepted groups."""
    ok, transient, _ = screen(v, w)
    bad = screen(truth, np.zeros_like(truth))[1]
    valid = np.ones_like(ok)
    baseline, joint, _, maximum = decisions(v, w, valid)
    mask = ~transient
    eb, external, direction, info = hierarchical(v, se**2, mask, ok)
    restricted, _, safe_direction, _ = hierarchical(v, se**2, ok, ok)
    methods = {
        "individual": (baseline[0], baseline[2], baseline[3]),
        "joint": (joint[0], joint[2], joint[3]),
        "maximum": (maximum[0], maximum[2], maximum[3]),
        "eb": (eb, mask, direction),
        "eb_external": (external, mask, direction),
        "eb_confirmed": (restricted, ok, safe_direction),
    }
    rows = []
    for method, (passed, keep, sign) in methods.items():
        assert not (keep & transient).any()
        contaminated = (keep & bad).any(axis=1)
        conflict = contaminated | (name == "opposed_speeds")
        directed = passed & (sign != 0)
        wrong = np.zeros_like(passed)
        if name in ("growth", "heterogeneous", "melting", "zero"):
            expected = {"zero": 0, "melting": -1}.get(name, 1)
            wrong = directed & (sign != expected)
        rows.append(dict(
            method=method, groups=len(passed), accepted=int(passed.sum()),
            false_accept=int((passed & contaminated).sum()),
            incompatible=int((passed & conflict).sum()),
            directed=int(directed.sum()), wrong_sign=int(wrong.sum()),
            unsafe_sign=int((directed & conflict).sum()),
            contaminated_groups=int(contaminated.sum()),
            true_transients=int(len(passed) * bad.sum()),
            excluded_transients=int((bad & transient).sum()),
            steady_excluded=int((~bad & transient).sum()),
        ))
    trace = None
    if name in ("single_edge", "single_face_edge"):
        # Only replica zero is a true transient in these two challenges.
        post = info["post"]
        raw_ok = screen(v, np.zeros_like(v))[0][:, 0]
        shrunk_ok = screen(post, info["half"])[0][:, 0]
        kept = mask[:, 0]
        trace = dict(
            groups=len(kept), retained=int(kept.sum()),
            flagged=int(info["flags"][:, 0].sum()),
            raw_outside=int((kept & ~raw_ok).sum()),
            posterior_inside=int((kept & shrunk_ok).sum()),
            moved_inside=int((kept & ~raw_ok & shrunk_ok).sum()),
            moved_and_passed=int((kept & ~raw_ok & eb).sum()),
            moved_and_external=int((kept & ~raw_ok & external).sum()),
            raw_sum=float(v[kept, 0, 1, 0].sum()),
            post_sum=float(post[kept, 0, 1, 0].sum()),
            own_sum=float(info["own"][kept, 0, 1, 0].sum()),
            zero_tau=int((info["tau2"][kept, 0, 1, 0] == 0).sum()),
        )
    return rows, trace


def combine(rows, fields):
    """Pool counts within an experiment only, never across correlated prefixes."""
    totals = {}
    for row in rows:
        key = tuple(row[k] for k in fields)
        group = totals.setdefault(key, dict(zip(fields, key)))
        for k, value in row.items():
            if k not in (*fields, "source", "block"):
                group[k] = group.get(k, 0) + value
    return list(totals.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out.resolve()
    replay = json.loads((out / "replay.json").read_text())
    assert replay["estimator"] == digest(Path(analysis.__file__))
    sampler = Path(__file__).with_name("sample_lj_hierarchy.py")
    assert replay["sampler"] == digest(sampler)
    assert replay["seed"] == SEED
    paths = sorted(out.glob("*K-*-*.npz"))
    assert len(paths) == 14
    rows, traces, checks = [], [], 0
    for i, path in enumerate(paths):
        source, block = path.stem.rsplit("-", 1)
        family = "AR" if block == "0" else "LJ"
        with np.load(path) as data:
            t, samples, examples = (data[k] for k in ("t", "samples", "examples"))
        assert samples.shape == (GROUPS, SIZE, 3, 4, 2)
        for j, (name, truth, signal) in enumerate(signals(t)):
            for k, scale in enumerate(SCALES):
                verify_affine(t, samples, examples, signal, truth, scale, i + j + k)
                checks += 1
                v = truth + scale * samples[:, :, 0]
                w = scale * samples[:, :, 1]
                se = scale * samples[:, :, 2]
                for n in SIZES:
                    tags = dict(family=family, source=source, block=block,
                                signal=name, scale=scale, replicas=n)
                    scores, trace = evaluate(name, truth[:n], v[:, :n],
                                             w[:, :n], se[:, :n])
                    rows.extend(dict(**tags, **r) for r in scores)
                    if trace:
                        traces.append(dict(**tags, **trace))
        print(path.stem, checks, flush=True)
    keys = ("family", "signal", "scale", "replicas")
    save(out / "groups.csv", rows)
    save(out / "summary.csv", combine(rows, (*keys, "method")))
    save(out / "shrinkage_by_source.csv", traces)
    save(out / "shrinkage.csv", combine(traces, keys))


if __name__ == "__main__":
    main()
