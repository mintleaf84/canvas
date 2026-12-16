"""Trace the exact 97 old maximum-rule failures through the new candidates."""

import argparse
from itertools import islice
import json
from pathlib import Path

import numpy as np

from canvas.coexistence import analysis

from audit_lj_hierarchy import hierarchical, signals
from audit_lj_joint import decisions, screen
from plan_lj_sampling import DRIFT, load_sources, save
from sample_lj_hierarchy import PREVIOUS
from sample_lj_joint import SIZE, features, walks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out.resolve()
    old_seed = json.loads((PREVIOUS / "replay.json").read_text())["seed"]
    rows = []
    for i, (key, record) in enumerate(load_sources().items()):
        lo, hi = record["original"]["original"]["fits"][0]["sampled_window_ps"]
        with np.load(DRIFT / f"{key}-drifts.npz") as data:
            time = data["time_ps"]
            keep = (time >= lo - 1e-10) & (time <= hi + 1e-10)
            x = data["original_original_x_A"][keep]
            t = time[keep]
        name, truth, signal = next(s for s in signals(t) if s[0] == "single_edge")
        for block in (4, 16, 32):
            if i == 0 and block == 4:
                continue
            with np.load(PREVIOUS / f"{key}-{block}.npz") as data:
                noise = data["samples"]
            v = truth + .03 * noise[:, :, 0]
            w = .03 * noise[:, :, 1]
            ok, transient, _ = screen(v, w)
            old = decisions(v, w, np.ones_like(ok))[-1]
            selected = old[0] & old[2][:, 0]
            paths = walks(x, block, np.random.SeedSequence([old_seed, i, block]))
            for j in range(len(noise)):
                draws = list(islice(paths, SIZE))
                if not selected[j]:
                    continue
                # Recompute every fit of this group, including the injected path.
                se = []
                for k, path in enumerate(draws):
                    y = signal[k] + .03 * path
                    fit = analysis.fit_interface_displacement(t, y, [lo, hi])
                    np.testing.assert_allclose(features(fit), [v[j, k], w[j, k]],
                                               atol=1e-8, rtol=0)
                    split = fit["half_window_samples"][0]
                    dt = np.ptp(t) / (len(t) - 1)
                    length = round(fit["stationarity_bandwidth_ps"] / dt)
                    parts = (np.diff(y[:split], axis=0), np.diff(y[split:], axis=0))
                    cov, _ = analysis._tapered_covariance(parts, length)
                    norm = analysis._joint_normal_draws(len(t) - 1, split)[0]
                    se.append(norm[:, None] * np.sqrt(cov.diagonal()) / dt)
                variance = np.array(se)[None]**2
                passed, external, _, info = hierarchical(
                    v[j:j + 1], variance, ~transient[j:j + 1], ok[j:j + 1]
                )
                safe = hierarchical(v[j:j + 1], variance, ok[j:j + 1], ok[j:j + 1])
                assert not ok[j, 0]
                rows.append(dict(
                    source=key, block=block, group=j, anomaly_index=0,
                    raw_left=v[j, 0, 1, 0], raw_right=v[j, 0, 1, 1],
                    pooled_left=info["post"][0, 0, 1, 0],
                    pooled_right=info["post"][0, 0, 1, 1],
                    anomaly_flag=int(info["flags"][0, 0]), eb_unsafe=int(passed[0]),
                    external_unsafe=int(external[0]), confirmed_clean=int(safe[0][0]),
                ))
        print(key, len(rows), flush=True)
    assert len(rows) == 97
    save(out / "old_97.csv", rows)
    for key in ("anomaly_flag", "eb_unsafe", "external_unsafe", "confirmed_clean"):
        print(key, sum(r[key] for r in rows))


if __name__ == "__main__":
    main()
