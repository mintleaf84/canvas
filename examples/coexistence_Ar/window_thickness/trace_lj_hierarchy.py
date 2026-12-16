"""Trace the injected replica and check coverage against its known change."""

import argparse
from pathlib import Path

import numpy as np

from audit_lj_hierarchy import hierarchical, signals
from audit_lj_joint import screen
from plan_lj_sampling import save
from sample_lj_joint import SCALES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out.resolve()
    rows = []
    for path in sorted(out.glob("*K-*-*.npz")):
        with np.load(path) as data:
            t, noise = data["t"], data["samples"]
        for name, truth, _ in signals(t):
            if name not in ("single_edge", "single_face_edge"):
                continue
            for scale in SCALES:
                v = truth + scale * noise[:, :, 0]
                w = scale * noise[:, :, 1]
                ok, transient, _ = screen(v, w)
                eb, external, _, info = hierarchical(
                    v, (scale * noise[:, :, 2])**2, ~transient, ok
                )
                raw_ok = screen(v, np.zeros_like(v))[0]
                for i in range(len(v)):
                    if transient[i, 0]:
                        continue
                    change = info["post"][i, 0, 1, 0]
                    radius = info["half"][i, 0, 1, 0]
                    rows.append(dict(
                        stratum=path.stem, group=i, signal=name, scale=scale,
                        true_left=truth[0, 1, 0], raw_left=v[i, 0, 1, 0],
                        raw_half=w[i, 0, 1, 0], pooled_left=change,
                        pooled_half=radius, own_weight=info["own"][i, 0, 1, 0],
                        covers=int(abs(change - truth[0, 1, 0]) <= radius),
                        confirmed=int(ok[i, 0]), raw_outside=int(not raw_ok[i, 0]),
                        anomaly_flag=int(info["flags"][i, 0]),
                        eb_unsafe=int(eb[i]), external_unsafe=int(external[i]),
                    ))
    save(out / "retained_24.csv", rows)


if __name__ == "__main__":
    main()
