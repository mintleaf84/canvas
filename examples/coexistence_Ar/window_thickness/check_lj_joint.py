"""Exercise analytic limits, exclusion and grouping in the offline LJ study."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import t as student

from canvas.coexistence import analysis

from audit_lj_joint import aggregate, decisions, scenarios, screen
from plan_lj_sampling import BASE, digest
from sample_lj_joint import SIZE, features


def check_clean(t):
    """Verify signed controls and prevent invalid inputs from counting."""
    mask = np.ones((1, SIZE), bool)
    for name, truth, signal in scenarios(t):
        zero = np.zeros_like(truth)
        status, transient, _ = screen(truth, zero)
        for i in range(4):
            fit = analysis.fit_interface_displacement(t, signal[i], t[[0, -1]])
            np.testing.assert_allclose(features(fit)[0], truth[i], atol=1e-10)
            assert (fit["stationarity_status"] == "steady") == status[i]
            assert (fit["stationarity_status"] == "nonstationary") == transient[i]
        for accepted, _, keep, direction in decisions(truth[None], zero[None], mask):
            assert not (keep & transient).any()
            if name in ("growth", "melting", "zero", "edge_inside",
                        "minority", "minority_edge", "single_edge"):
                assert accepted[0], name
                assert direction[0] == np.sign(truth[1, 0].mean()), name
            elif name != "opposed_speeds":
                assert not accepted[0], name
        if name == "growth":
            two = mask.copy()
            two[:, 2:] = False
            for result in decisions(truth[None], zero[None], two):
                assert not result[0][0]
        if name == "opposed_speeds":
            for result in decisions(truth[None], zero[None], mask)[2:]:
                assert not result[0][0]


def check_independent(samples):
    """Cross-check the clustered mean and simultaneous radii without weights."""
    values = samples[:, :, 0]
    valid = np.arange(SIZE)[None, :] >= np.arange(len(values))[:, None] % 12
    n, center, width, _, _ = aggregate(values, valid, 9)
    for i, count in enumerate(n):
        kept = values[i, valid[i]]
        critical = student.ppf(1 - .05 / 18, count - 1)
        radius = critical * kept.std(axis=0, ddof=1) / np.sqrt(count)
        np.testing.assert_allclose(kept.mean(axis=0), center[i], atol=1e-12)
        np.testing.assert_allclose(radius, width[i], atol=1e-12)


def real_inputs(out):
    """Require complete physical quality checks and deduplicate initial states."""
    raw = BASE / "lj-liquid-long-20261212"
    cases = {}
    for temp in ("70K", "79K"):
        identities = set()
        for engine in ("canvas", "lammps"):
            path = raw / temp
            initial = digest(path / "initial.json")
            receipt = json.loads((path / f"{engine}-receipt.json").read_text())
            assert receipt["initial_sha256"] == initial
            actual = json.loads((path / f"{engine}-analysis.json").read_text())
            window = actual["windows"][0]
            fit = json.loads((out / "replay.json").read_text())["observed"][
                f"{temp}-{engine}"
            ]
            assert actual["first_failed_ps"] is None
            assert window["reasons"] == ["uncertainty_overlaps_tolerance"]
            assert fit["stationarity_reason"] == "uncertainty_overlaps_tolerance"
            identities.add(initial)
            values, widths = features(fit)
            results = decisions(values[None, None], widths[None, None],
                                np.ones((1, 1), bool))
            assert all(not result[0][0] for result in results)
        assert len(identities) == 1
        cases[temp] = dict(unique_preparations=len(identities), initial=initial,
                           per_engine=1, joint_status="insufficient_data",
                           reason="fewer_than_three_independent_preparations")
    (out / "actual.json").write_text(json.dumps(cases, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out.resolve()
    for temp in ("70K", "79K"):
        with np.load(out / f"{temp}-canvas-4.npz") as data:
            check_clean(data["t"])
            check_independent(data["samples"])
    print("Analytic exclusions, common directions and independent t checks passed.")
    real_inputs(out)
    print("Matched initial states verified. Both real groups remain unresolved.")


if __name__ == "__main__":
    main()
