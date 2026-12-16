"""Measure full and reduced transport with separate, initially cold caches."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from compare import load


def time_case(root, name, mesh):
    """Compare identical force constants at 300 K with one BLAS thread."""
    sigma = {"Si": 0.3, "Ar": 0.08}[name]
    timing = {}
    for label in ("full", "reduced"):
        enabled = label == "reduced"
        engine, _ = load(root, name, "ref", [mesh] * 3, [300.0], sigma)
        engine.configure_transport(qpoint_symmetry=enabled, triplet_symmetry=enabled)
        assert engine._phase_grid is None
        times = {}
        for run in ("cold", "warm"):
            start = perf_counter()
            answer = engine.run()
            times[run] = perf_counter() - start
            if run == "cold" and not enabled:
                reference = answer
            for key in ("linewidths_thz", "kappa_tensors"):
                np.testing.assert_allclose(
                    answer[key], reference[key], rtol=1.0e-8, atol=1.0e-10
                )
        timing[label] = dict(seconds=times, **answer["symmetry_statistics"])
    print(name, mesh, timing, flush=True)
    return timing


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    # Warm imports and libraries only, without reusing a benchmark engine.
    load(root, "Ar", "ref", [3] * 3, [300.0], 0.08)[0].run()
    results = {}
    for mesh in (5, 7):
        for name in ("Si", "Ar"):
            results[f"{name}-{mesh}"] = time_case(root, name, mesh)
            (root / "performance.json").write_text(json.dumps(results, indent=2) + "\n")
