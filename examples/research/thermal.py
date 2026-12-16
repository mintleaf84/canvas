"""Fast finite-temperature and fixed-sample response checks for argon."""

import json
import sys
from pathlib import Path

import numpy as np

from canvas import Structure
from canvas.constants import BOLTZMANN_CONSTANT_EV_K, EV_PER_ANGSTROM_CUBED_TO_GPA
from canvas.potentials.lennard_jones import LennardJonesPotential
from canvas.soec.engine import SOECEngine
from canvas.soec.fluctuation import stress_response


def check(root):
    """Compare the stress covariance estimator with Boltzmann reweighting."""
    root.mkdir(exist_ok=True, parents=True)
    s = Structure(
        np.eye(3) * 5.3,
        ["Ar"] * 4,
        [[0.0, 0.0, 0.0], [0.5, 0.5, 0], [0, 0.5, 0.5], [0.5, 0, 0.5]],
    )
    model = LennardJonesPotential(cutoff=4.9)
    rng = np.random.default_rng(91)
    frames = []
    for _ in range(10):
        item = s.copy()
        item.cartesian_coords = s.cartesian_coords + rng.normal(
            scale=0.035, size=(4, 3)
        )
        frames.append(item)
    h = 1e-5
    t = 20.0
    kt = BOLTZMANN_CONSTANT_EV_K * t
    answer = stress_response(frames, model, t, h)["stiffness_gpa"]

    def value(strain):
        stresses = []
        weights = []
        for frame in frames:
            test = frame.copy()
            test.lattice = frame.lattice @ (np.eye(3) + strain)
            test.frac_coords = frame.frac_coords.copy()
            energy, _, sigma = model.compute(test)
            weights.append(np.exp((model.compute(frame)[0] - energy) / kt))
            stresses.append(sigma - 3 * kt / test.volume * np.eye(3))
        return (
            np.average(stresses, axis=0, weights=weights) * EV_PER_ANGSTROM_CUBED_TO_GPA
        )

    pairs = []
    for i, strain in [
        (0, np.diag([h, 0, 0])),
        (3, np.array([[0, 0, 0], [0, 0, h / 2], [0, h / 2, 0]])),
    ]:
        response = (value(strain) - value(-strain)) / (2 * h)
        ref = response[0, 0] if i == 0 else response[1, 2]
        pairs.append([answer[i, i], ref])
    print("Reweight", pairs)
    (root / "comparison.json").write_text(json.dumps(pairs))
    np.testing.assert_allclose(*np.array(pairs).T, atol=1e-6)
    for method in ("fluctuation", "stress_strain"):
        prefix = root / method
        opts = dict(
            output_prefix=str(prefix),
            thermal_method=method,
            thermal_temperatures=[5.0, 10.0],
            thermal_npt_steps=0,
            thermal_nvt_steps=12,
            thermal_sample_interval=2,
            num_points=4,
            strain_range=0.001,
            auto_plot=False,
            directional_analysis=False,
        )
        result = SOECEngine(s, model, opts).run()
        rows = json.loads(Path(f"{prefix}_thermal.json").read_text())
        np.testing.assert_allclose(rows[-1]["stiffness_gpa"], result.stiffness_matrix)
        print("PASS", method, [r["stiffness_gpa"][0][0] for r in rows])


if __name__ == "__main__":
    check(Path(sys.argv[1]))
