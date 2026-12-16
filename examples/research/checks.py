"""Small independent reference checks without rerunning molecular dynamics."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.optimize import linprog

from canvas import Structure
from canvas.coexistence.analysis import (
    melting_bracket,
    next_temperature,
    screen_plateaus,
)
from canvas.coexistence.engine import run_coexistence
from canvas.convergence import assess_scan
from canvas.phase import run_phase
from canvas.potentials.lennard_jones import LennardJonesPotential


def ternary(root):
    """Check pressure-adjusted energies with an independent simplex construction."""
    table = [
        ("Cu", {"Cu": 1}, -3.0),
        ("Ni", {"Ni": 1}, -4.0),
        ("Al", {"Al": 1}, -3.0),
        ("CuNi", {"Cu": 1, "Ni": 1}, -8.0),
        ("CuNiAl", {"Cu": 1, "Ni": 1, "Al": 1}, -12.0),
        ("Cu2NiAl", {"Cu": 2, "Ni": 1, "Al": 1}, -14.5),
    ]
    phases = [
        dict(
            name=name,
            composition=counts,
            energy_ev=e,
            volume_a3=12 * sum(counts.values()) - i,
        )
        for i, (name, counts, e) in enumerate(table)
    ]
    results = run_phase(
        dict(output_prefix=str(root / "ternary"), phases=phases, pressure_gpa=4.0)
    )
    refs = [row["energy_ev"] + row["volume_a3"] * 4 / 160.2176634 for row in phases]
    for entry, row in zip(phases, results["phases"]):
        n = sum(entry["composition"].values())
        matrix = [[p["composition"].get(el, 0) for p in phases] for el in ("Al","Ni","Cu")]
        hull = linprog(refs, A_eq=matrix, b_eq=[entry["composition"].get(el,0) for el in ("Al","Ni","Cu")]).fun
        expected = (
            entry["energy_ev"] + entry["volume_a3"] * 4 / 160.2176634 - hull
        ) / n
        print("LP", entry["name"], row["above_hull_ev_atom"], expected)
        np.testing.assert_allclose(row["above_hull_ev_atom"], expected, atol=1e-8)


def melting(root):
    """Substitute known velocities only to exercise adaptive orchestration."""
    s = Structure(
        24 * np.eye(3), ["Ar"] * 8, np.indices((2, 2, 2)).reshape(3, -1).T / 2
    )

    def measure(md, origin, normal, t, params):
        v = (83.7 - t) * 1.5
        return dict(
            velocity_m_s=v,
            raw_velocity_m_s=v,
            stop_reason="synthetic",
            valid_frames=15,
            thermodynamic_status="accepted",
            stationarity_status="steady",
            stationarity_reason="synthetic",
            used_for_melting=True,
        )

    with (
        patch("canvas.coexistence.engine.prepare_slab", return_value=(s, {})),
        patch("canvas.coexistence.engine.MDEngine"),
        patch("canvas.coexistence.engine.analyze_replica", measure),
    ):
        result = run_coexistence(
            s,
            LennardJonesPotential(),
            dict(
                temperature_grid_k=[70.0, 100.0],
                refinement_rounds=5,
                target_width_k=2.0,
                output_directory=str(root / "synthetic"),
                auto_plot=False,
            ),
        )
    assert result["target_reached"] and len(result["replicas"]) == 18
    np.testing.assert_allclose(result["melting_temperature_k"], 83.7)
    print("Synthetic", result["bracket_k"], result["melting_temperature_k"], 83.7)
    for speeds in ({70: [1] * 3, 90: [-1] * 2}, {70: [-1] * 3, 90: [1] * 3}):
        answer = melting_bracket(speeds)
        assert answer["melting_temperature_k"] is None
        assert next_temperature(answer, 2, 160) is None
    archive = (
        Path(__file__).resolve().parents[2]
        / "benchmark/coexistence/eam-al-wide-100ps-20261212/summary.json"
    )
    branches = json.loads(archive.read_text())["branches"]
    means = [v["blocks_K"][-1] for v in branches.values()]
    print("Archived Al last block means and spread (K)", means, np.ptp(means))
    report = screen_plateaus(
        [dict(row, preparation_id="shared") for row in branches.values()],
        width_k=2.0,
        pressure_tolerance_gpa=0.1,
        span_mev_atom=1.0,
    )
    print("NPH", report)
    assert report["plateau_k"] is None and "temperature_spread" in report["reasons"]


if __name__ == "__main__":
    root = Path(sys.argv[1])
    root.mkdir(parents=True, exist_ok=True)
    scan = assess_scan([1, 2, 3, 4], [1, 1, 1, 2])
    assert scan["status"] == "plateau_lost" and scan["recommended"] is None
    ternary(root)
    melting(root)
