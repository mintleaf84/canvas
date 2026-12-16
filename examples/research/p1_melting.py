"""Compare shared LAMMPS frames and test temperature decisions separately."""

import json
import sys
from pathlib import Path

import lammps
import numpy as np

from canvas import EAMPotential, Structure
from canvas.coexistence.analysis import (
    measure_velocity,
    melting_bracket,
    next_temperature,
    screen_plateaus,
)
from canvas.md.ordering import compute_crystallinity

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmark/coexistence"))
from compare_lammps import read_dump


def check_cu(folder, temperature):
    """Check all bond counts, the final energy and the direction of solid growth."""
    steps, cells, data = read_dump(folder / f"cu{temperature}.dump")
    np.testing.assert_array_equal(steps, np.arange(0, 1501, 50))
    xyz = data[:, :, :3]
    bonds = compute_crystallinity(xyz, cells, 3.25)["solid_bonds"]
    np.testing.assert_array_equal(bonds, data[:, :, -1])
    measured = measure_velocity(2 * steps, xyz, cells, 3.25, (0.0, 3.0), 32, 0.5)
    reference = (data[:, :, -1] >= 7).mean(axis=1)
    np.testing.assert_array_equal(measured["solid_fraction"], reference)
    model = Path(lammps.__file__).parent / "share/lammps/potentials/Cu_zhou.eam.alloy"
    s = Structure(cells[-1], ["Cu"] * xyz.shape[1], xyz[-1] @ np.linalg.inv(cells[-1]))
    energy = EAMPotential(model).compute(s)[0] / s.num_atoms
    lines = (folder / f"{temperature}.log").read_text().splitlines()
    ref = (
        float(next(line.split()[2] for line in lines if line.split()[:1] == ["1500"]))
        / s.num_atoms
    )
    assert abs(energy - ref) < 1.0e-7
    report = dict(
        temperature=temperature,
        bond_checks=bonds.size,
        energy=[energy, ref],
        lammps_fraction=reference.tolist(),
        canvas=measured,
    )
    (folder / f"{temperature}.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )
    print(
        temperature,
        energy,
        ref,
        reference[[0, -1]],
        measured["valid_frames"],
        measured["raw_velocity_m_s"],
        measured["stationarity_status"],
        measured["stop_reason"],
    )


def check_al(output):
    """Recheck the archived end states and the correlated plateau rejection."""
    archive = ROOT / "benchmark/coexistence/eam-al-wide-100ps-20261212"
    branches = json.loads((archive / "summary.json").read_text())["branches"]
    report = screen_plateaus(
        [dict(row, preparation_id="shared") for row in branches.values()],
        width_k=2.0,
        pressure_tolerance_gpa=0.1,
        span_mev_atom=1.0,
    )
    assert report["plateau_k"] is None and "temperature_spread" in report["reasons"]
    report["branches"] = {}
    model = Path(lammps.__file__).parent / "share/lammps/potentials/Al_mm.eam.fs"
    potential = EAMPotential(model)
    for t, row in branches.items():
        folder = archive / f"{t}K"
        with (folder / "nph.dump").open("rb") as f:
            f.seek(-600000, 2)
            lines = f.read().split(b"ITEM: TIMESTEP")[-1].splitlines()
        assert int(lines[1]) == 50000
        box = np.diag([float(line.split()[1]) for line in lines[5:8]])
        data = np.loadtxt(lines[9:])
        counts = compute_crystallinity(data[None, :, 1:4], box, 3.6)["solid_bonds"][0]
        np.testing.assert_array_equal(counts, data[:, -1])
        cell = Structure(box, ["Al"] * len(data), data[:, 1:4] @ np.linalg.inv(box))
        log = (folder / "nph.log").read_text().splitlines()
        last = next(line.split() for line in log if line.split()[:1] == ["50000"])
        energy = [potential.compute(cell)[0] / len(data), float(last[2]) / len(data)]
        np.testing.assert_allclose(*energy, atol=1e-7, rtol=0)
        summary = np.loadtxt(folder / "thermal.dat")
        means = [float(summary[summary[:, 0] > 75, 1].mean()), row["blocks_K"][-1]]
        np.testing.assert_allclose(*means, atol=1e-8)
        fractions = [float((counts >= 7).mean()), float((data[:, -1] >= 7).mean())]
        report["branches"][t] = dict(
            final_solid=fractions, tail_k=means, checked=len(counts), energy=energy
        )
        print(t, means, fractions)
    (output / "Al.json").write_text(json.dumps(report, indent=2))


def adaptive(output):
    """Test a known velocity law, noisy replicas and conflicting signs."""
    speeds = {}
    queue = [70.0, 100.0]
    while queue:
        t = queue.pop(0)
        speeds[t] = (1.5 * (83.7 - t) + np.array([-0.01, 0, 0.01])).tolist()
        result = melting_bracket(speeds)
        if not queue:
            proposed = next_temperature(result, 2.0, 160.0)
            if proposed is not None:
                assert len(speeds) < 7
                queue.append(proposed)
    np.testing.assert_allclose(result["melting_temperature_k"], 83.7)
    assert result["bracket_k"] == [83.125, 85.0]
    for invalid in (
        {70: [1] * 3, 90: [-1] * 2},
        {70: [-1] * 3, 90: [1] * 3},
        {70: [-2, 0, 2], 90: [-1] * 3},
    ):
        check = melting_bracket(invalid)
        assert check["melting_temperature_k"] is None
        assert next_temperature(check, 2.0, 160.0) is None
    (output / "synthetic.json").write_text(json.dumps(result, indent=2))
    print(result["bracket_k"], result["melting_temperature_bootstrap_95_k"])


if __name__ == "__main__":
    root = Path(sys.argv[1])
    if len(sys.argv) == 2:
        adaptive(root)
        check_al(root)
        for t in (1000, 1700):
            check_cu(root / "Cu", t)
    else:
        for t in (900, 1650):
            check_cu(root / "Cu_balanced", t)
