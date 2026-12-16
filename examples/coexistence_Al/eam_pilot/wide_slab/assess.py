"""Compare common time windows, local order and short NPH replays."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

from canvas.coexistence.analysis import measure_velocity
from canvas.md.ordering import compute_crystallinity

PILOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PILOT), str(PILOT / "three_temperatures")]
from analysis_series import interface_counts
from analyze import check_temperature, read_dump, save

TARGETS = (900, 930, 960)


def thermo(case):
    """Read LAMMPS output including the last successful timeout step."""
    rows = [s.split() for s in (case / "nph.log").read_text().splitlines()]
    data = np.array([r for r in rows if len(r) == 11 and r[0].isdigit()], float)
    np.testing.assert_array_equal(data[:, 0], np.arange(len(data)) * 50)
    return data


def inspect_case(root, target, stop):
    """Validate one release, then summarize the common production interval."""
    case = root / f"{target}K"
    log = thermo(case)
    steps, cells, frames = read_dump(case / "nph.dump")
    np.testing.assert_array_equal(steps, log[::2, 0])
    assert frames.shape[1:] == (2880, 7)
    assert abs(log[0, 1] - target) < .01
    _, box, reference = read_dump(root / "900K/release.dump")
    np.testing.assert_allclose(cells[0], box[0], rtol=0, atol=1e-11)
    np.testing.assert_allclose(frames[0, :, :3], reference[0, :, :3],
                               rtol=0, atol=1e-11)
    np.testing.assert_allclose(frames[0, :, 3:6],
                               reference[0, :, 3:6] * np.sqrt(target / 900),
                               rtol=0, atol=1e-10)
    kinetic_error = check_temperature(frames[:, :, 3:6] / 1000, log[::2, 1])
    idx = [0, stop // 200, stop // 100]
    local = compute_crystallinity(frames[idx, :, :3], cells[idx], 3.6)
    np.testing.assert_array_equal(local["solid_bonds"], frames[idx, :, 6])
    phase = interface_counts(frames, cells, frames[:, :, 6])
    np.savetxt(case / "phase.dat", phase, header="time_ps solid_fraction visible")
    np.savetxt(case / "thermal.dat", np.c_[log[:, 0] * .002, log[:, 1],
               log[:, 10], log[:, 5:8] * 1e-4],
               header="time_ps T_K E_ext_eV Pxx_GPa Pyy_GPa Pzz_GPa")
    shared = log[log[:, 0] <= stop]
    tail = shared[shared[:, 0] > stop / 2]
    late = phase[(steps > stop / 2) & (steps <= stop)]
    blocks = np.array_split(tail[:, 1], 2)
    replay = np.loadtxt(case / "replay.dat")[::5]
    np.testing.assert_array_equal(replay[:, 0], log[:3, 0])
    with np.load(case / "replay.npz") as snap:
        du = (snap["positions"] / np.diag(snap["cell"])
              - frames[1, :, :3] / np.diag(cells[1]))
        dr = (du - np.rint(du)) * np.diag(cells[1])
    delta = replay[:, 1] - log[:3, 1]
    assert abs(delta[0]) < .01
    result = dict(steps=int(log[-1, 0]), duration_ps=log[-1, 0] * .002,
                  release_energy_eV_atom=log[0, 3] / len(frames[0]),
                  release_solid=phase[0, 1], tail_solid=late[:, 1].mean(),
                  tail_K=tail[:, 1].mean(), blocks_K=[a.mean() for a in blocks],
                  tail_P_GPa=(tail[:, 5:8].mean(0) * 1e-4).tolist(),
                  resolved=int(phase[:, 2].sum()), frames=len(phase),
                  span_meV_atom=np.ptp(log[:, 10]) * 1000 / len(frames[0]),
                  kinetic_error_K=kinetic_error, bond_checks=local["solid_bonds"].size,
                  replay_delta_K=delta.tolist(), replay_dLz_A=replay[-1, 3]-log[2, 9],
                  replay_rms_A=np.sqrt(np.mean(np.sum(dr**2, axis=1))))
    save(case / "checks.json", result)
    return result


def fit(case, stop):
    """Recompute local order in CANVAS over the common fit window."""
    steps, cells, frames = read_dump(case / "nph.dump")
    use = (steps >= stop // 2) & (steps <= stop)
    times = steps[use] * 2
    history = measure_velocity(times, frames[use, :, :3], cells[use], 3.6,
                               [stop * .001, stop * .002], 48, .5)
    np.testing.assert_array_equal(history["solid_fraction"],
                                  (frames[use, :, 6] >= 7).mean(axis=1))
    save(case / "interfaces.json", history)
    return history["stationarity_status"], history["stationarity_reason"]


def summarize(root, pool):
    """Use a common cutoff and parallelize the independent frame checks."""
    cases = [root / f"{t}K" for t in TARGETS]
    stop = int(min(thermo(case)[-1, 0] for case in cases) // 200) * 200
    assert stop >= 200
    checks = pool.map(inspect_case, [root] * 3, TARGETS, [stop] * 3)
    rows = dict(zip(TARGETS, checks))
    summary = dict(common_ps=stop * .002, branches=rows,
                   spread_K=np.ptp([r["tail_K"] for r in rows.values()]),
                   block_spreads_K=np.ptp([r["blocks_K"] for r in rows.values()],
                                          axis=0).tolist())
    save(root / "summary.json", summary)
    print(summary, flush=True)
    for t, result in zip(TARGETS, pool.map(fit, cases, [stop] * 3)):
        print(t, result, flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=3) as workers:
        summarize(Path(sys.argv[1]).resolve(), workers)
