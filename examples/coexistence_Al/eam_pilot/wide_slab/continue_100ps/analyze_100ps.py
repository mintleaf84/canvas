"""Check Al NPH continuity and compare the last two 25 ps windows."""

from collections import deque
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

from canvas.coexistence.analysis import fit_interface_displacement
from canvas.md.ordering import compute_crystallinity

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from assess import TARGETS, check_temperature, fit, interface_counts, read_dump, save


def check_restart(source, case, cells, frames):
    """Compare thermodynamics, atom identities and the state modulo the box."""
    old = (source / "nph.log").read_text().splitlines()
    text = (case / "nph.log").read_text()
    assert "fix style: nph, fix ID: coexist" in text
    assert "All restart file global fix info was re-assigned" in text
    rows = [s.split() for s in text.splitlines()]
    log = np.array([r for r in rows if len(r) == 11 and r[0].isdigit()], float)
    np.testing.assert_array_equal(log[:, 0], np.arange(25000, 50001, 50))
    last = next(s for s in reversed(old) if s.strip().startswith("25000 "))
    np.testing.assert_array_equal(log[0], np.fromstring(last, sep=" "))
    with (source / "nph.dump").open() as stream:
        end = list(deque(stream, maxlen=frames.shape[1] + 9))
    assert int(end[1]) == 25000
    bounds = np.loadtxt(end[5:8])
    previous = np.loadtxt(end[9:])
    np.testing.assert_array_equal(previous[:, 0], np.arange(1, 2881))
    np.testing.assert_array_equal(previous[:, 4:], frames[0, :, 3:])
    length = bounds[:, 1] - bounds[:, 0]
    np.testing.assert_array_equal(length, np.diag(cells[0]))
    delta = previous[:, 1:4] - frames[0, :, :3]
    dx = abs(delta - np.rint(delta / length) * length).max()
    assert dx < 1e-11
    return log, dx


def inspect(source, case):
    """Keep the archived prefix and append only new, uniformly spaced data."""
    steps, cells, frames = read_dump(case / "nph.dump")
    log, dx = check_restart(source, case, cells, frames)
    np.testing.assert_array_equal(steps, log[::2, 0])
    np.testing.assert_allclose(cells[:, 2, 2], log[::2, 9], rtol=0, atol=1e-9)
    error = check_temperature(frames[:, :, 3:6] / 1000, log[::2, 1])
    phase = interface_counts(frames, cells, frames[:, :, 6])
    phase[:, 0] = steps * .002
    thermal = np.c_[log[:, 0] * .002, log[:, 1], log[:, 10], log[:, 5:8] * 1e-4]
    old_t = np.loadtxt(source / "thermal.dat")
    old_p = np.loadtxt(source / "phase.dat")
    np.testing.assert_array_equal(old_t[-1], thermal[0])
    np.testing.assert_array_equal(old_p[-1], phase[0])
    full_t = np.vstack((old_t, thermal[1:]))
    full_p = np.vstack((old_p, phase[1:]))
    np.testing.assert_allclose(full_t[:, 0], np.arange(1001) * .1)
    np.testing.assert_allclose(full_p[:, 0], np.arange(501) * .2)
    np.savetxt(case / "thermal.dat", full_t,
               header="time_ps T_K E_ext_eV Pxx_GPa Pyy_GPa Pzz_GPa")
    np.savetxt(case / "phase.dat", full_p, header="time_ps solid_fraction visible")
    sample = frames[::125]
    order = compute_crystallinity(sample[:, :, :3], cells[::125], 3.6)
    np.testing.assert_array_equal(order["solid_bonds"], sample[:, :, 6])
    temp = thermal[1:, 1]
    solid = phase[1:, 1]
    lost = full_p[full_p[:, 2] == 0, 0]
    result = dict(
        restart_max_dx_A=dx, kinetic_error_K=error,
        bond_checks=order["solid_bonds"].size,
        frames=len(full_p), resolved=int(full_p[:, 2].sum()),
        first_loss_ps=lost[0] if lost.size else None,
        tail_K=temp.mean(), blocks_K=temp.reshape(2, 250).mean(1).tolist(),
        tail_solid=solid.mean(), blocks_solid=solid.reshape(2, 125).mean(1).tolist(),
        tail_P_GPa=thermal[1:, 3:].mean(0).tolist(),
        span_meV_atom=np.ptp(full_t[:, 2]) * 1000 / frames.shape[1],
        blocks_5ps_K=full_t[1:, 1].reshape(20, 50).mean(1).tolist(),
        blocks_5ps_solid=full_p[1:, 1].reshape(20, 25).mean(1).tolist(),
    )
    save(case / "checks.json", result)
    return result


def velocities(case):
    """Run the original fit and check sensitivity on its two halves."""
    status, reason = fit(case, 50000)
    history = json.loads((case / "interfaces.json").read_text())
    assert history["fit_window_ps"] == [50., 100.]
    count = history["valid_frames"]
    times = history["time_ps"][:count]
    displacement = history.get("displacement_angstrom", [])
    halves = [
        fit_interface_displacement(times, displacement, [start, start + 25])
        for start in (50, 75)
    ]
    save(case / "halves.json", halves)
    return dict(stationarity=status, reason=reason, valid_fit_frames=count,
                raw_velocity_m_s=history["raw_velocity_m_s"],
                blocks_velocity_m_s=[h["raw_velocity_m_s"] for h in halves])


if __name__ == "__main__":
    parent, root = [Path(arg).resolve() for arg in sys.argv[1:]]
    cases = [root / f"{t}K" for t in TARGETS]
    sources = [parent / case.name for case in cases]
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = dict(zip(TARGETS, pool.map(inspect, sources, cases)))
        summary = dict(common_ps=100, branches=rows,
                       spread_K=np.ptp([r["tail_K"] for r in rows.values()]),
                       block_spreads_K=np.ptp([r["blocks_K"] for r in rows.values()],
                                              axis=0).tolist())
        save(root / "summary.json", summary)
        print(summary, flush=True)
        for target, result in zip(TARGETS, pool.map(velocities, cases)):
            rows[target].update(result)
            print(target, result, flush=True)
        save(root / "summary.json", summary)
