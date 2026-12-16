"""Check NPH restarts and compare three branches over the same 50 ps."""

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

from canvas.md.ordering import compute_crystallinity

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from assess import (
    TARGETS, check_temperature, fit, interface_counts, read_dump, save, thermo,
)

STOP = 25000


def join_logs(parent, case):
    """Keep a single copy of the common restart step after checking all columns."""
    previous = thermo(parent)
    text = (case / "nph.log").read_text()
    assert "fix style: nph, fix ID: coexist" in text
    assert "All restart file global fix info was re-assigned" in text
    rows = [line.split() for line in text.splitlines()]
    new = np.array([r for r in rows if len(r) == 11 and r[0].isdigit()], float)
    np.testing.assert_array_equal(previous[-1], new[0])
    merged = np.vstack((previous, new[1:]))
    np.testing.assert_array_equal(merged[:, 0], np.arange(0, STOP + 1, 50))
    return merged, int(new[0, 0])


def join_frames(parent, case, start, log):
    """Compare duplicate states modulo PBC and retain the uniform 0.2 ps grid."""
    old, boxes, before = read_dump(parent / "nph.dump")
    new, cells, after = read_dump(case / "nph.dump")
    assert new[0] == start
    error = check_temperature(after[:, :, 3:6] / 1000, log[new // 50, 1])
    dx = None
    if old[-1] == start:
        np.testing.assert_array_equal(boxes[-1], cells[0])
        np.testing.assert_array_equal(before[-1, :, 3:], after[0, :, 3:])
        lengths = np.diag(cells[0])
        delta = after[0, :, :3] - before[-1, :, :3]
        dx = np.max(abs(delta - np.rint(delta / lengths) * lengths))
        assert dx < 1e-11
    else:
        assert old[-1] == start - 50
    steps = np.r_[old, new[1:]]
    np.testing.assert_array_equal(steps, log[::2, 0])
    frames = np.vstack((before, after[1:]))
    cells = np.vstack((boxes, cells[1:]))
    np.testing.assert_allclose(cells[:, 2, 2], log[::2, 9], rtol=0, atol=1e-9)
    assert frames.shape == (251, 2880, 7)
    return frames, cells, dx, error


def inspect(parent, root, target):
    """Evaluate thermodynamics and interface survival without selecting runs."""
    case = root / f"{target}K"
    source = parent / case.name
    log, start = join_logs(source, case)
    frames, cells, dx, error = join_frames(source, case, start, log)
    phase = interface_counts(frames, cells, frames[:, :, 6])
    np.testing.assert_array_equal(phase[:63], np.loadtxt(source / "phase.dat"))
    np.savetxt(case / "phase.dat", phase, header="time_ps solid_fraction visible")
    np.savetxt(case / "thermal.dat", np.c_[log[:, 0] * .002, log[:, 1],
               log[:, 10], log[:, 5:8] * 1e-4],
               header="time_ps T_K E_ext_eV Pxx_GPa Pyy_GPa Pzz_GPa")
    idx = [125, 188, 250]
    local = compute_crystallinity(frames[idx, :, :3], cells[idx], 3.6)
    np.testing.assert_array_equal(local["solid_bonds"], frames[idx, :, 6])
    tail = log[251:]
    late = phase[126:]
    temp = tail[:, 1]
    lost = phase[phase[:, 2] == 0, 0]
    result = dict(
        restart_step=start, restart_max_dx_A=dx, kinetic_error_K=error,
        bond_checks=local["solid_bonds"].size, frames=len(phase),
        resolved=int(phase[:, 2].sum()), first_loss_ps=lost[0] if lost.size else None,
        tail_K=temp.mean(), blocks_K=temp.reshape(2, 125).mean(1).tolist(),
        tail_solid=late[:, 1].mean(), tail_P_GPa=(tail[:, 5:8].mean(0) * 1e-4).tolist(),
        span_meV_atom=np.ptp(log[:, 10]) * 1000 / frames.shape[1],
        blocks_5ps_K=log[1:, 1].reshape(10, 50).mean(1).tolist(),
        blocks_5ps_solid=phase[1:, 1].reshape(10, 25).mean(1).tolist(),
    )
    save(case / "checks.json", result)
    return result


if __name__ == "__main__":
    parent, root = [Path(arg).resolve() for arg in sys.argv[1:]]
    cases = [root / f"{t}K" for t in TARGETS]
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = dict(zip(TARGETS, pool.map(inspect, [parent]*3, [root]*3, TARGETS)))
        summary = dict(common_ps=50, branches=rows,
                       spread_K=np.ptp([r["tail_K"] for r in rows.values()]),
                       block_spreads_K=np.ptp([r["blocks_K"] for r in rows.values()],
                                              axis=0).tolist())
        save(root / "summary.json", summary)
        print(summary, flush=True)
        for target, result in zip(TARGETS, pool.map(fit, cases, [STOP]*3)):
            history = json.loads((root / f"{target}K/interfaces.json").read_text())
            assert history["fit_window_ps"] == [25., 50.]
            rows[target].update(stationarity=result[0], reason=result[1],
                                raw_velocity_m_s=history["raw_velocity_m_s"],
                                valid_fit_frames=history["valid_frames"])
            print(target, result, flush=True)
        save(root / "summary.json", summary)
