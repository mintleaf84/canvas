"""Compare three matched NPH pairs on common time grids, without pooling."""

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

from canvas.coexistence.analysis import _crossings
from canvas.md.ordering import compute_crystallinity

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analyze import check_temperature, native_pressures, read_dump, save

TARGETS = (880, 930, 980)
ENGINES = ("canvas", "lammps")


def interface_counts(frames, cells, bonds):
    """Return the solid fraction and the two-interface test for each snapshot."""
    solid = bonds >= 7
    fractions = solid.mean(axis=1)
    visible = []
    for x, cell, labels in zip(frames, cells, solid):
        edge, _ = _crossings((x[:, 2] / cell[2, 2]) % 1, labels, 48, .5)
        visible.append(edge is not None)
    return np.column_stack((np.arange(len(solid)) * .2, fractions, visible))


def pair(directory, target):
    """Check initial geometry, temperature and matched-frame local ordering."""
    with np.load(directory / "canvas.npz") as archive:
        raw, native = archive["thermo"], archive["frames"]
    steps, box, lmp = read_dump(directory / "nph.dump")
    lines = [line.split() for line in (directory / "nph.log").read_text().splitlines()]
    thermo = np.array([r for r in lines if len(r) == 11 and r[0].isdigit()], float)
    a, b = raw[::5, :3], thermo[:, [0, 1, 10]]
    np.testing.assert_array_equal(steps, np.arange(len(lmp)) * 100)
    np.testing.assert_array_equal(steps, b[::2, 0])
    for trace in (a, b):
        np.testing.assert_array_equal(trace[:, 0], np.arange(len(trace)) * 50)
        assert abs(trace[0, 1] - target) < .01
    assert raw[::10].shape[0] == len(native)
    native_box = np.repeat(box[:1], len(native), axis=0)
    native_box[:, 2, 2] = raw[::10, 3]
    _, initial_cell, start = read_dump(directory / "initial.dump")
    np.testing.assert_allclose(initial_cell[0], box[0], rtol=0., atol=1e-11)
    np.testing.assert_allclose(native_box[0], box[0], rtol=0., atol=1e-11)
    dx = native[0, :, :3] - lmp[0, :, :3]
    lengths = np.diag(box[0])
    dx -= np.rint(dx / lengths) * lengths
    dv = native[0, :, 3:] - lmp[0, :, 3:6] / 1000
    assert np.max(abs(dx)) < 1e-11 and np.max(abs(dv)) < 1e-11
    np.testing.assert_allclose(lmp[0, :, 3:6], start[0, :, 3:6], rtol=0., atol=1e-10)
    errors = [check_temperature(native[:, :, 3:], a[::2, 1]),
              check_temperature(lmp[:, :, 3:6] / 1000, b[::2, 1])]
    checks = np.unique([0, len(lmp)//2, len(lmp)-1])
    cross = compute_crystallinity(lmp[checks, :, :3], box[checks], 3.6)
    np.testing.assert_array_equal(cross["solid_bonds"], lmp[checks, :, 6])
    bonds = compute_crystallinity(native[:, :, :3], native_box, 3.6)["solid_bonds"]
    np.testing.assert_array_equal(bonds[0], lmp[0, :, 6])
    phase = (interface_counts(native, native_box, bonds),
             interface_counts(lmp, box, lmp[:, :, 6]))
    diagnostics = dict(
        max_initial_dx_A=abs(dx).max(), max_initial_dv_A_fs=abs(dv).max(),
        max_temperature_error_K=dict(zip(ENGINES, errors)),
        bond_checks=int(cross["solid_bonds"].size), bond_mismatches=0,
        initial_E_eV_atom=b[0, 2]/len(dx),
        initial_E_difference_meV_atom=1000*(a[0, 2]-b[0, 2])/len(dx),
        full_steps=dict(canvas=int(raw[-1, 0]), lammps=int(b[-1, 0])),
    )
    pressures = (native_pressures(native, native_box), thermo[::2, 5:8] * 1e-4)
    for name, data, history, pressure in zip(ENGINES, (a, b), phase, pressures):
        np.savetxt(directory / (name + "_thermal.dat"),
                   np.c_[data[:, 0]*.002, data[:, 1:]],
                   header="time_ps T_K extended_energy_eV")
        np.savetxt(directory / (name + "_phase.dat"), np.c_[history, pressure],
                   header="time_ps solid_fraction two_interfaces Pxx Pyy Pzz (GPa)")
        lost = np.flatnonzero(history[:, 2] == 0)
        visible = np.flatnonzero(history[:, 2] == 1)
        assert history[0, 2] == 1
        late = history[:, 0] > history[-1, 0]/2
        diagnostics[name] = dict(
            frames=len(history), resolved=int(history[:, 2].sum()),
            solid_min=history[:, 1].min(), solid_max=history[:, 1].max(),
            first_unresolved_ps=history[lost[0], 0] if len(lost) else None,
            last_resolved_ps=history[visible[-1], 0],
            tail_pressure_GPa=pressure[late].mean(axis=0).tolist(),
            energy_span_meV_atom=1000*np.ptp(data[:, 2])/len(dx),
        )
    save(directory / "checks.json", diagnostics)


def summarize(root):
    """Use equal durations within each comparison and keep block sensitivity."""
    traces, phases = {}, {}
    for t in TARGETS:
        for name in ENGINES:
            case = root / f"{t}K"
            traces[t, name] = np.loadtxt(case / (name + "_thermal.dat"))
            phases[t, name] = np.loadtxt(case / (name + "_phase.dat"))
    ends = {name: min(len(traces[t, name]) for t in TARGETS) - 1 for name in ENGINES}
    results = {}
    for stop in sorted(set(ends.values())):
        for name in ENGINES:
            if stop > ends[name]:
                continue
            rows = {}
            for t in TARGETS:
                temp = traces[t, name][:stop+1, 1]
                i = np.arange(stop+1)
                late = temp[2*i > stop]
                last = temp[4*i > 3*stop]
                penultimate = temp[(2*i > stop) & (4*i <= 3*stop)]
                states = phases[t, name][:stop//2+1]
                frac = states[:, 1]
                rows[t] = dict(intact=bool(states[:, 2].all()),
                               mean_K=late.mean(), Q3_K=penultimate.mean(),
                               Q4_K=last.mean(), first_solid=frac[0],
                               tail_solid=frac[4*np.arange(len(frac)) > stop].mean())
            summary = dict(engine=name, end_ps=stop/10, by_target=rows)
            for field in ("mean_K", "Q3_K", "Q4_K"):
                summary["spread_" + field] = np.ptp([r[field] for r in rows.values()])
            results[f"{name}_{stop/10}ps"] = summary
    save(root / "summary.json", results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    out = Path(sys.argv[1]).resolve()
    with ProcessPoolExecutor(max_workers=3) as pool:
        checks = [pool.submit(pair, out / f"{t}K", t) for t in TARGETS]
        for t, check in zip(TARGETS, checks):
            check.result()
            print("Checked", t, flush=True)
    summarize(out)
