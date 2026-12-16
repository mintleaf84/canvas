"""Compare two-phase temperatures, conserved energies and local order offline."""

import json
import os
from pathlib import Path
import sys

import numpy as np

from canvas.coexistence.analysis import measure_velocity
from canvas.constants import EV_PER_ANGSTROM_CUBED_TO_GPA
from canvas.core.structure import Structure
from canvas.md.nph import ParrinelloRahmanNPH
from canvas.md.ordering import compute_crystallinity
from canvas.potentials.eam import EAMPotential

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "benchmark/coexistence"))
from compare_lammps import read_dump


def save(name, data):
    Path(name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def native_pressures(frames, cells):
    """Re-evaluate pressure on saved frames, without integrating the dynamics."""
    model = EAMPotential(Path(os.environ["POT"]))
    values = []
    for frame, cell in zip(frames, cells):
        state = Structure(cell, ["Al"] * len(frame), frame[:, :3],
                          coords_are_cartesian=True, backend="native")
        state.velocities = frame[:, 3:]
        md = ParrinelloRahmanNPH(state, model, timestep_fs=2., cell_mode="normal")
        md.compute_forces()
        p = md.get_pressure_tensor_ev_ang3() * EV_PER_ANGSTROM_CUBED_TO_GPA
        values.append(np.diag(p))
    return np.array(values)


def assess(key, thermo, coords, cells, pressure):
    """Report averages over the last half and four successive tail blocks."""
    steps, temperature, conserved = thermo.T
    np.testing.assert_array_equal(steps, np.arange(len(steps)) * 50)
    times = steps * .002
    t = np.arange(len(coords)) * .2
    assert t[-1] <= times[-1] + 1e-9 and times[-1] - t[-1] < .2
    fit = measure_velocity(t * 1000, coords, cells, 3.6, [t[-1]/2, t[-1]], 48, .5)
    save(key + "_interfaces.json", fit)
    fraction = np.array(fit["solid_fraction"])
    tail = times > times[-1] / 2
    late = t > times[-1] / 2
    np.savetxt(key + "_thermal.dat", np.c_[times, temperature, conserved],
               header="time_ps temperature_K conserved_eV")
    np.savetxt(key + "_phases.dat", np.c_[t, fraction, pressure],
               header="time_ps fraction_solid Pxx_GPa Pyy_GPa Pzz_GPa")
    return dict(
        duration_ps=times[-1], tail_start_ps=times[-1]/2,
        tail_mean_K=temperature[tail].mean(),
        tail_quarter_means_K=[a.mean() for a in np.array_split(temperature[tail], 4)],
        tail_solid_mean=fraction[late].mean(),
        solid_range=[fraction.min(), fraction.max()],
        tail_pressure_xyz_GPa=pressure[late].mean(axis=0).tolist(),
        extended_energy_span_meV_atom=np.ptp(conserved) * 1000 / coords.shape[1],
        valid_frames=fit["valid_frames"], total_frames=len(t),
        stationarity=fit["stationarity_status"], stop_reason=fit["stop_reason"],
    )


def check_temperature(frames, logged):
    """Reconstruct kinetic temperatures in SI units with three COM modes removed."""
    v = frames * 1e5
    mass_kg = 26.981538 * 1.66053906660e-27
    k_b = 1.380649e-23
    degrees = 3 * (v.shape[1] - 1)
    temperatures = mass_kg * np.sum(v**2, axis=(1, 2)) / (degrees * k_b)
    delta = abs(temperatures - logged)
    assert delta.max() < .01
    return delta.max()


def main():
    steps, box, lmp = read_dump(Path("nph.dump"))
    np.testing.assert_array_equal(steps, np.arange(len(steps)) * 100)
    with np.load("canvas.npz") as data:
        raw, native = data["thermo"], data["frames"]
    a = raw[::5, :3]
    cells = np.repeat(box[:1], len(native), axis=0)
    cells[:, 2, 2] = raw[::10, 3]
    np.testing.assert_allclose(cells[0], box[0], rtol=0., atol=1e-11)
    dx = native[0, :, :3] - lmp[0, :, :3]
    lengths = np.diag(box[0])
    dx -= np.rint(dx / lengths) * lengths
    dv = native[0, :, 3:] - lmp[0, :, 3:6] / 1000
    assert np.max(abs(dx)) < 1e-11 and np.max(abs(dv)) < 1e-11
    logs = [s.split() for s in Path("nph.log").read_text().splitlines()]
    thermo = np.array([row for row in logs if len(row) == 11 and row[0].isdigit()],
                      dtype=float)
    b = thermo[:, [0, 1, 10]]
    assert abs(a[0, 1] - b[0, 1]) < .01
    count = min(len(a), len(b))
    both = np.c_[a[:count, 0] * .002, a[:count, 1], b[:count, 1]]
    np.savetxt("matched.dat", both, header="time_ps canvas_K lammps_K")
    checks = np.unique([0, len(steps)//2, len(steps)-1])
    order = compute_crystallinity(lmp[checks, :, :3], box[checks], 3.6)
    mismatches = int(np.count_nonzero(order["solid_bonds"] != lmp[checks, :, 6]))
    assert mismatches == 0
    report = dict(max_initial_dx_A=abs(dx).max(), max_initial_dv_A_fs=abs(dv).max(),
                  q6_mismatches=mismatches, q6_checks=int(order["solid_bonds"].size),
                  matched_ps=both[-1, 0], matched_means_K=both[:, 1:].mean(0).tolist())
    report["max_temperature_error_K"] = dict(
        canvas=check_temperature(native[:, :, 3:], a[::2, 1]),
        lammps=check_temperature(lmp[:, :, 3:6] / 1000, b[::2, 1]),
    )
    pressure = native_pressures(native, cells)
    report["canvas"] = assess("canvas", a, native[:, :, :3], cells, pressure)
    report["lammps"] = assess("lammps", b, lmp[:, :, :3], box, thermo[::2, 5:8]*1e-4)
    matches = np.array_equal(np.mean(lmp[:, :, 6] >= 7, axis=1),
                             np.loadtxt("lammps_phases.dat")[:, 1])
    assert matches
    report["q6_fraction_checks"] = len(steps)
    save("thermal.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
