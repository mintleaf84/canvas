"""Gate two-phase NPH trials on static agreement and a common initial state."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from canvas.core.structure import Structure
from canvas.md.nph import ParrinelloRahmanNPH
from canvas.potentials.eam import EAMPotential

HERE = Path(__file__).resolve().parent
BENCH = HERE.parents[2] / "benchmark"
sys.path[:0] = [str(BENCH / "eam_lammps"), str(BENCH / "coexistence")]
from compare import compare
from compare_lammps import read_dump


def write(name, data):
    Path(name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def main(deadline=None):
    binary, potential = (Path(os.environ[k]).resolve() for k in ("LM", "POT"))
    if deadline is None:
        deadline = int(Path("start.unix").read_text()) + 885
    _, cells, frames = read_dump(Path("initial.dump"))
    positions = frames[0, :, :3] % np.diag(cells[0])
    species = ["Al"] * len(positions)
    slab = Structure(cells[0], species, positions, coords_are_cartesian=True,
                     backend="native")
    slab.velocities = frames[0, :, 3:] / 1000
    model = EAMPotential(potential)
    test = compare(binary, Path.cwd(), "mixed", potential, "eam/fs",
                   cells[0], positions / np.diag(cells[0]), species)
    test.update(initial_sha256=hashlib.sha256(Path("initial.dump").read_bytes())
                .hexdigest(), mass=float(slab.masses[0]))
    write("single.json", test)
    print(test, flush=True)
    assert test["energy_ev_per_atom_error"] < 1e-9
    assert test["max_force_ev_per_angstrom_error"] < 1e-8
    assert test["max_stress_ev_per_angstrom3_error"] < 1e-9
    engine = ParrinelloRahmanNPH(slab, model, timestep_fs=2., pressure_gpa=0.,
                                 taup_fs=800., reference_temperature_k=930.,
                                 cell_mode="normal")
    remaining = int(deadline - time.time())
    assert remaining > 10
    timeout = time.strftime("%H:%M:%S", time.gmtime(remaining))
    cmd = [str(binary), "-in", str(HERE / "nph.in"), "-log", "none",
           "-var", "pot", str(potential), "-var", "limit", timeout]
    with open("nph.log", "w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    start = time.time()
    snapshots, thermo = [], []

    def record(s):
        thermo.append([s.step_count, s.get_temperature(),
                       s.get_conserved_quantity(), s.cell[2, 2]])
        if s.step_count % 100 == 0:
            snapshots.append(np.column_stack((s.positions, s.velocities)))

    engine.attach(record, 10)
    while engine.step_count < 20000 and time.time() < deadline - 10:
        if proc.poll() not in (None, 0):
            raise RuntimeError("Check nph.log for the LAMMPS failure.")
        engine.run(10)
        elapsed = time.time() - start
        if engine.step_count % 100 == 0 or engine.step_count == 10:
            np.savez("canvas.npz", thermo=thermo, frames=snapshots)
            print(engine.step_count, elapsed, thermo[-1], flush=True)
        if time.time() + 15 * elapsed / engine.step_count >= deadline:
            break
    np.savez("canvas.npz", thermo=thermo, frames=snapshots)
    write("native.json", dict(steps=engine.step_count, seconds=time.time()-start))
    assert proc.wait() == 0


if __name__ == "__main__":
    main()
