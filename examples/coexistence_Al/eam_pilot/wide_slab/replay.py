"""Check the common Al geometry and replay the first 0.2 ps in CANVAS."""

from itertools import islice
import os
from pathlib import Path
import sys
import time

import numpy as np

from canvas.core.structure import Structure
from canvas.md.nph import ParrinelloRahmanNPH
from canvas.potentials.eam import EAMPotential

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paired import compare, read_dump, write


def replay(root):
    """Use the actual step-zero LAMMPS state, including its velocity scale."""
    potential = Path(os.environ["POT"]).resolve()
    model = EAMPotential(potential)
    start = time.monotonic()
    for target in (900, 930, 960):
        case = root / f"{target}K"
        first = case / "release.dump"
        with (case / "nph.dump").open() as stream:
            first.write_text("".join(islice(stream, 2880 + 9)))
        steps, cells, frames = read_dump(first)
        assert steps.tolist() == [0]
        cell = cells[0]
        xyz = frames[0, :, :3] % np.diag(cell)
        species = ["Al"] * len(xyz)
        if target == 900:
            test = compare(Path(os.environ["LM"]), root, "static", potential,
                           "eam/fs", cell, xyz / np.diag(cell), species)
            write(root / "static.json", test)
            assert test["energy_ev_per_atom_error"] < 1e-9
            assert test["max_force_ev_per_angstrom_error"] < 1e-8
            assert test["max_stress_ev_per_angstrom3_error"] < 1e-9
        state = Structure(cell, species, xyz, coords_are_cartesian=True,
                          backend="native")
        state.velocities = frames[0, :, 3:6] / 1000
        md = ParrinelloRahmanNPH(state, model, timestep_fs=2., pressure_gpa=0.,
                                 taup_fs=800., reference_temperature_k=930.,
                                 cell_mode="normal")
        trace = []

        def record(step):
            trace.append([step.step_count, step.get_temperature(),
                          step.get_conserved_quantity(), step.cell[2, 2]])

        md.attach(record, 10)
        md.run(100)
        np.savetxt(case / "replay.dat", trace, header="step T_K E_ext_eV Lz_A")
        np.savez(case / "replay.npz", positions=md.positions, cell=md.cell,
                 velocities=md.velocities)
        print(target, trace[-1], time.monotonic() - start, flush=True)


if __name__ == "__main__":
    replay(Path(sys.argv[1]).resolve())
