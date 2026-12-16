"""Generate controlled FCC Ar mode records, not equilibrated production MD."""

import json
from pathlib import Path

import numpy as np

from canvas import Structure
from canvas.constants import AMU_TO_EV_FS2_PER_ANG2
from canvas.phonon import PhononEngine
from canvas.phonon.tdep import TDEPEngine
from canvas.potentials.lennard_jones import LennardJonesPotential

params = json.loads(Path("task.json").read_text())["phonon"]
engine = PhononEngine(
    Structure.from_poscar("POSCAR"), LennardJonesPotential(cutoff=4.25), params
)
fc = engine.extract_ifc()
sc = fc.supercell
# Use the full supercell Hessian for real standing-wave coordinates.
matrix = TDEPEngine(
    fc.primitive, engine.potential, [3] * 3, baseline_fc=fc
)._expand_ifc(fc.ifc)

rng = np.random.default_rng(125)
values, basis = np.linalg.eigh(matrix)
m = sc.masses[0] * AMU_TO_EV_FS2_PER_ANG2
n, dt = 512, 40.0
x, v, f = [], [], []
for scale in [1.0, 0.97]:
    # Small random frequency splitting avoids fitting a single symmetry direction.
    omega = scale * np.sqrt(values[3:] / m) * rng.uniform(0.99, 1.01, len(values) - 3)
    phase = np.outer(np.arange(n) * dt, omega) + rng.uniform(0, 2 * np.pi, len(omega))
    u = 0.02 * np.cos(phase) @ basis[:, 3:].T
    x.append(u.reshape(n, -1, 3) + sc.cartesian_coords)
    v.append(((-0.02 * omega * np.sin(phase)) @ basis[:, 3:].T).reshape(n, -1, 3))
    f.append((-(scale**2) * u @ matrix).reshape(n, -1, 3))
np.savez(
    "trajectory.npz",
    positions=x,
    velocities=v,
    forces=f,
    temperatures=[5.0, 10.0],
    timestep_fs=dt,
    cell=sc.lattice,
    elements=sc.elements,
)
