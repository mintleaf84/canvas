"""Cross-check FCC Al SOEC against independent LAMMPS energy curvatures."""

import json
import os
from pathlib import Path
import subprocess

import numpy as np
from scipy.optimize import brentq

from canvas.constants import EV_PER_ANGSTROM_CUBED_TO_GPA
from canvas.core.structure import Structure
from canvas.potentials.eam import EAMPotential
from canvas.soec.engine import SOECEngine

POT = Path(os.environ["POT"]).resolve()
FCC = np.array([[0., 0., 0.], [0., .5, .5], [.5, 0., .5], [.5, .5, 0.]])


def structure(a):
    return Structure(a * np.eye(3), ["Al"] * 4, FCC, backend="native")


def moduli(c11, c12, c44):
    return dict(C11=c11, C12=c12, C44=c44, B=(c11 + 2 * c12) / 3)


def lammps(a, strains=(.00025, .0005, .001)):
    """Fit uniaxial, volume and engineering shear energies independently."""
    lines = []
    states = [(0., 0., 0., 0.)]
    for h in strains:
        for x in (-h, h):
            states.extend([(x, 0., 0., 0.), (x, x, x, 0.), (0., 0., 0., x)])
    for i, (xx, yy, zz, xy) in enumerate(states):
        lengths = 4 * a * (1 + np.array([xx, yy, zz]))
        lines.extend([
            "clear", "units metal", "atom_style atomic", f"lattice fcc {a}",
            "region box block 0 4 0 4 0 4", "create_box 1 box",
            "create_atoms 1 box", "change_box all triclinic",
            f"change_box all x final 0 {lengths[0]} y final 0 {lengths[1]} "
            f"z final 0 {lengths[2]} xy final {xy*4*a} remap units box",
            "pair_style eam/fs", f'pair_coeff * * "{POT}" Al',
            "thermo_style custom step pe press", "run 0",
            f'print "{i} $(pe/atoms:%.17g) $(press:%.17g)" append energies.dat',
        ])
    Path("elastic.in").write_text("\n".join(lines) + "\n")
    Path("energies.dat").write_text("")
    with open("elastic-lmp.log", "w") as log:
        subprocess.run([os.environ["LM"], "-in", "elastic.in", "-log", "none"],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    data = np.loadtxt("energies.dat")
    delta = (data[1:, 1] - data[0, 1]).reshape(-1, 2, 3).sum(axis=1)
    result = {}
    for h, energy in zip(strains, delta):
        c11, nine_b, c44 = energy * EV_PER_ANGSTROM_CUBED_TO_GPA / (a**3/4*h**2)
        result[str(h)] = moduli(c11, (nine_b/3 - c11)/2, c44)
    return result, data[0, 1], data[0, 2]


if __name__ == "__main__":
    model = EAMPotential(POT)
    a = brentq(lambda x: model.compute(structure(x))[2].trace(), 4., 4.1)
    ref, e, p = lammps(a)
    result = dict(a_A=a, lammps_eV_atom=e, lammps_pressure_bar=p,
                  canvas_eV_atom=model.compute(structure(a))[0]/4,
                  lammps_GPa=ref, canvas_GPa={})
    for h in (.0005, .001):
        params = dict(soec_method="stress", relax_atoms=False, auto_relax=False,
                      strain_range=h, num_points=5, output_prefix=f"fcc_{h}",
                      checkpoint_file=f"check_{h}.json")
        c = SOECEngine(structure(a), model, params).run().stiffness_matrix
        result["canvas_GPa"][str(h)] = moduli(c[0, 0], c[0, 1], c[3, 3])
    Path("elastic.json").write_text(json.dumps(result, indent=2) + "\n")
