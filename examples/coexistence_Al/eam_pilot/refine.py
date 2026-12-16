"""Measure the small-strain limit using CANVAS SOEC and LAMMPS energies."""

import json
from pathlib import Path

from scipy.optimize import brentq

from elastic import EAMPotential, POT, SOECEngine, lammps, moduli, structure

model = EAMPotential(POT)
a = brentq(lambda x: model.compute(structure(x))[2].trace(), 4., 4.1)
ref, e, p = lammps(a, [.00002, .00004, .00008, .00016])
result = dict(a_A=a, lammps_eV_atom=e, lammps_pressure_bar=p,
              canvas_eV_atom=model.compute(structure(a))[0]/4,
              lammps_GPa=ref, canvas_GPa={})
for h in (.00002, .00004, .00008, .00016):
    params = dict(soec_method="stress", relax_atoms=False, auto_relax=False,
                  strain_range=h, num_points=5, output_prefix=f"fcc_{h}",
                  checkpoint_file=f"check_{h}.json")
    engine = SOECEngine(structure(a), model, params)
    c = engine._solve_stress_strain(structure(a), result["canvas_eV_atom"] * 4)[0]
    result["canvas_GPa"][str(h)] = moduli(c[0, 0], c[0, 1], c[3, 3])
Path("fine.json").write_text(json.dumps(result, indent=2) + "\n")
