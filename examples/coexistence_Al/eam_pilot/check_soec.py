"""Verify the converged elastic tensor with the public CANVAS solver."""

import json
from pathlib import Path

import numpy as np

from elastic import EAMPotential, POT, SOECEngine, moduli, structure

fine = json.loads(Path("fine.json").read_text())
params = dict(soec_method="stress", relax_atoms=False, auto_relax=False,
              strain_range=.00002, num_points=5, output_prefix="converged",
              checkpoint_file="check_final.json")
c = SOECEngine(structure(fine["a_A"]), EAMPotential(POT), params).run().stiffness_matrix
actual = moduli(c[0, 0], c[0, 1], c[3, 3])
nist = moduli(105.092, 59.463, 30.659)
ref = fine["lammps_GPa"]["2e-05"]
assert c[0, 0] > c[0, 1] and c[3, 3] > 0 and actual["B"] > 0
for name, x in actual.items():
    assert abs(x - fine["canvas_GPa"]["2e-05"][name]) < 1e-7
    assert abs(x - ref[name]) < .1
    assert abs(x - nist[name]) < .01
report = dict(canvas=actual, lammps=ref, nist=nist, units="GPa")
Path("verified.json").write_text(json.dumps(report, indent=2) + "\n")
