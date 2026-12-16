"""Check tiny-strain LAMMPS stress derivatives without energy subtraction."""

import json
import os
from pathlib import Path
import subprocess

import numpy as np

from elastic import moduli

# The first two groups of six deformations in fine/elastic.in have h and 2h.
# Use the same 4x4x4 box as the energy test, retaining the first group only.
commands = Path("elastic.in").read_text().split("clear\n")[1:8]
commands = ["clear\n" + c.split('print "')[0] +
            'print "$(pxx:%.17g) $(pyy:%.17g) $(pxy:%.17g)" append stress.dat\n'
            for c in commands]
Path("stress.in").write_text("".join(commands))
Path("stress.dat").write_text("")
with open("stress.log", "w") as log:
    subprocess.run([os.environ["LM"], "-in", "stress.in", "-log", "none"],
                   stdout=log, stderr=subprocess.STDOUT, check=True)
pressure = np.loadtxt("stress.dat")
# LAMMPS reports compression-positive pressure in bar.
d = (pressure[1:4] - pressure[4:7]) * 1e-4 / (2 * .00002)
result = moduli(d[0, 0], d[0, 1], d[2, 2])
canvas = json.loads(Path("verified.json").read_text())["canvas"]
for key, value in result.items():
    assert abs(value - canvas[key]) < .01
Path("stress.json").write_text(json.dumps(result, indent=2) + "\n")
