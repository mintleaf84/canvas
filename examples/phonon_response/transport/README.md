# Si iterative directional transport

Use POSCAR, SPOSCAR, fc2.hdf5 and fc3.hdf5 from this folder.
The 3 × 3 × 3 Si Stillinger–Weber example uses Gaussian width 0.3 THz.
Check the residual in `sample_report.txt` against `bte_tolerance`.
For Cartesian [1,2,3], `sample_kappa_projected_mfp.dat` ends near
396.239565 W/(m K). Check individual signed contributions in
`sample_kappa_direction.dat`. Replace a zero direction with any finite
nonzero Cartesian vector. See [response paths](../../../src/anharmonic/README.md#directional-thermal-transport).

## Run one of five equivalent entry points

Enter a fresh copy of this directory with CANVAS installed. The commands
share the output prefix `sample`. Use separate directories to keep each run.

```sh
canvas --run task.in
# JSON alternative
canvas --run task.json
# Direct flags
canvas --task anharmonic \
  --system.input-structure POSCAR \
  --system.pbc-dimension 3 \
  --anharmonic.output-prefix sample \
  --anharmonic.supercell-matrix '[3, 3, 3]' \
  --anharmonic.auto-relax false \
  --anharmonic.symmetry-prec 1e-05 \
  --anharmonic.displacement-symmetry true \
  --anharmonic.calculate-scattering true \
  --anharmonic.qpoint-mesh '[3, 3, 3]' \
  --anharmonic.temperatures '[300.0]' \
  --anharmonic.qpoint-symmetry true \
  --anharmonic.triplet-symmetry true \
  --anharmonic.disp-step 0.0025 \
  --anharmonic.ifc2-disp 0.0025 \
  --anharmonic.scattering-memory-mb 64 \
  --anharmonic.input-fc2-file fc2.hdf5 \
  --anharmonic.input-fc3-file fc3.hdf5 \
  --anharmonic.fc2-supercell-file SPOSCAR \
  --anharmonic.fc3-supercell-file SPOSCAR \
  --anharmonic.pair-cutoff 2.6 \
  --anharmonic.smearing-width 0.3 \
  --anharmonic.integration-method gaussian \
  --anharmonic.isotope-scattering false \
  --anharmonic.bte-solver iterative \
  --anharmonic.bte-tolerance 1e-10 \
  --anharmonic.bte-max-iterations 300 \
  --anharmonic.transport-direction '[1.0, 2.0, 3.0]'
```

For Python import, run the following in that directory.

```python
import json
from pathlib import Path

from canvas import Structure
from canvas.anharmonic import AnharmonicEngine

params = json.loads(Path("task.json").read_text())["anharmonic"]
result = AnharmonicEngine(Structure.from_poscar("POSCAR"), None, params).run()
```

For MCP, start the stdio server in this directory.

```sh
canvas --mcp --root "$PWD" --allow-execute --allow-operation anharmonic
```

Initialize the MCP client, then call `execute_request` with the parsed
`task.json` object as the `request` argument.
