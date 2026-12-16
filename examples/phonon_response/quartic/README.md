# Si with a controlled quartic spring

Use the Si transport inputs and fc4.npz in this folder. The spring is
$20 [u_{Bx}(-a_1)-u_{Ax}(0)]^4/24$ eV per cell with displacements in Å.
This single bond is an artificial perturbation. Keep the explicit
3 × 2 × 1 mesh, Gaussian width 1 THz and boundary path 100 nm for this
check. Choose `bte_solver=rta` when `input_fc4_file` is present.
In `sample_four_phonon.dat` the maximum of the Gamma4 column should be
about 0.0002071753 THz. Check the channel sum row by row.
See [IFC4 layout and limits](../../../src/anharmonic/README.md#small-mesh-four-phonon-rta).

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
  --anharmonic.qpoint-mesh '[3, 2, 1]' \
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
  --anharmonic.smearing-width 1.0 \
  --anharmonic.integration-method gaussian \
  --anharmonic.isotope-scattering false \
  --anharmonic.bte-solver rta \
  --anharmonic.bte-tolerance 1e-10 \
  --anharmonic.bte-max-iterations 300 \
  --anharmonic.transport-direction '[1.0, 2.0, 3.0]' \
  --anharmonic.input-fc4-file fc4.npz \
  --anharmonic.boundary-mfp-nm 100.0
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
