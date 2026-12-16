# NaCl optical and inelastic lines

Use POSCAR, SPOSCAR, fc2.dat, BORN and raman.dat from this folder.
Check `sample_optical.dat` near 4.6164 THz. The three IR strengths sum
to 0.2541111 e²/u. `sample_inelastic.dat` contains twelve lines from
two full Q triples. See `sample_response.npz` for tensors and `sample_ir.pdf`,
`sample_raman.pdf`, `sample_ins.pdf` and `sample_ixs.pdf` for spectra.

The seeded derivatives exercise Raman arithmetic only. They break the
crystal selection rules. Do not interpret a nonzero line as a physical
first-order Raman signal of ideal NaCl. Omit `raman_file` without suitable
derivatives. Supply the full BORN file for `calculate_ir`.
See [units and conventions](../../../src/phonon/README.md#optical-and-coherent-one-phonon-spectra).

## Run one of five equivalent entry points

Enter a fresh copy of this directory with CANVAS installed. The commands
share the output prefix `sample`. Use separate directories to keep each run.

```sh
canvas --run task.in
# JSON alternative
canvas --run task.json
# Direct flags
canvas --task phonon \
  --system.input-structure POSCAR \
  --system.pbc-dimension 3 \
  --phonon.output-prefix sample \
  --phonon.auto-relax false \
  --phonon.auto-kpath false \
  --phonon.input-fc-file fc2.dat \
  --phonon.ifc-supercell-file SPOSCAR \
  --phonon.supercell-matrix '[-2, 2, 2, 2, -2, 2, 2, 2, -2]' \
  --phonon.qpath-spacing 0.18 \
  --phonon.calculate-dos false \
  --phonon.nac-born-file BORN \
  --phonon.atomic-masses '[22.989769, 35.453]' \
  --phonon.calculate-ir true \
  --phonon.raman-file raman.dat \
  --phonon.laser-wavelength-nm 532.0 \
  --phonon.temperature-k 300.0 \
  --phonon.qpoint-mesh '[3, 3, 3]' \
  --phonon.scattering-qpoints '[1.12, 0.07, 0.03, 0.08, 1.16, 0.12]'
```

For Python import, run the following in that directory.

```python
import json
from pathlib import Path

from canvas import Structure
from canvas.phonon import PhononEngine

params = json.loads(Path("task.json").read_text())["phonon"]
result = PhononEngine(Structure.from_poscar("POSCAR"), None, params).run()
```

For MCP, start the stdio server in this directory.

```sh
canvas --mcp --root "$PWD" --allow-execute --allow-operation phonon
```

Initialize the MCP client, then call `execute_request` with the parsed
`task.json` object as the `request` argument.
