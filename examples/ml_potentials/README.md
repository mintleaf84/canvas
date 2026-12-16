# Single-point ML potential example

Use an environment containing CANVAS, ASE, and a compatible provider
with its inference dependencies. The example uses CHGNet 0.4.2 and its
bundled 0.3.0 weights. Copy this directory to a writable location and
run the following commands there.

```sh
python - <<'PY'
from pathlib import Path
from shutil import copyfile
import chgnet

folder = Path(chgnet.__file__).parent / "pretrained" / "0.3.0"
checkpoint, = folder.glob("*.pth.tar")
copyfile(checkpoint, "Si.chgnet")
PY
canvas --run task.in --result-file result.json
```

Expect a successful receipt and about −10.59039 eV per two-atom cell under
`data.tasks[0].scalars.energy`. The archive at `data.array_file` holds
`0_forces` (eV/Å) and `0_stress` (eV/Å³). This is a distorted Si cell.
Do not interpret the total as a cohesive energy.

The equivalent JSON and direct CLI calls are

```sh
canvas --run task.json --result-file json-result.json
canvas --task single_point --input-structure POSCAR \
  --potential-type chgnet --potential-file Si.chgnet --result-file cli-result.json
```

For MCP, use the contents of `task.json` as the `request` argument to
`execute_request` in a workspace authorized for `single_point`. Install
dependencies into the worker environment. Keep the POSCAR and trusted
checkpoint inside its root. The Python equivalent is

```python
from canvas import Structure
from canvas.potentials import get_potential

potential = get_potential("chgnet", model_path="Si.chgnet")
energy, forces, stress = potential.compute(Structure.from_poscar("POSCAR"))
```

To switch models, change both potential fields. Keep the original
DeepMD extension. See [supported checkpoints](../../src/potentials/README.md#optional-ml-checkpoints).
