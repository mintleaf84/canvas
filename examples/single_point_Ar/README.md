# single_point_Ar

Representative CANVAS calculation example with three equivalent input formats.

Run from this directory:

```sh
python run.py --validate-only
python run.py
python run.py --format input
python run.py --format json
python run.py --compare --output-dir ../../benchmark/example_comparison/single_point_Ar
```

Python declares the parameters in `CONFIG`; input and JSON read their
respective decks. The same native task schemas and engines are used.
The example adapter explicitly handles multi-stage dependencies.

Available cases:

- `run.py` / `task.in` / `task.json`: Verify potential energy, forces, and stress for a single interacting pair.

## Reference and validation

Analytical shifted Lennard–Jones pair at 3.75 Å

For r = 3.75 Å, compare E with 4 ε [(σ/r)^12 − (σ/r)^6] minus its value at 5.5 Å. Forces are equal and opposite. The nearest periodic image is outside the cutoff.

Experimental data or explicitly labelled validation guidance: `reference.json`.
Python execution prints experimental comparisons where provided; other cases print validation guidance.
Experimental differences are model diagnostics, not algorithm pass/fail criteria.
Default generated outputs are stored under `benchmark/example_outputs/`.
Execution defaults preserve serial evaluation and existing CPU threading.
Set cpu_threads in the execution section to limit numerical CPU threads.
num_workers/inference_batch above one support only FD phonon, QHA and unfolding.
TDEP and all other branches require both values to remain one.
GPU runs require num_workers=1; MACE force batching uses inference_batch.

Use `--model /absolute/path/to/model.model` and `--device cpu` for
explicit runtime overrides. Missing model files stop execution.
No checkpoint is downloaded, and no model is replaced by a toy potential.

Single-task native decks can be launched through `canvas task.in` or
`canvas task.json` after an editable installation. Workflow decks contain
`[workflow]` / `[job.*]` sections and require this example adapter; they
are not standard single-task CANVAS input files.

All extensive quantities retain the declared reference cell. Matching
invocation formats is not a convergence test or experimental validation.
