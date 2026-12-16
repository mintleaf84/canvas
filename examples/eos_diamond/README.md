# eos_diamond

Representative CANVAS calculation example with three equivalent input formats.

Run from this directory:

```sh
python run.py --validate-only
python run.py
python run.py --format input
python run.py --format json
python run.py --compare --output-dir ../../benchmark/example_comparison/eos_diamond
```

Python declares the parameters in `CONFIG`; input and JSON read their
respective decks. The same native task schemas and engines are used.
The example adapter explicitly handles multi-stage dependencies.

Available cases:

- `run.py` / `task.in` / `task.json`: 

## Reference and validation

Diamond isothermal bulk modulus

Static 0 K EOS B0 is compared with a room-temperature isothermal experimental benchmark. Vibrational/thermal corrections are not included, so the printed difference is a model comparison.

Experimental data or explicitly labelled validation guidance: `reference.json`.
Python execution prints experimental comparisons where provided; other cases print validation guidance.
Experimental differences are model diagnostics, not algorithm pass/fail criteria.
Default generated outputs are stored under `benchmark/example_outputs/`.
Execution defaults preserve serial evaluation and existing CPU threading.
Set cpu_threads in the execution section to limit numerical CPU threads.
num_workers/inference_batch above one support only FD phonon, QHA and unfolding.
TDEP and all other branches require both values to remain one.
GPU runs require num_workers=1; MACE force batching uses inference_batch.
- [Properties of diamond under hydrostatic pressures up to 140 GPa](https://doi.org/10.1038/nmat831)

Use `--model /absolute/path/to/model.model` and `--device cpu` for
explicit runtime overrides. Missing model files stop execution.
No checkpoint is downloaded, and no model is replaced by a toy potential.

Single-task native decks can be launched through `canvas task.in` or
`canvas task.json` after an editable installation. Workflow decks contain
`[workflow]` / `[job.*]` sections and require this example adapter; they
are not standard single-task CANVAS input files.

All extensive quantities retain the declared reference cell. Matching
invocation formats is not a convergence test or experimental validation.
