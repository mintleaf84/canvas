# qha_Al

Representative CANVAS calculation example with three equivalent input formats.

Run from this directory:

```sh
python run.py --validate-only
python run.py
python run.py --format input
python run.py --format json
python run.py --compare --output-dir ../../benchmark/example_comparison/qha_Al
```

Python declares the parameters in `CONFIG`; input and JSON read their
respective decks. The same native task schemas and engines are used.
The example adapter explicitly handles multi-stage dependencies.

Available cases:

- `run.py` / `task.in` / `task.json`: Semiconductor and metal provide distinct experimental heat-capacity checks. Supercell, mesh and volume-window convergence must be assessed for research.

## Reference and validation

Constant-pressure heat capacity of solid Al

Compare QHA Cp per mole of atoms with the NIST total solid Cp at 1 bar. QHA uses harmonic phonons at changing volume; electronic and explicit anharmonic contributions are not added or fitted to experiment.

Experimental data or explicitly labelled validation guidance: `reference.json`.
Python execution prints experimental comparisons where provided; other cases print validation guidance.
Experimental differences are model diagnostics, not algorithm pass/fail criteria.
Default generated outputs are stored under `benchmark/example_outputs/`.
Execution defaults preserve serial evaluation and existing CPU threading.
Set cpu_threads in the execution section to limit numerical CPU threads.
num_workers/inference_batch above one support only FD phonon, QHA and unfolding.
TDEP and all other branches require both values to remain one.
GPU runs require num_workers=1; MACE force batching uses inference_batch.
- [NIST Chemistry WebBook: solid-phase heat capacity](https://webbook.nist.gov/cgi/cbook.cgi?ID=C7429905&Mask=2)

Use `--model /absolute/path/to/model.model` and `--device cpu` for
explicit runtime overrides. Missing model files stop execution.
No checkpoint is downloaded, and no model is replaced by a toy potential.

Single-task native decks can be launched through `canvas task.in` or
`canvas task.json` after an editable installation. Workflow decks contain
`[workflow]` / `[job.*]` sections and require this example adapter; they
are not standard single-task CANVAS input files.

All extensive quantities retain the declared reference cell. Matching
invocation formats is not a convergence test or experimental validation.
