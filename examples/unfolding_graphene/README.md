# unfolding_graphene

Representative CANVAS calculation example with three equivalent input formats.

Place the MACE-MH-1 checkpoint at `../../models/mace-mh-1.model`.
This case uses the `omat_pbe` head. It relaxes the two
periodic axes and ions before building the 18-atom motif and 162-atom
displacement cell. For this free sheet, inspect the stress and lattice in
the relaxation report before interpreting the stress-free spectrum.
Use the signed frequencies and weights in `calculation_phonon_localization.npz`
to check the ZA branch. A negative plotting-grid endpoint alone does not
indicate an imaginary mode. For imposed strain use positions-only relaxation
and simple ASR instead.

The example uses conservative tetrahedron DOS bins. The carbon DOS
integrates to six states per host cell. The 12×12×1 demonstration mesh
is intended for normalization checks. Refine it for resolved peak shapes.

Run from this directory:

```sh
python run.py --check
python run.py
python run.py --format input
python run.py --format json
python run.py --compare --output-dir ../../benchmark/example_comparison/unfolding_graphene
```

Python declares the parameters in `CONFIG`; input and JSON read their
respective decks. The same native task schemas and engines are used.
The example adapter explicitly handles multi-stage dependencies.

Available cases:

- `run.py` / `task.in` / `task.json`: Check projection weight sums and recovery of primitive branches for a pristine repeated crystal.

## Reference and validation

Check projection weight sums and recovery of primitive branches for a pristine repeated crystal.

No direct experimental scalar comparison is implemented for this workflow. The checks below are validation guidance, not an executed scientific certification.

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
