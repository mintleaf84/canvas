# Formal Ar workflow

`workflow.json` runs LJ relaxation, then NVE dynamics and supercell construction
as independent branches. A vacancy edit depends on the supercell. Each node
has an isolated process, native engine checkpoint, log and immutable outputs.
The 32-atom cell and ten MD steps demonstrate orchestration, not converged
thermodynamics or experimental agreement.

```sh
canvas --run workflow.json --validate-only
canvas --run workflow.json
canvas --run workflow.json --resume
python run.py
canvas nested.json --validate-only
canvas nested.json
```

`run.py` executes the same JSON definition through `WorkflowEngine`.
`nested.json` calls `edit_child.json` as a subworkflow, then constructs a supercell.
Python and JSON write to separate subdirectories of
`benchmark/workflow_examples/workflow_Ar/`. The nested JSON example has its
own output directory under `benchmark/workflow_Ar_nested/`. No model checkpoint or download is required. The 5 Angstrom LJ cutoff is below
half the 10.5 Angstrom box length, avoiding minimum-image boundary ambiguity.

This branched example supplies Python and JSON only. A complete equivalent
serial task list is provided separately in `../workflow_serial_md_Ar/task.in`.
The earlier partial task.in was removed to avoid suggesting that it represented
the parallel editing branch.

For batch candidate evaluation, use a map node with `inputs.items` referring
to `@search.candidates`, a child workflow declaring a structure input, and an
explicit CPU allocation. Each collection item executes an independent instance.
See `src/workflow/README.md` for the full format and recovery semantics.
