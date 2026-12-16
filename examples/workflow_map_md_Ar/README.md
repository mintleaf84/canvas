# workflow_map_md_Ar

```text
initial -----------+
  \-> 1% expansion +-> collect -> map: relax -> MD
                                (one child per cell)
```

A reference cell and a cell expanded by 1% along every axis feed two child
workflows. Each child runs relaxation before MD. Both must succeed. Candidate
metrics describe the static relaxed geometry before MD; the structure output
is the final MD snapshot. Each child owns its logs, state and native outputs.

All inputs are local. The 32-atom Ar cell uses the analytic Lennard-Jones
potential (epsilon=0.01032 eV, sigma=3.405 Angstrom, cutoff=5.0 Angstrom).
The cutoff is below half the shortest box length, including the strained cell.
These short runs test orchestration, structure inheritance and invocation
consistency. They do not establish thermal equilibrium or research convergence.

Run from this directory:

```sh
python run.py --validate-only
python run.py
canvas --run workflow.json --validate-only
canvas --run workflow.json
canvas --run workflow.json --resume
canvas --workflow-status workflow.json
```

Python contains its own CONFIG dictionary and does not read workflow.json.
Both definitions carry identical scientific settings. Python outputs go under
benchmark/workflow_examples/workflow_map_md_Ar/python;
JSON outputs use the sibling json
folder. Explicit --output-dir overrides the Python destination.

Only Python and JSON are supplied: task.in cannot represent this topology.

To verify parameters or execute invocation comparisons from examples/:

```sh
python verify_workflows.py --case workflow_map_md_Ar
python verify_workflows.py --case workflow_map_md_Ar --compare
```

Verification keeps all logs, snapshots and reports under benchmark/.
PLOT.in controls PDF style; enabled native plots remain one property per file.
