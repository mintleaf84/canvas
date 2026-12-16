# workflow_mixed_md_Ar

```text
initial -> relax -> cold MD -> cold relax --+
                 \-> hot MD -> hot relax ---+-> collect
```

Each independent MD branch feeds its own geometry to a subsequent relaxation.
The collect node waits for both final relaxations and returns an ordered
collection. It does not average coordinates or merge atoms between structures.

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
benchmark/workflow_examples/workflow_mixed_md_Ar/python;
JSON outputs use the sibling json
folder. Explicit --output-dir overrides the Python destination.

Only Python and JSON are supplied: task.in cannot represent this topology.

To verify parameters or execute invocation comparisons from examples/:

```sh
python verify_workflows.py --case workflow_mixed_md_Ar
python verify_workflows.py --case workflow_mixed_md_Ar --compare
```

Verification keeps all logs, snapshots and reports under benchmark/.
PLOT.in controls PDF style; enabled native plots remain one property per file.
