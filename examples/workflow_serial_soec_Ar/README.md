# workflow_serial_soec_Ar

```text
initial -> relax -> SOEC
```

Fixed-cell ionic relaxation precedes a relaxed-ion stress/strain sweep.
There are four nonzero strains per mode. This is an elastic-response workflow
test at the supplied cell volume, not a zero-pressure experimental benchmark.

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
benchmark/workflow_examples/workflow_serial_soec_Ar/python;
JSON outputs use the sibling json
folder. Explicit --output-dir overrides the Python destination.

The complete serial workflow also has a native task list:

```sh
canvas task.in --validate-only
canvas task.in
```

The declaration is task_type = relax, soec. Native output/checkpoint
layout differs from formal JSON workflow state, while the scientific inputs
and numerical results are equivalent. Native files use the sibling task_in
folder. Run this command from the example directory because task.in paths are
relative to the current working directory.

To verify parameters or execute invocation comparisons from examples/:

```sh
python verify_workflows.py --case workflow_serial_soec_Ar
python verify_workflows.py --case workflow_serial_soec_Ar --compare
```

Verification keeps all logs, snapshots and reports under benchmark/.
PLOT.in controls PDF style; enabled native plots remain one property per file.
