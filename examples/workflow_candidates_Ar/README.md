# Candidate-level workflow: periodic Ar

Three 32-atom periodic LJ inputs demonstrate actual candidate recovery and
selection: an FCC reference, a cell expanded by 12% along every lattice vector,
and a locally distorted FCC cell. All use the same composition, potential,
boundaries and target pressure. The cutoff is below half the smallest box.

The one-update, fixed-cell ionic optimization budget is intentionally too small
for the distorted input to converge. The two symmetric cells converge in their
fixed cells; this is not a claim that either has zero hydrostatic stress or is
a fully relaxed bulk phase. Energy ranking concerns these constrained geometries.
The expanded candidate is expected to exceed the 0.003 eV/atom energy window.
The retained candidate proceeds to a short NVE calculation. No experimental
transport or thermodynamic accuracy is inferred from five MD steps.

```sh
canvas --run workflow.json --validate-only
canvas --run workflow.json
canvas --workflow-status workflow.json
canvas --workflow-summary workflow.json
canvas --run workflow.json --resume
python run.py
```

Python and JSON write to separate subdirectories of
`benchmark/workflow_examples/workflow_candidates_Ar/`. Inspect summary.json and
summary.csv for success, failure, exclusion reasons and current energies.
Candidate reports include actual force residuals of the failed optimization.
Resume reuses successful candidates and retries failed ones. A partial-failure
map is reported as succeeded only because continue/minimum-success policies
explicitly allow it; its statistics and candidate rows still show the failure.

JSON is the complete definition; run.py executes the same definition. task.in
continues to support simple serial calculations and cannot encode this batch
failure policy and branching, so no misleading equivalent task.in is supplied.
