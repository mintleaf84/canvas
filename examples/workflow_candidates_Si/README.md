# Silicon search, relaxation, selection and properties

A native Crystor search generates up to three unique Si candidates from space
group 227, using conventional eight-atom cells. Every candidate is relaxed again
with stricter force/stress tolerances, then deduplicated and energy-ranked using
the newly evaluated native results. Up to two candidates within 0.05 eV/atom
proceed to phonons and elasticity. Small search budgets may yield only one
unique candidate or none; min_successful_items=1 makes an empty usable set an
explicit failure. Search completeness and physical convergence are not implied.

```sh
canvas --run workflow.json --validate-only
canvas --run workflow.json
canvas --workflow-status workflow.json --json
canvas --workflow-summary workflow.json
canvas --run workflow.json --resume
```

The local mace_model.model, omat_pbe head and float64 are explicit. No weights are
downloaded. Each property instance has its own directories; map instances share
the allocated CPU budget and run their internal tasks sequentially. Increase
search/sampling settings only with appropriate resource and convergence checks.
The 2x2x2 IFC supercells, 4x4x4 mesh and five elastic sample points are examples,
not research-converged settings. Python and JSON write to separate subdirectories of
`benchmark/workflow_examples/workflow_candidates_Si/`.
This example is for a full materials workflow; the Ar case provides a cheaper
controlled demonstration of partial failures and recovery.
