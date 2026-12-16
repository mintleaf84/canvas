# Example curation policy

Every task discovered by the CANVAS CLI must retain at least two representative
examples. Do not remove an entire task's examples because experimental data are
not directly comparable. Keep scientifically distinct cases such as 2D/3D
elasticity and metal/semiconductor QHA, while removing redundant variants.
Use small benchmarks with a checkable reference for newly added examples.

Each example provides Python, task.in and JSON invocation templates. Retain
necessary configuration, initial structures, labelled training datasets,
reference data and English documentation. Keep historical calculation results,
checkpoints, trajectories, plots and caches outside the examples tree.

Experimental comparisons and validation plans are distinct. Where implemented,
experimental comparisons state units, sources and thermodynamic conditions.
A validation plan must explicitly state that its suggested checks have not been
automatically executed. It must not invent experimental reference values.

New outputs default to `benchmark/example_outputs/`. Small trajectories and
force constants used as example inputs may be kept with their input decks.
