# Small Ar screening example

Run from this directory with CANVAS installed. No potential file is needed.

```sh
canvas --run task.in
canvas --run query.in
```

Use `task.json` as an alternative to `task.in`. The single seeded LJ search
relaxes a four-atom cell, evaluates clamped-ion elasticity and writes
`results/sample_screening.json`, `results/sample_screening.pdf` and
`results/materials.sqlite`. The query selects passing Ar records with an
SOEC check within 0.05 eV/atom of the hull. Inspect `shortlist_database.json`.
The reference run yielded -0.04962025 eV/atom and a minimum stiffness
eigenvalue of 1.41905 GPa. This is an interface check, not calibrated Ar data.
