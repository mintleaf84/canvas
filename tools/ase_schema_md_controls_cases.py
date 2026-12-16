"""Check each remaining physical MD coupling option through engine routing."""

from ase_potential_cases import integrate


OPTIONS = {
    "npt": ("target_pressure", "taut_fs", "taup_fs"),
    "nhc": ("nhc_length", "num_subcycles"),
    "langevin": ("friction_per_fs",),
    "andersen-off": ("collision_prob",),
}

CASES = [
    (f"schema_md_coupling_{mode}", "canvas.md.engine.MDEngine",
     "ASE LJ forces and matched bath substeps", "ASE+analytic",
     "two-step trajectory, velocities, energy and cell",
     "Å; Å/fs; eV", 1e-9, 2e-7, integrate(mode, 2, schema_controls=True))
    for mode in OPTIONS
]

CASE_OPTIONS = {
    f"schema_md_coupling_{mode}": tuple(("md", name, "parameter") for name in names)
    for mode, names in OPTIONS.items()
}
