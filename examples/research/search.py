"""Exercise fixed-budget population searches on an Ar cluster."""

import json
import sys
from pathlib import Path

from canvas.crystor.engine import CrystorEngine
from canvas.potentials.lennard_jones import LennardJonesPotential

root = Path(sys.argv[1])
for strategy in ("airss_genetic", "airss_pso"):
    settings = dict(
        target_formula="Ar",
        formula_units="4",
        lattice_dim="0D",
        symmetry_groups="1",
        cluster_radius=3.6,
        max_trials=6,
        random_seed=73,
        relax_steps=120,
        force_tol=0.0002,
        relax_cell=False,
        relax_atoms=True,
        stop_on_target_phases=False,
        search_strategy=strategy,
        basin_hopping_fraction=0.94,
        output_directory=str(root / strategy),
        auto_plot=False,
        potential_type="lj",
    )
    answer = CrystorEngine(settings, LennardJonesPotential()).run()
    origins = answer.statistics["trial_origins"]
    assert origins.get(strategy.split("_")[1], 0) > 0
    record = dict(origins=origins, energy=answer.structures[0].info["energy_per_atom"])
    (root / strategy / "observed.json").write_text(json.dumps(record))
    print("PASS", strategy, record)
