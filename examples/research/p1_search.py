"""Small fixed-budget FCC searches with explicit space-group priors."""

import json
import sys
from pathlib import Path

import lammps
import spglib
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "regression"))
from reference_cells import bulk

from canvas import EAMPotential, Structure
from canvas.crystor.engine import CrystorEngine
from canvas.crystor.fingerprint import same_structure


def run(root, symbol, lattice, strategy, seed):
    """Check each retained candidate against an independent FCC reference."""
    path = root / symbol / strategy / str(seed)
    path.mkdir(parents=True, exist_ok=True)
    model = (
        Path(lammps.__file__).parent
        / "share/lammps/potentials"
        / f"{symbol}_zhou.eam.alloy"
    )
    settings = dict(
        target_formula=symbol,
        formula_units="4",
        lattice_dim="3D",
        symmetry_groups="194,225,229",
        group_sampling="stratified",
        max_trials=6,
        random_seed=seed,
        relax_steps=100,
        force_tol=0.01,
        stress_tol=0.05,
        relax_method="fire_lbfgs",
        relax_cell=True,
        relax_atoms=True,
        stop_on_target_phases=False,
        search_strategy=strategy,
        basin_hopping_fraction=0.85,
        output_directory=str(path),
        auto_plot=False,
        target_phases=6,
        export_format="extxyz",
    )
    answer = CrystorEngine(settings, EAMPotential(model)).run()
    stats = answer.statistics
    atoms = bulk(symbol, "fcc", a=lattice, cubic=True)
    target = Structure(atoms.cell.array, [symbol] * 4, atoms.get_scaled_positions())
    candidates = []
    for s in answer.structures:
        dataset = spglib.get_symmetry_dataset(
            (s.lattice, s.frac_coords, [1] * s.num_atoms), symprec=0.05
        )
        candidates.append(
            dict(
                trial=s.info["trial_id"],
                group=dataset.number if dataset else None,
                fcc=bool(same_structure(s, target)),
                energy=s.info["energy_per_atom"],
                lattice=s.lattice.tolist(),
                frac=s.frac_coords.tolist(),
            )
        )
    record = dict(
        settings=settings,
        origins=stats["trial_origins"],
        failed=stats["failed"],
        accepted=stats["accepted"],
        unresolved=stats["unresolved_mapping_pairs"],
        trials=stats["all_trial_records"],
        candidates=candidates,
    )
    (path / "search.json").write_text(
        json.dumps(record, indent=2, default=float, allow_nan=False)
    )
    print(
        "SEARCH",
        symbol,
        strategy,
        seed,
        record["origins"],
        record["failed"],
        [(c["group"], c["fcc"], c["energy"]) for c in candidates],
        flush=True,
    )


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    for seed in (73, 101):
        for symbol, lattice in (("Al", 4.08), ("Cu", 3.615)):
            for strategy in (
                "airss",
                "airss_genetic",
                "airss_pso",
                "airss_staged_basin_hopping",
            ):
                if not (root / symbol / strategy / str(seed) / "search.json").exists():
                    run(root, symbol, lattice, strategy, seed)
