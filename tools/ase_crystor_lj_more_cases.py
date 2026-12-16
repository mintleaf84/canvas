"""Small ASE LJ references for real fixed-cell Crystor quenching."""

from functools import partial

import numpy as np

from ase_geometry_cases import structure


def quench_dimer(provider, directory, method):
    sigma = 1.6
    epsilon = 0.22
    cutoff = 5.5
    pressure = 1.7
    fmax = 2e-5
    steps = 65
    cell = np.eye(3) * 12.
    coordinates = [[5., 6., 7.], [7.1, 6., 7.]]
    frame = structure(provider, cell, (True, True, True), coordinates, ["Ar", "Ar"],
                      cartesian=True, info={"formula_units": 2, "space_group": "P1"})

    if provider == "ase":
        from ase import units
        from ase.calculators.lj import LennardJones
        from ase.optimize import BFGS

        frame.calc = LennardJones(epsilon=epsilon, sigma=sigma, rc=cutoff)
        converged = BFGS(frame, logfile=None).run(fmax=fmax, steps=steps)
        energy = frame.get_potential_energy()
        hpa = (energy + pressure * units.GPa * frame.get_volume()) / len(frame)
        return {"converged": bool(converged), "distance": frame.get_distance(0, 1),
                "stationary": np.max(np.linalg.norm(frame.get_forces(), axis=1)) <= fmax,
                "cell": frame.cell.array, "energy": energy, "enthalpy_per_atom": hpa,
                "volume": frame.get_volume(), "formula_units": 2}

    from canvas import CrystorEngine
    from canvas.potentials.lennard_jones import LennardJonesPotential

    candidate = CrystorEngine({
        "target_formula": "Ar2", "lattice_dim": "3D", "relax_atoms": True,
        "relax_cell": False, "target_pressure": pressure, "force_tol": fmax, "relax_steps": steps,
        "relax_method": method, "optimizer_type": "lbfgs", "fire_steps": 6, "fire_fmax": 0.08,
        "output_directory": str(directory / "quenched"), "output_prefix": "argon",
    }, potential=LennardJonesPotential(epsilon=epsilon, sigma=sigma, cutoff=cutoff))
    final = candidate._quench_structure(frame)
    energy, force, _ = candidate.potential.compute(final)
    return {"converged": final.info["converged"], "distance": final.get_distance(0, 1),
            "stationary": np.max(np.linalg.norm(force, axis=1)) <= fmax * (1 + 1e-6),
            "cell": final.lattice, "energy": energy, "enthalpy_per_atom": final.info["enthalpy_per_atom"],
            "volume": final.volume, "formula_units": final.info["formula_units"]}


CASES = [
    (f"crystor-more.quench-{method}", "CrystorEngine._quench_structure",
     "ase.calculators.lj.LennardJones and ase.optimize.BFGS",
     "independent optimization endpoint",
     "fixed-cell Ar₂ equilibrium, force stopping condition and pressure enthalpy",
     "Å, eV, eV/atom", 1e-5, 1e-8, partial(quench_dimer, method=method))
    for method in ("single", "fire_lbfgs")
]
CASE_OPTIONS = {
    f"crystor-more.quench-{method}": (
        ("crystor", "relax_method", method),
        *tuple(("crystor", key, "parameter") for key in
               ("relax_cell", "target_pressure", "force_tol", "relax_steps")),
        *(
            (("crystor", "fire_steps", "parameter"), ("crystor", "fire_fmax", "parameter"))
            if method == "fire_lbfgs" else ()
        ),
    )
    for method in ("single", "fire_lbfgs")
}
