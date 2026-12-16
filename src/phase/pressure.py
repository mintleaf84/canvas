"""Hydrostatic enthalpy crossings of two locally relaxed crystal branches."""

from collections import Counter

from scipy.optimize import brentq

from canvas.core.structure import Structure
from canvas.relax.optimizer import StructureOptimizer


def relaxed_crossings(first, potential, p):
    """Reoptimize both branches at each trial pressure, including root iterations."""
    item = p["second_phase"][0]
    second = Structure(item["lattice"], item["elements"], item["frac_coords"])
    if not all(first.pbc) or not all(second.pbc):
        raise ValueError("Pressure crossings require two 3D periodic crystals.")
    a, b = Counter(first.elements), Counter(second.elements)
    if any(
        a[k] * second.num_atoms != b[k] * first.num_atoms for k in a.keys() | b.keys()
    ):
        raise ValueError("Both phases must have the same atomic fractions.")

    def relax(start, pressure):
        solver = StructureOptimizer(
            start,
            potential,
            relax_mode="both",
            preserve_symmetry=False,
            target_pressure=pressure,
            force_tol=p["force_tol"],
            stress_tol=p["stress_tol"],
            relax_steps=p["relax_steps"],
            quiet=True,
            output_structure=False,
            output_trajectory=None,
        )
        cell = solver.run()
        result = solver.result
        if not result.converged:
            raise RuntimeError(
                f"Unconverged at {pressure:g} GPa: "
                f"Fmax={result.final_fmax:g} eV/A, "
                f"stress residual={result.final_stress_residual:g} GPa."
            )
        return dict(
            enthalpy_ev_atom=result.final_enthalpy / cell.num_atoms,
            energy_ev_atom=result.final_energy / cell.num_atoms,
            volume_a3_atom=cell.volume / cell.num_atoms,
            force_max_ev_a=result.final_fmax,
            stress_residual_gpa=result.final_stress_residual,
            lattice=cell.lattice.tolist(),
            frac_coords=cell.frac_coords.tolist(),
        )

    cache = {}

    def difference(pressure):
        if pressure not in cache:
            left, right = [relax(start, pressure) for start in (first, second)]
            cache[pressure] = dict(
                pressure_gpa=pressure,
                first=left,
                second=right,
                delta_h_ev_atom=right["enthalpy_ev_atom"] - left["enthalpy_ev_atom"],
                delta_v_a3_atom=right["volume_a3_atom"] - left["volume_a3_atom"],
            )
        return cache[pressure]["delta_h_ev_atom"]

    grid = p["pressure_grid_gpa"]
    values = [difference(x) for x in grid]
    roots = []
    for i, (lo, hi) in enumerate(zip(grid, grid[1:])):
        if values[i] * values[i + 1] < 0:
            roots.append(brentq(difference, lo, hi, xtol=1e-7))
        elif i and values[i] == 0 and values[i - 1] * values[i + 1] < 0:
            roots.append(lo)
    crossings = []
    for x in roots:
        difference(x)
        row = cache[x]
        if abs(row["delta_h_ev_atom"]) > 1e-7:
            raise ValueError(
                "Discontinuous relaxation branch. Refine the pressure grid."
            )
        if abs(row["delta_v_a3_atom"]) > 1e-6:
            crossings.append(row)
    return dict(grid=[cache[x] for x in grid], crossings=crossings)
