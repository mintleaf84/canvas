"""Atomistic equilibrium tasks using native CANVAS structures and potentials."""

from canvas.atomistic.schema import resolve_atomistic_params
from canvas.potentials import check_potential
from canvas.workflow.artifacts import atomic_write


def run_atomistic(structure, potential, params):
    """Run a fixed-cell sampling or relaxed pressure calculation and save JSON."""
    p = resolve_atomistic_params(params)
    method = p["method"]
    check_potential(potential, structure, forces=True, stress=method == "pressure")
    if method != "bias" and not structure.selective_mask.all():
        raise ValueError(
            "Provide unconstrained sites for sampling or pressure relaxation."
        )
    extended = bool(p["collective_variables"]) or method in ("fep", "bar", "mbar")
    if extended:
        from canvas.free_energy.atomistic import enhanced

        data = enhanced(structure, potential, p)
    elif method == "pressure":
        from canvas.phase.pressure import relaxed_crossings

        data = relaxed_crossings(structure, potential, p)
    elif method == "bias":
        from canvas.md.bias import harmonic_bias

        cv, energy, forces = harmonic_bias(structure, p["cv_atoms"], *p["windows"][0])
        base, physical, _ = potential.compute(structure, compute_stress=False)
        data = dict(
            cv=cv,
            bias_ev=energy,
            bias_forces_ev_a=forces.tolist(),
            total_energy_ev=base + energy,
            total_forces_ev_a=(physical + forces).tolist(),
        )
    else:
        from canvas.free_energy.dynamics import sample_windows

        data = sample_windows(structure, potential, p)
    data["method"] = method
    path = f"{p['output_prefix']}_atomistic.json"
    atomic_write(path, data)
    if "hills" in data:
        from canvas.free_energy.adaptive import write_hills

        write_hills(data, p["output_prefix"], p["timestep_fs"])
    if extended and "pmf_ev" in data:
        from canvas.free_energy.plotter import plot_profile
        from canvas.phonon.schema import _parse_bool

        if _parse_bool(params.get("auto_plot", True), "auto_plot"):
            plot_profile(data, p["output_prefix"])
    print(f"Atomistic {method} results saved to {path}")
    return data
