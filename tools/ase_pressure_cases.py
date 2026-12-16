"""Compare CANVAS pressure-controlled MD with ASE MTK subflows."""

from functools import partial
import json

import numpy as np

from ase_potential_cases import begin


GPA_PER_EV_A3 = 160.2176634
KB_EV_K = 8.617333262e-5


def _ase_trace(atoms, ensemble, cell_mode, dt, steps, temperature, pressure, damping):
    from ase import units
    from ase.md.nose_hoover_chain import IsotropicMTKNPT, MaskedMTKNPT, MTKNPT

    dynamics_type = {
        "isotropic": IsotropicMTKNPT,
        "anisotropic": MaskedMTKNPT,
        "flexible": MTKNPT,
    }[cell_mode]
    axes = {"mask": (True, True, True)} if cell_mode == "anisotropic" else {}
    dynamics = dynamics_type(
        atoms, dt * units.fs, temperature_K=temperature * KB_EV_K / units.kB,
        pressure_au=pressure / GPA_PER_EV_A3, tdamp=damping * units.fs,
        pdamp=damping * units.fs, **axes,
    )
    if ensemble == "npt" and cell_mode == "flexible":
        # The symmetric barostat momentum spans six independent strains.
        dynamics._barostat._cell_dof = 6
        dynamics._barostat._R[0] *= 6 / 9

    def nph_step():
        half = dynamics.dt / 2
        dynamics._integrate_p_cell(half)
        dynamics._integrate_p(half)
        dynamics._integrate_q(dynamics.dt)
        dynamics._integrate_q_cell(dynamics.dt)
        dynamics._integrate_p(half)
        dynamics._integrate_p_cell(half)
        dynamics._update_atoms()

    def nph_enthalpy():
        if cell_mode == "isotropic":
            cell_kinetic = dynamics._p_eps**2 / (2 * dynamics._barostat.W)
        else:
            cell_kinetic = dynamics._get_cell_kinetic_energy()
        return atoms.get_total_energy() + pressure / GPA_PER_EV_A3 * atoms.get_volume() + cell_kinetic

    step = dynamics.step if ensemble == "npt" else nph_step
    enthalpy = dynamics.get_conserved_energy if ensemble == "npt" else nph_enthalpy
    states = []
    for _ in range(steps):
        step()
        stresses = atoms.get_stress(voigt=False, include_ideal_gas=True)
        states.append(dict(
            positions=atoms.get_positions(), velocity=atoms.get_velocities() * units.fs,
            cell=atoms.cell.array.copy(), pressure=-stresses * GPA_PER_EV_A3,
            extended_enthalpy=enthalpy(),
        ))
    return states


def _canvas_trace(atoms, calc, ensemble, cell_mode, dt, steps, temperature, pressure, damping):
    from canvas import Structure
    from canvas.md.nph import ParrinelloRahmanNPH
    from canvas.md.npt import IsotropicMTKNPT

    atoms = Structure.coerce(atoms)
    common = dict(timestep_fs=dt, pressure_gpa=pressure, taup_fs=damping,
                  fix_com=False, cell_mode=cell_mode)
    if ensemble == "npt":
        dynamics = IsotropicMTKNPT(atoms, calc, temperature_k=temperature,
                                   taut_fs=damping, **common)
    else:
        dynamics = ParrinelloRahmanNPH(atoms, calc, reference_temperature_k=temperature,
                                      **common)
    states = []
    for _ in dynamics.irun(steps):
        state = dynamics.get_state()
        states.append(dict(
            positions=state.positions, velocity=state.velocities, cell=state.cell,
            pressure=state.pressure_tensor_gpa, extended_enthalpy=state.conserved_energy,
        ))
    return states


def pressure_case(provider, directory, *, ensemble, cell_mode):
    dt, steps, temperature, pressure, damping = 0.25, 24, 65.0, 0.8, 150.0
    angle = 0.4
    rotation = np.array([[np.cos(angle), np.sin(angle), 0],
                         [-np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    options = {}
    if cell_mode == "anisotropic":
        options["cell"] = (np.diag([8.0, 7.4, 7.0]) @ rotation).tolist()

    calculators = []

    def trace(scale):
        atoms, calc = begin(
            provider, directory, "large-cell", ensemble=ensemble, cell_mode=cell_mode,
            timestep_fs=dt / scale, steps=steps * scale, temperature_k=temperature,
            pressure_gpa=pressure, tau_fs=damping, thermostat_enabled=(ensemble == "npt"),
            **options,
        )
        calculators.append(calc)
        if scale == 2:
            (directory / "input.json").rename(directory / "refined_input.json")
        args = (ensemble, cell_mode, dt / scale, steps * scale, temperature, pressure, damping)
        return _ase_trace(atoms, *args) if provider == "ase" else _canvas_trace(atoms, calc, *args)

    try:
        refined = trace(2)
        states = trace(1)
        cells = np.array([state["cell"] for state in states])
        initial_axes = cells[0] / np.linalg.norm(cells[0], axis=1)[:, None]
        final_axes = cells[-1] / np.linalg.norm(cells[-1], axis=1)[:, None]
        assert np.max(np.abs(cells[-1] - cells[0])) > 1e-4
        assert (np.max(np.abs(initial_axes - final_axes)) > 1e-5) == (cell_mode == "flexible")

        coarse_drift = float(np.ptp([state["extended_enthalpy"] for state in states]))
        refined_drift = float(np.ptp([state["extended_enthalpy"] for state in refined]))
        assert refined_drift < min(1e-4, coarse_drift / 3.5)
        return dict(trace=states, enthalpy_drift=coarse_drift,
                    refined_enthalpy_drift=refined_drift)
    finally:
        (directory / "metrics.json").write_text(
            json.dumps({"force_evaluations": sum(calc.calls for calc in calculators)})
        )


CASES = [
    (f"md_{ensemble}_{cell_mode}_mtk",
     f"canvas.md.{canvas_name}",
     f"ase.md.nose_hoover_chain.{ase_name}", reference_kind,
     "24-step positions, velocities, cell, pressure tensor and refined enthalpy drift",
     "Å, Å/fs, GPa, eV", 2e-9, 2e-7,
     partial(pressure_case, ensemble=ensemble, cell_mode=cell_mode))
    for ensemble, cell_mode, canvas_name, ase_name, reference_kind in (
        ("nph", "isotropic", "nph.ParrinelloRahmanNPH", "IsotropicMTKNPT", "physical subflows"),
        ("nph", "anisotropic", "nph.ParrinelloRahmanNPH", "MaskedMTKNPT", "physical subflows"),
        ("nph", "flexible", "nph.ParrinelloRahmanNPH", "MTKNPT", "physical subflows"),
        ("npt", "anisotropic", "npt.IsotropicMTKNPT", "MaskedMTKNPT", "direct"),
        ("npt", "flexible", "npt.IsotropicMTKNPT", "MTKNPT", "matched chain parameters"),
    )
]
