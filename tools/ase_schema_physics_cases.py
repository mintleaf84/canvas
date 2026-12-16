"""Behavior checks for nondefault CANVAS physics options."""

from functools import partial

import numpy as np

from ase_physics_cases import (
    DISPLACEMENT, FCC_BASIS, FCC_CONVENTIONAL, FCC_PRIMITIVE,
    GPA_PER_EV_A3, PLANCK_EV_THz, QPOINTS, SUPERCELL,
    _ase_phonons, _instrument, _structure, neb, relax_cell,
)


@_instrument
def relax_hybrid(provider, directory, calc):
    atoms = _structure(provider, np.eye(3) * 14,
                       [[0.3, 0.5, 0.5], [0.6, 0.5, 0.5]], (False,) * 3)
    if provider == "ase":
        from ase.constraints import FixAtoms
        from ase.optimize import BFGS
        atoms.calc = calc
        atoms.set_constraint(FixAtoms(indices=[0]))
        assert BFGS(atoms, logfile=None).run(fmax=1e-7, steps=120)
        return [*atoms.positions.ravel(), atoms.get_potential_energy()]

    from canvas.relax.engine import RelaxEngine
    atoms.selective_mask = np.array([[False] * 3, [True] * 3])
    result = RelaxEngine(atoms, calc, dict(
        relax_mode="positions", relax_method="fire_lbfgs", fire_steps=4,
        fire_fmax=0.025, relax_restarts=0, force_tol=1e-7,
        relax_steps=100, grad_tol=1e-8, traj_interval=0,
        output_report="hybrid.txt", output_plot="hybrid.pdf",
    )).run()
    assert result.converged, result.termination_reason
    assert [stage["optimizer"] for stage in result.stages] == ["fire", "lbfgs"]
    assert result.stages[0]["end_step"] - result.stages[0]["start_step"] == 4
    assert (directory / "hybrid.txt").is_file() and (directory / "hybrid_energy.pdf").is_file()
    return [*result.structure.cart_coords.ravel(), result.final_energy]


@_instrument
def phonon_mesh_symmetry(provider, directory, calc):
    atoms = _structure(provider, FCC_PRIMITIVE, [[0, 0, 0]])
    masses = [55.0]
    mesh = [4, 4, 4]
    width = 0.04
    if provider == "ase":
        from ase.dft.kpoints import monkhorst_pack
        atoms.set_masses(masses)
        qpoints = np.vstack((QPOINTS, monkhorst_pack(mesh)))
        modes = _ase_phonons(atoms, calc, qpoints, directory / "displacements")
        frequencies = modes[3:] / PLANCK_EV_THz
        gaussian_second_moment = np.mean(np.sum(frequencies**2 + width**2, axis=1))
        return [*(modes[:3].ravel() / PLANCK_EV_THz),
                0.5 * modes[3:].sum(axis=1).mean(), gaussian_second_moment]

    from canvas.phonon.engine import PhononEngine
    engine = PhononEngine(atoms, calc, dict(
        supercell_matrix=SUPERCELL, finite_disp=DISPLACEMENT, auto_relax=False,
        auto_kpath=False, calculate_dos=True, displacement_symmetry=True,
        qpoint_mesh=mesh, mesh_symmetry=True, qpoint_shift=[0.5] * 3,
        symmetry_prec=1e-6, atomic_masses=masses, smearing_width=width,
        smearing_method="gaussian", asr_type="simple",
        qpath_segments=[
            ("G", QPOINTS[0], "Q", QPOINTS[1], 2),
            ("Q", QPOINTS[1], "L", QPOINTS[2], 2),
        ],
    ))
    result = engine.run()
    assert result.is_dynamically_stable
    assert engine._last_mesh_info["reused"] > 0
    assert 0 < calc.audit["force_evaluations"] < 6
    assert abs(np.trapz(result.total_dos, result.dos_omega) - 3) < 0.015
    second_moment = np.trapz(result.total_dos * result.dos_omega**2, result.dos_omega)
    return [*np.sort(result.bands, axis=1).ravel(), result.zpe_ev, second_moment]


@_instrument
def gsfe_path_relaxed(provider, directory, calc):
    box = np.diag([8.0, 8.0, 16.0])
    atoms = _structure(provider, box, [[0.25, 0.25, 0.30], [0.25, 0.25, 0.55]],
                       (True, True, False))
    shifts = np.linspace(0, 0.25, 5)
    if provider == "ase":
        from ase.constraints import FixAtoms, FixCartesian
        from ase.optimize import BFGS
        rows = []
        for shift in shifts:
            state = atoms.copy()
            state.calc = calc
            state.positions[1, 0] += shift * box[0, 0]
            state.set_constraint([FixAtoms(indices=[0]), FixCartesian(1, mask=(1, 1, 0))])
            assert BFGS(state, logfile=None).run(fmax=1e-6, steps=120)
            rows.append([shift, state.get_potential_energy(),
                         state.positions[1, 2] - state.positions[0, 2]])
        return rows

    from canvas.gsfe.engine import GSFEngine
    result = GSFEngine(atoms, calc, dict(
        cleave_z=7.0, path_segments="0 0 -> 0.25 0 [5]",
        relax_mode="relax_z", force_tol=1e-6, max_iters=120,
        calc_corrugation=True, calibrate_aa=False, resume_calc=False,
    )).run()
    assert result.calc_mode == "path" and result.relax_mode == "relax_z"
    assert result.fixed_indices.tolist() == [0] and result.mobile_indices.tolist() == [1]
    return np.column_stack((result.disp_fractional[:, 0], result.energies, result.corrugation_dz))


@_instrument
def gsfe_full_internal(provider, directory, calc):
    box = np.diag([12.0, 10.0, 16.0])
    positions = np.array([[2, 2, 5], [8, 2, 5], [2.35, 2, 8.95], [7.65, 2, 8.95]])
    atoms = _structure(provider, box, positions @ np.linalg.inv(box), (True, True, False))
    shifts = np.linspace(0, 0.07, 3)
    if provider == "ase":
        from scipy.optimize import minimize_scalar

        atoms.calc = calc
        rows = []
        for shift in shifts:
            shifted = positions.copy()
            shifted[2:, 0] += shift * box[0, 0]

            def energy(displacement):
                atoms.positions[:] = shifted
                atoms.positions[2:, 0] += [displacement, -displacement]
                return atoms.get_potential_energy()

            fit = minimize_scalar(energy, bounds=(-0.5, 0.2), method="bounded",
                                  options={"xatol": 1e-9})
            assert fit.success and abs(fit.x) > 0.1
            rows.append([shift, energy(fit.x), *atoms.positions[2:, 0]])
        return rows

    from canvas.gsfe.engine import GSFEngine
    atoms.selective_mask = np.zeros((4, 3), dtype=bool)
    atoms.selective_mask[2:, 0] = True
    result = GSFEngine(atoms, calc, dict(
        cleave_z=7.0, path_segments="0 0 -> 0.07 0 [3]", relax_mode="full_internal",
        force_tol=1e-7, max_iters=120, calc_corrugation=False,
        calibrate_aa=False, resume_calc=False,
    )).run()
    relaxed = np.array([state.cart_coords for state in result.structures])
    np.testing.assert_allclose(relaxed[:, 2:, 0].mean(axis=1),
                               positions[2:, 0].mean() + shifts * box[0, 0], atol=1e-9)
    assert np.all(np.abs(relaxed[:, 2, 0] - positions[2, 0] - shifts*box[0, 0]) > 0.1)
    assert result.corrugation_dz is None
    return np.column_stack((result.disp_fractional[:, 0], result.energies, relaxed[:, 2:, 0]))


@_instrument
def tensile_shear(provider, directory, calc):
    atoms = _structure(provider, FCC_CONVENTIONAL, FCC_BASIS)
    if provider == "ase":
        rows = []
        for strain in np.linspace(0, 0.04, 5):
            state = atoms.copy()
            state.calc = calc
            shear = np.eye(3)
            shear[1, 0] = strain
            state.set_cell(atoms.cell @ shear, scale_atoms=True)
            rows.append([strain, 2 * np.arcsinh(strain / 2),
                         state.get_stress(voigt=False)[0, 1] * GPA_PER_EV_A3,
                         state.get_potential_energy(), state.get_volume(), state.cell[1, 0]])
        return rows

    from canvas.tensile.engine import TensileEngine
    result = TensileEngine(atoms, calc, dict(
        deformation_mode="shear_xy", lattice_dim="3d", relax_transverse=False,
        noise_amplitude=0, max_strain=0.04, strain_step=0.01, resume_calc=False,
    )).run()
    return np.column_stack((result.engineering_strains, result.true_strains,
                            result.tensile_stresses, result.energies, result.volumes,
                            [s.lattice[1, 0] for s in result.structures]))


@_instrument
def neb_idpp(provider, directory, calc):
    box = np.eye(3) * 10
    coords = np.array([[[4, 4, 4], [5.5, 4 + np.sqrt(6.75), 4]],
                       [[4, 4, 4], [5.5, 4 - np.sqrt(6.75), 4]]])
    initial, final = [_structure(provider, box, crd / 10, (False,) * 3) for crd in coords]
    if provider == "ase":
        from ase.constraints import FixAtoms
        from ase.mep import NEB
        from ase.mep.neb import idpp_interpolate
        from ase.optimize import BFGS
        images = [initial, initial.copy(), final]
        for image in images:
            image.set_constraint(FixAtoms(indices=[0]))
            image.calc = calc
        path = NEB(images, method="improvedtangent", allow_shared_calculator=True)
        path.interpolate(apply_constraint=True)
        idpp_interpolate(path, traj=None, log=None, fmax=1e-9, optimizer=BFGS,
                         steps=200, mic=False)
        return [images[1].get_distance(0, 1), *images[1].positions[0],
                images[1].get_potential_energy()]

    from canvas.neb.engine import NEBEngine
    initial.selective_mask = final.selective_mask = np.array([[False] * 3, [True] * 3])
    engine = NEBEngine(initial, calc, dict(
        final_structure=final, n_images=1, interp_method="idpp", use_mic=False,
        idpp_max_iters=200, idpp_tol=1e-9, resume_calc=False,
    ))
    engine._initialize_path()
    midpoint = engine.all_structures[1].cart_coords
    return [np.linalg.norm(midpoint[1] - midpoint[0]), *midpoint[0], engine.energies[1]]


@_instrument
def eos_vinet_relaxed(provider, directory, calc):
    perturbed = FCC_BASIS.copy()
    perturbed[1] += np.array([0.012, -0.009, 0.01])
    atoms = _structure(provider, FCC_CONVENTIONAL, perturbed)
    pressure_inputs = [0.0, 0.8]
    ratios = np.linspace(0.95, 1.05, 7)
    if provider == "ase":
        from ase.eos import EquationOfState, vinet
        from ase.optimize import BFGS
        from scipy.optimize import brentq

        volumes, energies = [], []
        for ratio in ratios:
            state = atoms.copy()
            state.calc = calc
            state.set_cell(atoms.cell * np.cbrt(ratio), scale_atoms=True)
            assert BFGS(state, logfile=None).run(fmax=1e-6, steps=120)
            volumes.append(state.get_volume())
            energies.append(state.get_potential_energy())
        fit = EquationOfState(volumes, energies, eos="vinet")
        v0, e0, bulk = fit.fit()

        def pressure(v):
            step = v * 1e-5
            return -(vinet(v + step, *fit.eos_parameters) -
                     vinet(v - step, *fit.eos_parameters)) / (2 * step) * GPA_PER_EV_A3
        compressed = brentq(lambda v: pressure(v) - pressure_inputs[1], volumes[0], v0)
        return [*energies, v0, e0, bulk * GPA_PER_EV_A3, compressed]

    from canvas.eos.engine import EOSEngine
    result = EOSEngine(atoms, calc, dict(
        strain_range=0.05, num_points=7, eos_model="vinet", compare_all=True,
        relax_atoms=True, force_tol=1e-6, grad_tol=1e-7, max_iters=120,
        pressure_eval_gpa=pressure_inputs, resume_calc=False,
    )).run()
    assert result.model_name == "vinet" and len(result.all_models_summary) > 1
    assert result.pressure_eval_gpa == pressure_inputs
    assert len(result.raw_volumes) == len(ratios)
    assert calc.audit["force_evaluations"] > len(ratios)
    return [*result.raw_energies, result.v0_ang3, result.e0_ev, result.b0_gpa,
            result._invert_pressure_state(pressure_inputs[1])[0]]


CASES = [
    ("schema_eos_vinet_relaxed", "EOSEngine.run", "ASE BFGS + EquationOfState",
     "ASE components + numerical reference", "Relaxed energies and Vinet equilibrium/inversion",
     "eV, Å³, GPa", 1e-4, 1e-5, eos_vinet_relaxed),
    ("schema_relax_hybrid", "RelaxEngine.run", "ase.optimize.BFGS",
     "independent optimization endpoint", "Hybrid FIRE then L-BFGS endpoint and output routing",
     "Å, eV", 2e-5, 1e-6, relax_hybrid),
    ("schema_relax_direct", "RelaxEngine.run", "ase.filters.FrechetCellFilter + ASE BFGS",
     "independent optimization endpoint", "Direct-lattice relaxation to 0.5 GPa",
     "Å, Å³, eV, GPa", 2e-5, 1e-6, partial(relax_cell, cell_filter="direct")),
    ("schema_phonon_reduced_mesh", "PhononEngine.run", "ase.phonons.Phonons + Monkhorst-Pack",
     "ASE components + numerical reference", "Reduced phonons, shifted mesh ZPE, mass override and Gaussian DOS moment",
     "THz, eV, THz²", 2e-5, 2e-5, phonon_mesh_symmetry),
    ("schema_gsfe_path_relax_z", "GSFEngine.run", "ASE BFGS + FixCartesian",
     "ASE components + numerical reference", "Fixed registry, normal relaxation and corrugation",
     "dimensionless, eV, Å", 2e-5, 1e-6, gsfe_path_relaxed),
    ("schema_gsfe_path_full_internal", "GSFEngine.run", "ASE LJ + centroid-constrained scalar minimization",
     "ASE components + numerical reference", "Layer-centroid-preserving full internal relaxation",
     "dimensionless, eV, Å", 2e-5, 1e-6, gsfe_full_internal),
    ("schema_tensile_shear_xy", "TensileEngine.run", "ASE LJ + Cartesian affine shear",
     "ASE calculator + numerical reference", "Simple shear strain/stress, energy, volume and cell tilt",
     "dimensionless, GPa, eV, Å³, Å", 2e-6, 1e-6, tensile_shear),
    ("schema_neb_idpp", "NEBEngine._initialize_path", "ase.mep.neb.idpp_interpolate",
     "ASE native", "Constrained IDPP midpoint pair distance, fixed atom and energy",
     "Å, eV", 2e-6, 1e-6, neb_idpp),
    ("schema_neb_quickmin", "NEBEngine.run", "ase.mep.NEB + FIRE",
     "independent optimization endpoint", "QuickMin climbing image saddle and barriers",
     "eV, Å", 5e-5, 1e-6, partial(neb, optimizer_type="quickmin")),
]


CASE_OPTIONS = {
    "schema_eos_vinet_relaxed": (
        ("eos", "eos_model", "vinet"), ("eos", "compare_all", "parameter"),
        ("eos", "relax_atoms", "parameter"), ("eos", "strain_range", "parameter"),
        ("eos", "num_points", "parameter"), ("eos", "pressure_eval_gpa", "parameter"),
    ),
    "schema_relax_hybrid": (
        ("relax", "relax_method", "fire_lbfgs"), ("relax", "fire_steps", "parameter"),
        ("relax", "relax_mode", "positions"), ("relax", "output_report", "parameter"),
        ("relax", "output_plot", "parameter"),
    ),
    "schema_relax_direct": (
        ("relax", "cell_filter", "direct"), ("relax", "relax_mode", "cell"),
        ("relax", "target_pressure", "parameter"), ("relax", "preserve_symmetry", "parameter"),
    ),
    "schema_phonon_reduced_mesh": (
        ("phonon", "atomic_masses", "parameter"), ("phonon", "calculate_dos", "parameter"),
        ("phonon", "mesh_symmetry", "parameter"), ("phonon", "displacement_symmetry", "parameter"),
        ("phonon", "qpoint_mesh", "parameter"), ("phonon", "qpoint_shift", "parameter"),
        ("phonon", "smearing_method", "gaussian"), ("phonon", "smearing_width", "parameter"),
    ),
    "schema_gsfe_path_relax_z": (
        ("gsfe", "cleave_z", "parameter"), ("gsfe", "path_segments", "parameter"),
        ("gsfe", "relax_mode", "relax_z"), ("gsfe", "calc_corrugation", "parameter"),
    ),
    "schema_gsfe_path_full_internal": (
        ("gsfe", "relax_mode", "full_internal"), ("gsfe", "calc_corrugation", "parameter"),
    ),
    "schema_tensile_shear_xy": (
        ("tensile", "deformation_mode", "shear_xy"), ("tensile", "max_strain", "parameter"),
        ("tensile", "strain_step", "parameter"),
    ),
    "schema_neb_idpp": (("neb", "interp_method", "idpp"), ("neb", "idpp_tol", "parameter")),
    "schema_neb_quickmin": (("neb", "optimizer_type", "quickmin"),),
}
