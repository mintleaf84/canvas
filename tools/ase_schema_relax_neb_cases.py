"""Independent relaxation and NEB checks of nondefault execution settings."""

from contextlib import redirect_stdout
from functools import partial, wraps
from io import StringIO
import json
import re
from unittest.mock import patch

import numpy as np

from ase_physics_cases import SIGMA, _calculator, _double_well, _structure


BOND = SIGMA * 2 ** (1 / 6)
FMAX = 5e-6
OPTIMIZERS = ("lbfgs", "cg", "sd", "fire", "quickmin", "precon_fire")
AXES = "xyz"


def _observed(function):
    @wraps(function)
    def run(provider, directory, **options):
        calc = _calculator(provider)
        try:
            return function(provider, directory, calc, **options)
        finally:
            (directory / "metrics.json").write_text(json.dumps(calc.audit) + "\n")
    return run


@_observed
def relax_solver(provider, directory, calc, *, method="lbfgs"):
    lattice = np.eye(3) * 14
    coords = np.array([[3., 4., 5.], [3. + BOND + .12, 4., 5.]])
    atoms = _structure(provider, lattice, coords / 14, (False,) * 3)
    if provider == "ase":
        from ase.constraints import FixAtoms
        from ase.optimize import BFGS

        atoms.calc = calc
        atoms.set_constraint(FixAtoms(indices=[0]))
        extras = {}
        if method == "lbfgs":
            copy = atoms.copy()
            copy.calc = calc
            for step_size in (.01, .0105):
                copy.positions[1] += step_size * copy.get_forces()[1]
            extras["warmup_position"] = copy.positions[1]
        assert BFGS(atoms, logfile=None).run(fmax=FMAX / 10, steps=120)
        return dict(coords=atoms.positions, energy=atoms.get_potential_energy(), **extras)

    from canvas.relax.engine import RelaxEngine
    atoms.selective_mask = np.array([[False] * 3, [True] * 3])
    tracking = method == "lbfgs"
    params = dict(
        relax_mode="positions", relax_method="single", optimizer_type=method,
        precon_type="exp" if method == "fire" else "none",
        sd_steps=2 if tracking else 0, relax_steps=2200, force_tol=FMAX,
        max_step=.025, grad_tol=1e-8, traj_interval=2 if tracking else 0,
        output_structure="picked.vasp" if tracking else False,
        output_trajectory="picked.extxyz" if tracking else None,
        output_prefix="probe",
    )
    with patch("canvas.relax.result.RelaxResult.plot"):
        engine = RelaxEngine(atoms, calc, params)
        result = engine.run()
    assert result.converged and result.final_fmax < FMAX, result.termination_reason
    if method in ("fire", "precon_fire"):
        assert engine.optimizer.precon_obj is not None
    else:
        assert engine.optimizer.precon_obj is None
    extras = {}
    if tracking:
        from canvas.core.structure import read_poscar
        trace = (directory / "picked.extxyz").read_text().splitlines()
        step_lines = [line for line in trace if line.startswith("Lattice=")]
        assert len(step_lines) >= 2
        steps = [int(re.search(r"\bstep=(\d+)", line, flags=re.IGNORECASE)[1]) for line in step_lines]
        assert np.all(np.diff(steps[:-1]) == 2) and 0 < steps[-1] - steps[-2] <= 2, steps
        assert steps[-1] == result.total_steps
        tracked = np.array([[float(x) for x in trace[i + 2].split()[1:4]]
                            for i, line in enumerate(trace) if line.startswith("Lattice=")])
        assert np.max(np.linalg.norm(np.diff(tracked, axis=0), axis=1)) <= .051
        saved = read_poscar(directory / "picked.vasp")
        np.testing.assert_allclose(saved.cart_coords, result.structure.cart_coords, atol=1e-9)
        assert (directory / "probe_relax_convergence.dat").stat().st_size > 0
        extras["warmup_position"] = tracked[1]
    return dict(coords=result.structure.cart_coords, energy=result.final_energy, **extras)


@_observed
def relax_stop(provider, directory, calc, *, stop):
    coords = np.array([[3., 4., 5.], [3. + BOND + .12, 4., 5.]])
    atoms = _structure(provider, np.eye(3)*14, coords/14, (False,) * 3)
    expected_steps = {"iterations": 3, "gradient": 0, "energy": 1}
    step_cap = 1e-4
    if provider == "ase":
        if stop == "geometry":
            assert atoms.get_distance(0, 1) < BOND + .13
            return dict(blocked=True, calls=0)
        steps = expected_steps[stop]
        atoms.positions[1, 0] -= steps*step_cap
        atoms.calc = calc
        return dict(coords=atoms.positions, steps=steps, energy=atoms.get_potential_energy())

    from canvas.relax.optimizer import StructureOptimizer
    from canvas.relax.solvers import InvalidGeometry

    atoms.selective_mask = np.array([[False] * 3, [True] * 3])
    settings = {
        "iterations": {"optimizer_type":"sd", "relax_steps":3, "print_interval":2},
        "gradient": {"grad_tol": 1.},
        "energy": {"lbfgs_factor": 1e17},
        "geometry": {"min_distance": BOND + .13},
    }[stop]
    params = dict(force_tol=1e-10, max_step=step_cap, relax_mode="positions",
                  print_interval=0, traj_interval=0, output_structure=False)
    engine = StructureOptimizer(atoms, calc, {**params, **settings})
    if stop == "geometry":
        try:
            engine.run()
        except InvalidGeometry as error:
            assert "overlapping" in str(error)
            return dict(blocked=True, calls=calc.audit["calculator_calls"])
        raise AssertionError("Geometry guard accepted the short pair")

    with redirect_stdout(StringIO()) as output:
        final = engine.run()
    result = engine.result
    assert not result.converged
    if stop == "iterations":
        printed = re.findall(r"^\s*(\d+)\s+\|", output.getvalue(), flags=re.MULTILINE)
        assert printed == ["0","2"], printed
    else:
        reason = "projected gradient tolerance" if stop == "gradient" else "energy change tolerance"
        assert reason in result.termination_reason
    return dict(coords=final.cart_coords, steps=result.total_steps, energy=result.final_energy)


@_observed
def relax_axes(provider, directory, calc, *, axes="xy", isochoric=False, both=False):
    idx = [AXES.index(axis) for axis in axes]
    flags = tuple(i in idx for i in range(3))
    size = np.full(3, 12.)
    size[idx] = BOND * np.array([1.02, .98, 1.03])[:len(idx)]
    if isochoric:
        size = np.array([1.04, .985, 1 / (1.04 * .985)]) * BOND
    lattice = np.diag(size)
    initial = [[0., 0., 0.]]
    if both:
        initial.append([0, 0, (BOND + .12) / size[2]])
    atoms = _structure(provider, lattice, initial, flags)
    if provider == "ase":
        minimum = atoms.copy()
        minimum.calc = calc
        relaxed_size = size.copy()
        relaxed_size[idx] = BOND
        minimum.set_cell(np.diag(relaxed_size), scale_atoms=True)
        if both:
            # Cell interactions and the internal bond are disjoint under the LJ cutoff.
            midpoint = minimum.positions[:, 2].mean()
            minimum.positions[:, 2] = [midpoint - BOND/2, midpoint + BOND/2]
        return dict(cell=minimum.cell.array, energy=minimum.get_potential_energy(),
                    distance=minimum.get_distance(0, 1) if both else 0.)

    from canvas.relax.optimizer import StructureOptimizer
    options = {}
    if len(idx) == 1:
        options["axial_force_tol"] = 1e-6
    elif len(idx) == 2:
        options["in_plane_stress_tol"] = 1e-6
    engine = StructureOptimizer(atoms, calc, dict(
        relax_mode="both" if both else "lattice", cell_filter="frechet", relax_axes=axes,
        fix_volume=isochoric, force_tol=1e-6, stress_tol=1e-5, grad_tol=1e-10,
        max_iters=125, output_structure=False, traj_interval=0, print_interval=0,
        **options,
    ))
    final = engine.run()
    result = engine.result
    assert result.converged, result.termination_reason
    if isochoric:
        np.testing.assert_allclose(final.volume, np.linalg.det(lattice), rtol=1e-12)
    if options:
        assert result.final_cell_residual < 1e-6
        assert result.cell_residual_unit == ("nN" if len(idx) == 1 else "N/m")
    coords = final.cart_coords
    return dict(cell=final.lattice, energy=result.final_energy,
                distance=np.linalg.norm(coords[0]-coords[1]) if both else 0.)


def _saddle_eval(positions, curved):
    if curved:
        return _double_well(np.asarray(positions)[-1:])
    x, y, z = positions[-1] - 4.
    energy = .5 * (x*x - 1)**2 + .2*y*y + 2*z*z
    forces = -np.array([[2*x*(x*x - 1), .4*y, 4*z]])
    return float(energy), forces


class SaddlePotential:
    """One mobile atom in a fixed analytic double well."""
    def __init__(self, curved):
        self.curved = curved
        self._calls = 0

    def compute(self, atoms):
        self._calls += 1
        energy, forces = _saddle_eval(atoms.cart_coords, self.curved)
        return energy, np.vstack((np.zeros((atoms.num_atoms - 1, 3)), forces)), None


def _endpoints(provider, *, anchor):
    basis = [[.1, .1, .1]] if anchor else []
    box = np.eye(3) * 8
    return [_structure(provider, box, [*basis, [x/8, .5, .5]], (False,) * 3)
            for x in (3., 5.)]


def neb_vibrational(provider, directory, *, spline="hermite"):
    initial, final = _endpoints(provider, anchor=True)
    frequency_cutoff = 2.0 if spline == "hermite" else 4.0
    if provider == "ase":
        from ase import units
        from ase.calculators.calculator import Calculator, all_changes
        from ase.vibrations import Vibrations

        class ReferenceWell(Calculator):
            implemented_properties = ["energy", "forces"]

            def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
                super().calculate(atoms, properties, system_changes)
                e, forces = _saddle_eval(self.atoms.positions, False)
                self.results.update(energy=e, forces=np.vstack((np.zeros((1,3)), forces)))

        ts = initial.copy()
        ts.positions[1, 0] = 4.
        ts.calc = ReferenceWell()
        vib = Vibrations(ts, indices=[1], delta=.03, name=str(directory / "ase-vib"))
        vib.run()
        frequency = vib.get_energies() / (units._hplanck / units._e * 1e12)
        signed = frequency.real - frequency.imag
        return dict(freq=signed, barrier=.5, imaginary=int(np.count_nonzero(signed < -frequency_cutoff)))

    from canvas.neb.engine import NEBEngine
    from canvas.neb.plotter import NEBPlotter
    potential = SaddlePotential(False)
    try:
        params = dict(
            final_structure=final, image_count=3, interp_method="linear", use_mic=False,
            select_atoms="2", optimizer_type="fire", force_tol=1e-6,
            climb_image=True, run_vibrational=True, vib_step_size=.03,
            freq_cutoff_thz=frequency_cutoff, spline_method=spline, max_iters=12,
            output_prefix="chosen", output_report="picked-report.txt", output_plot="picked-plot.pdf",
        )
        methods = []
        interpolate_path = NEBPlotter._interpolate_path

        def record(plotter, dists, energies, method, **options):
            methods.append(method)
            return interpolate_path(plotter, dists, energies, method, **options)

        with patch.object(NEBPlotter, "_interpolate_path", record):
            result = NEBEngine(initial, potential, params).run()
        assert result.is_converged and result.climbing_active
        assert methods and set(methods) == {spline}
        assert (directory / "chosen_mep.dat").is_file()
        assert (directory / "picked-report.txt").is_file()
        assert (directory / "picked-plot.pdf").read_bytes().startswith(b"%PDF")
        vib = (directory / "chosen_ts_vibrational_report.txt").read_text()
        count = int(re.search(r"Number of Imaginary Frequencies\s*:\s*(\d+)", vib)[1])
        modes = re.findall(r"^\s*\d+\s*\|\s*([-\d.]+)\s*\|", vib.split("HARMONIC TST RATE CONSTANTS")[0], re.MULTILINE)
        return dict(freq=list(map(float, modes)), barrier=result.forward_barrier, imaginary=count)
    finally:
        (directory / "metrics.json").write_text(json.dumps({"force_evaluations":potential._calls}))


def neb_resume(provider, directory, *, complete):
    initial, final = _endpoints(provider, anchor=False)
    if provider == "ase":
        # The exact straight saddle is known. The bowed path must still be
        # unconverged after a single tiny FIRE update.
        return dict(converged=complete, checkpoint="completed" if complete else "running")

    from canvas.neb.engine import NEBEngine
    potential = SaddlePotential(not complete)
    max_iters = 12 if complete else 1
    params = dict(
        final_structure=final, image_count=3, interp_method="linear", use_mic=False,
        force_tol=1e-6, max_iters=max_iters, dt_init=.05, max_step=.01,
        climb_min_iters=2, climb_threshold=1e-4, output_prefix="probe",
    )
    with patch("canvas.neb.plotter.NEBPlotter.plot_mep"), patch("canvas.neb.plotter.NEBPlotter.plot_summary"):
        original = NEBEngine(initial, potential, params).run()
        checkpoint = json.loads((directory / "checkpoint.json").read_text())
        assert checkpoint["completed_step"] == 1
        before = potential._calls
        restored = NEBEngine(initial, potential, {**params, "resume_calc": True}).run()
    (directory / "metrics.json").write_text(json.dumps({"force_evaluations":potential._calls}))
    np.testing.assert_allclose(original.energies, restored.energies, atol=1e-13)
    np.testing.assert_allclose(original.projected_forces, restored.projected_forces, atol=1e-13)
    np.testing.assert_allclose(np.linalg.norm(restored.tangents, axis=(1, 2)), 1., atol=1e-13)
    assert potential._calls == before
    assert original.is_converged == restored.is_converged
    return dict(converged=restored.is_converged, checkpoint=checkpoint["status"])


def neb_adaptive_forces(provider, directory, *, adaptive):
    initial, final = _endpoints(provider, anchor=False)
    coords = np.array([3., 3.35, 4., 4.45, 5.])
    energies = np.array([0., .18, .5, .39, .2])
    truth = np.zeros((5, 1, 3))
    if provider == "ase":
        # Straight orthogonal path with analytically known unequal segment lengths.
        springs = np.array([.1, .6, .1 + .5 * (.39-.2)/(.5-.2)]) if adaptive else .31
        return np.diff(coords, n=2) * springs

    from canvas.neb.engine import NEBEngine
    engine = NEBEngine(initial, SaddlePotential(False), dict(
        final_structure=final, image_count=3, adaptive_springs=adaptive,
        spring_constant=.31, spring_k_min=.1, spring_k_max=.6,
        interp_method="linear", use_mic=False, climb_image=False,
    ))
    path = [np.array([[x,4.,4.]]) for x in coords]
    projected, _, _ = engine.force_engine.project_forces(path, energies, truth, climbing_active=False)
    return np.array(projected)[:, 0, 0]


CASES = [
    (f"schema_relax_solver_{method}", "RelaxEngine.run", "ase.optimize.BFGS",
     "independent optimization endpoint", "Pinned dimer relaxed geometry and energy",
     "Å, eV", 2e-5, 1e-6, partial(relax_solver, method=method))
    for method in OPTIMIZERS
] + [
    (f"schema_relax_stop_{stop}", "StructureOptimizer.run",
     "ASE LJ and analytic step/geometry limits", "ASE calculator + analytic reference",
     "Accepted steps and endpoint or rejection before any force call",
     "Å, eV, step count", 2e-7, 1e-8, partial(relax_stop, stop=stop))
    for stop in ("iterations", "gradient", "energy", "geometry")
] + [
    (f"schema_relax_axes_{axes}" + ("_volume" if volume else "_both" if both else ""),
     "StructureOptimizer.run", "ASE LJ exact equilibrium of isolated axial and internal bonds",
     "ASE calculator + analytic reference", "Active cell axes, volume constraint and atomic relaxation",
     "Å, eV", 2e-5, 1e-6, partial(relax_axes, axes=axes, isochoric=volume, both=both))
    for axes, volume, both in [("x",False,False),("y",False,False),("z",False,False),
                               ("xy",False,False),("xyz",True,False),("x",False,True)]
] + [
    (f"schema_neb_vibrational_{spline}", "NEBEngine.run + TSVibrationalAnalyzer",
     "ase.vibrations.Vibrations + analytic saddle", "ASE components + analytic reference",
     "Anchored saddle finite-difference spectrum, output and spline selection",
     "THz, eV", 1e-4, 1e-6, partial(neb_vibrational, spline=spline))
    for spline in ("hermite", "pchip")
] + [
    (f"schema_neb_resume_{'complete' if complete else 'budget'}", "NEBEngine.run",
     "analytic straight saddle and interrupted curved path", "analytic",
     "Coherent checkpoint status and zero additional force calls on replay",
     "status", 0, 0, partial(neb_resume, complete=complete))
    for complete in (True, False)
] + [
    (f"schema_neb_springs_{'adaptive' if adaptive else 'fixed'}", "NEBEngine / NEBForceEngine.project_forces",
     "analytic unequal-segment spring force", "analytic", "Unequal-segment restoring force",
     "eV/Å", 1e-12, 1e-10, partial(neb_adaptive_forces, adaptive=adaptive))
    for adaptive in (True,False)
]

CASE_OPTIONS = {
    f"schema_relax_solver_{method}": (("relax","optimizer_type",method),("relax","relax_method","single"))
    for method in OPTIMIZERS
}
CASE_OPTIONS["schema_relax_solver_lbfgs"] += tuple(("relax",key,"parameter") for key in (
    "output_prefix","output_structure","output_trajectory","traj_interval","max_step","force_tol","sd_steps",
))
CASE_OPTIONS["schema_relax_solver_lbfgs"] += (("relax","precon_type","none"),)
for stop, parameter in (("iterations","relax_steps"),("gradient","grad_tol"),
                        ("energy","lbfgs_factor"),("geometry","min_distance")):
    CASE_OPTIONS[f"schema_relax_stop_{stop}"] = (("relax",parameter,"parameter"),)
CASE_OPTIONS["schema_relax_stop_iterations"] += (("relax","print_interval","parameter"),)
CASE_OPTIONS["schema_relax_solver_fire"] += (("relax","precon_type","exp"),)
for axes, volume, both in [("x",False,False),("y",False,False),("z",False,False),
                           ("xy",False,False),("xyz",True,False),("x",False,True)]:
    name=f"schema_relax_axes_{axes}" + ("_volume" if volume else "_both" if both else "")
    CASE_OPTIONS[name] = (("relax","relax_axes",axes),("relax","cell_filter","frechet"),
                          ("relax","relax_mode","both" if both else "lattice"))
    if volume:
        CASE_OPTIONS[name] += (("relax","fix_volume","parameter"),)
    if len(axes) == 1:
        CASE_OPTIONS[name] += (("relax","axial_force_tol","parameter"),)
    elif len(axes) == 2:
        CASE_OPTIONS[name] += (("relax","in_plane_stress_tol","parameter"),)
for spline in ("hermite","pchip"):
    CASE_OPTIONS[f"schema_neb_vibrational_{spline}"] = (
        ("neb","spline_method",spline),("neb","optimizer_type","fire"),
        *(("neb",key,"parameter") for key in (
            "run_vibrational","vib_step_size","freq_cutoff_thz","output_prefix","output_report","output_plot",
        )),
    )
for status in ("complete","budget"):
    CASE_OPTIONS[f"schema_neb_resume_{status}"] = (("neb","resume_calc","parameter"),
                                                ("neb","max_iters","parameter"))
CASE_OPTIONS["schema_neb_springs_fixed"] = (("neb","spring_constant","parameter"),)
CASE_OPTIONS["schema_neb_springs_adaptive"] = tuple(("neb",key,"parameter") for key in (
    "adaptive_springs","spring_k_min","spring_k_max",
))
