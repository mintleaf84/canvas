"""Independent behavior checks for the elastic, tensile and GSFE schemas."""

from contextlib import nullcontext
from functools import partial, wraps
import json
from unittest.mock import patch

import numpy as np

from ase_physics_cases import FCC_BASIS, FCC_CONVENTIONAL, GPA_PER_EV_A3, SIGMA
from ase_physics_cases import _calculator, _structure


BOND = SIGMA * 2 ** (1 / 6)
EV_ANG_TO_NN = 1.602176634
RANGE = 0.001
POINTS = 7
AXES = "xyz"


def _observed_lj(function):
    @wraps(function)
    def run(provider, directory, **options):
        calc = _calculator(provider)
        try:
            return function(provider, directory, calc, **options)
        finally:
            (directory / "metrics.json").write_text(json.dumps(calc.audit) + "\n")
    return run


@_observed_lj
def wire_elastic(provider, directory, calc, *, order=2, axis="y", method="stress"):
    n = AXES.index(axis)
    size = np.full(3, 12.)
    size[n] = BOND
    # An all-periodic POSCAR-like box makes periodic_axis a meaningful control.
    lattice = np.diag(size)
    atoms = _structure(provider, lattice, [[0, 0, 0]])
    half = POINTS // 2
    strain = RANGE * np.arange(-half, half + 1) / half
    if order == 2:
        strain = strain[strain != 0]
    if provider == "ase":
        samples, energies = [], []
        for delta in strain:
            state = atoms.copy()
            state.calc = calc
            lam = np.sqrt(1 + 2 * delta) if order == 3 else 1 + delta
            cell = lattice.copy()
            cell[n] *= lam
            state.set_cell(cell, scale_atoms=True)
            energies.append(state.get_potential_energy())
            axial = state.get_stress(voigt=False)[n, n] * 144
            samples.append(axial / lam if order == 3 else axial)
        if method == "stress":
            polynomial = np.polynomial.polynomial.polyfit(strain, samples, order-1)
            stiffness = (polynomial[1] if order == 2 else 2 * polynomial[2]) * EV_ANG_TO_NN
        else:
            polynomial = np.polynomial.polynomial.polyfit(strain, energies, order)
            stiffness = (2 if order == 2 else 6) * polynomial[-1] / BOND * EV_ANG_TO_NN
        output = dict(strain=strain, stiffness=stiffness)
        if order == 3 and method == "stress":
            tangent = polynomial[1] * EV_ANG_TO_NN
            output.update(critical=abs(tangent / stiffness), ideal=.5 * tangent * abs(tangent / stiffness))
        return output

    from canvas.soec.engine import SOECEngine
    from canvas.toec.engine import TOECEngine
    task = "soec" if order == 2 else "toec"
    cls = SOECEngine if order == 2 else TOECEngine
    result = cls(atoms, calc, dict(
        lattice_dim="1d", periodic_axis=axis, auto_relax=False, relax_atoms=False,
        strain_range=RANGE, num_points=POINTS, output_prefix="probe",
        output_report="chosen.txt", output_plot="chosen.pdf",
        **{f"{task}_method": method},
    )).run()
    assert (directory / "chosen.txt").stat().st_size > 0
    assert any(p.read_bytes().startswith(b"%PDF") for p in directory.glob("chosen*.pdf"))
    assert (directory / f"probe_{task}_tensors.dat").stat().st_size > 0
    if order == 2:
        assert result.is_1d and result.periodic_axis_1d == n
        stiffness = result.stiffness_1d_nn
    else:
        assert result.dimension == "1d" and result.keys == [(n, n, n)]
        stiffness = result.c111_1d
    output = dict(strain=next(iter(result.raw_curve_data.values()))["strains"], stiffness=stiffness)
    if order == 3 and method == "stress":
        output.update(critical=result.critical_strain_1d, ideal=result.ideal_force_1d)
    return output


@_observed_lj
def sheet_elastic(provider, directory, calc, *, order=2, method="energy"):
    lattice = BOND * np.array([[1., 0, 0], [.5, np.sqrt(3) / 2, 0], [0, 0, 4.]])
    area = np.linalg.norm(np.cross(lattice[0], lattice[1]))
    atoms = _structure(provider, lattice, [[0, 0, 0]], (True, True, False))
    directions = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1],
                           [1, 1, 0], [1, 0, 1], [0, 1, 1]])
    if provider == "ase":
        result = []
        for xx, yy, xy in directions:
            eta = np.array([[xx, xy/2, 0], [xy/2, yy, 0], [0, 0, 0]])
            strains = np.linspace(-.001, .001, 7)
            energies = []
            for delta in strains:
                if order == 3:
                    val, vec = np.linalg.eigh(np.eye(3) + 2*delta*eta)
                    deform = (vec * np.sqrt(val)) @ vec.T
                else:
                    deform = np.eye(3) + delta*eta
                state = atoms.copy()
                state.calc = calc
                state.set_cell(lattice @ deform, scale_atoms=True)
                energies.append(state.get_potential_energy())
            coefficient = np.polynomial.polynomial.polyfit(strains, energies, 5)[order]
            result.append(coefficient * (2 if order == 2 else 6) / area * GPA_PER_EV_A3 * .1)
        return result

    from canvas.soec.engine import SOECEngine
    from canvas.toec.engine import TOECEngine
    task = "soec" if order == 2 else "toec"
    cls = SOECEngine if order == 2 else TOECEngine
    with patch(f"canvas.{task}.result.{task.upper()}Result.plot"):
        result = cls(atoms, calc, dict(
            lattice_dim="2d", auto_relax=False, relax_atoms=False,
            strain_range=RANGE, num_points=POINTS, **{f"{task}_method": method},
        )).run()
    if order == 2:
        assert result.is_2d and result.is_stable
        return np.einsum("ni,nj,ij->n", directions, directions, result.stiffness_2d)
    assert result.dimension == "2d"
    inds = [0, 1, 5]
    tensor = result.toec_tensor_6x6x6[np.ix_(inds, inds, inds)] * np.linalg.norm(lattice[2]) * .1
    return np.einsum("ni,nj,nk,ijk->n", directions, directions, directions, tensor)


@_observed_lj
def tensile_modes(provider, directory, calc, *, mode="z", dimension="3d", transverse=False):
    if dimension == "3d":
        lattice, basis, flags = FCC_CONVENTIONAL, FCC_BASIS, (True,) * 3
        scale = 1.
    elif dimension == "1d":
        lattice, basis, flags = np.diag([12., BOND, 14.]), [[0, 0, 0]], (False, True, False)
        scale = lattice[0, 0] * lattice[2, 2] * .01
    else:
        lattice = BOND * np.array([[1., 0, 0], [.5, np.sqrt(3)/2, 0], [0, 0, 4.]])
        basis, flags = [[0, 0, 0]], (True, True, False)
        scale = lattice[2, 2] * .1
    atoms = _structure(provider, lattice, basis, flags)
    shear = mode.startswith("shear")
    axes = [AXES.index(x) for x in mode.removeprefix("shear_")]
    strains = [0, .01, .02]
    if provider == "ase":
        from scipy.optimize import root
        rows, cells = [], []
        for strain in strains:
            state = atoms.copy()
            state.calc = calc
            if shear:
                deform = np.eye(3)
                deform[axes[1], axes[0]] = strain
                state.set_cell(lattice @ deform, scale_atoms=True)
                stress = state.get_stress(voigt=False)[tuple(axes)]
                true = 2*np.arcsinh(strain/2)
            else:
                factors = np.ones(3)
                factors[axes] += strain
                if transverse:
                    def objective(yz):
                        state.set_cell(np.diag([1 + strain, *yz]) @ lattice, scale_atoms=True)
                        return state.get_stress()[:3][1:]
                    solution = root(objective, [1, 1])
                    assert solution.success
                    factors[1:] = solution.x
                state.set_cell(np.diag(factors) @ lattice, scale_atoms=True)
                stress = np.mean(np.diag(state.get_stress(voigt=False))[axes])
                true = np.log1p(strain)
            rows.append([strain, true, stress*GPA_PER_EV_A3*scale, state.get_potential_energy(),
                         state.get_volume()])
            cells.append(state.cell.array.copy())
        return dict(curve=rows, cells=cells)

    from canvas.tensile.engine import TensileEngine
    params = dict(
        deformation_mode=mode, lattice_dim=dimension, relax_transverse=transverse,
        noise_amplitude=0, max_strain=.02, strain_step=.01,
        transverse_stress_tol=1e-6, max_trans_cycles=80, effective_modulus=50.,
        transverse_damping=.8, output_report="chosen-report.txt", output_plot="chosen-plot.pdf",
        output_prefix="probe",
    )
    with patch("canvas.tensile.result.TensileResult.plot") if not transverse else nullcontext():
        result = TensileEngine(atoms, calc, params).run()
    written = np.loadtxt(next(directory.glob("probe_*_curve.dat")))
    if transverse:
        assert (directory / "chosen-report.txt").is_file()
        assert any(p.read_bytes().startswith(b"%PDF") for p in directory.glob("chosen-plot*.pdf"))
    return dict(curve=written[:, :5], cells=[s.lattice for s in result.structures])


class RegistryPotential:
    """Periodic two-layer test potential with an exactly band-limited slip surface."""
    def __init__(self, slip):
        self.slip = slip
        self.calls = 0

    def compute(self, structure, **kwargs):
        self.calls += 1
        relative = structure.frac_coords[1] - structure.frac_coords[0]
        u, v = relative[list(self.slip)]
        energy = .21 * (1 - np.cos(2*np.pi*u)) + .13 * (1 - np.cos(2*np.pi*v))
        derivative = np.zeros(3)
        derivative[list(self.slip)] = 2*np.pi*np.array([.21*np.sin(2*np.pi*u), .13*np.sin(2*np.pi*v)])
        force = derivative @ np.linalg.inv(structure.lattice).T
        return energy, np.stack((force, -force)), np.zeros((3, 3))


def gsfe_surface(provider, directory, *, normal="z", stress_method="fft_gradient"):
    n = AXES.index(normal)
    slip = tuple(i for i in range(3) if i != n)
    # A shear component in the in-plane cell exposes Cartesian-gradient errors.
    inplane = np.array([[5.0, 0], [1.3, 6.2]])
    lattice = np.diag([16.] * 3)
    lattice[np.ix_(slip, slip)] = inplane
    fractional = np.full((2, 3), .2)
    fractional[1, n] += .24
    if normal == "z":
        fractional[1, slip[0]] += .12
    grid, spacing = (5, 7), .81

    def coordinates(shape):
        return np.stack(np.meshgrid(*(np.arange(m)/m for m in shape), indexing="ij"), axis=-1)

    def gamma(uv):
        return 16021.76634 / np.linalg.det(inplane) * (
            .21 * (1 - np.cos(2*np.pi*uv[..., 0])) + .13 * (1 - np.cos(2*np.pi*uv[..., 1]))
        )

    if provider == "ase":
        uv = coordinates(grid)
        fine = np.maximum(6, np.ceil(np.linalg.norm(inplane, axis=1)/spacing)).astype(int)
        deriv_scale = 2*np.pi*np.ones(2)
        if stress_method == "finite_diff":
            deriv_scale = np.array(grid) * np.sin(2*np.pi/np.array(grid))
        grad = 16021.76634 / np.linalg.det(inplane) * np.sin(2*np.pi*uv) * np.array([.21,.13]) * deriv_scale
        stress = -.01 * np.linalg.solve(inplane, grad.reshape(-1, 2).T).T.reshape(*grid, 2)
        return dict(gamma=gamma(uv), tau=stress, dense=gamma(coordinates(fine)),
                    area=np.linalg.det(inplane), ground=[0, 0], partition=[[1], [0]])

    from canvas.gsfe.engine import GSFEngine
    flags = tuple(i != n for i in range(3))
    atoms = _structure(provider, lattice, fractional, flags)
    calc = RegistryPotential(slip)
    params = dict(
        normal_axis=normal, layer_mode="auto" if normal == "z" else "manual",
        slide_layer=1, z_gap_threshold=2.0, grid_mesh=grid, relax_mode="clamped" if normal == "z" else "rigid",
        calc_shear_stress=True, stress_method=stress_method, fft_interpolate=True,
        interp_spacing=spacing, calibrate_aa=(normal == "z"), output_prefix="probe",
        ground_state_filename="chosen-ground.vasp", export_ground_state=True,
        output_report="chosen.txt", output_plot="chosen.pdf",
        **({"x": dict(slide_atoms="2", fixed_atoms="1"),
            "y": dict(select_y_range="6.8, 7.3"),
            "z": {}}[normal]),
    )
    try:
        engine = GSFEngine(atoms, calc, params)
        if normal == "z":
            assert engine.layer_analyzer.total_layers == 2
        result = engine.run()
        assert (directory / "chosen-ground.vasp").stat().st_size > 0
        assert (directory / "chosen.txt").stat().st_size > 0
        assert (directory / "probe_gsfe_grid.grd").stat().st_size > 0
        assert any(p.read_bytes().startswith(b"%PDF") for p in directory.glob("chosen*.pdf"))
        if normal == "z":
            before = calc.calls
            with patch("canvas.gsfe.result.GSFEResult.plot"):
                restored = GSFEngine(atoms, calc, {**params, "resume_calc": True}).run()
            assert calc.calls == before
            np.testing.assert_array_equal(restored.energies, result.energies)
        return dict(gamma=result.gamma_mj_per_m2.reshape(grid),
                    tau=np.stack((result.shear_stress_x, result.shear_stress_y), axis=-1),
                    dense=result.interp_gamma.reshape(result.interp_grid_shape),
                    area=result.slip_area, ground=result.ground_state_shift,
                    partition=[result.mobile_indices, result.fixed_indices])
    finally:
        (directory / "metrics.json").write_text(json.dumps({"force_evaluations":calc.calls}))


CASES = [
    (f"schema_wire_{task}_{method}_{axis}", f"{task.upper()}Engine.run",
     "ASE LJ stress and strain-energy fit", "ASE calculator + numerical reference",
     "Axial stiffness, sampling grid and 1D nonlinear mechanical response", "nN", 2e-5, 1e-6,
     partial(wire_elastic, order=order, axis=axis, method=method))
    for task, order in (("soec",2),("toec",3))
    for axis, method in (("x","energy"),("y","stress"),("z","stress"))
] + [
    (f"schema_sheet_{task}_{method}", f"{task.upper()}Engine.run",
     "ASE LJ finite strain-energy derivatives", "ASE calculator + numerical reference",
     "In-plane elastic tensor contractions with vacuum removed", "N/m", .02, 2e-4,
     partial(sheet_elastic, order=order, method=method))
    for task, order, method in (("soec",2,"energy"),("soec",2,"stress"),("toec",3,"energy"),("toec",3,"stress"))
] + [
    (f"schema_tensile_{mode}_{dim}" + ("_free" if free else ""), "TensileEngine.run",
     "ASE LJ Cauchy stress + explicit affine cell or transverse root", "ASE calculator + numerical reference",
     "Cell, strain, stress, volume and energy of every loading step", "Å, GPa, N/m, nN, eV", 2e-6, 2e-6,
     partial(tensile_modes, mode=mode, dimension=dim, transverse=free))
    for mode, dim, free in [
        *[(m,"3d",False) for m in ("x","y","z","xy","yz","xz","xyz","shear_yz","shear_xz")],
        ("y","1d",False), ("xy","2d",False), ("x","3d",True),
    ]
] + [
    (f"schema_gsfe_{normal}_{method}", "GSFEngine.run",
     "closed-form periodic energy and stress on an oblique cell", "analytic",
     "Grid and Fourier interpolation, restored stress and minimum registry", "mJ/m², GPa, Å²", 2e-6, 1e-7,
     partial(gsfe_surface, normal=normal, stress_method=method))
    for normal, method in [("z","fft_gradient"),("x","finite_diff"),("y","finite_diff")]
]


CASE_OPTIONS = {}
for task in ("soec", "toec"):
    for axis, method in (("x","energy"),("y","stress"),("z","stress")):
        CASE_OPTIONS[f"schema_wire_{task}_{method}_{axis}"] = (
            (task,"lattice_dim","1d"),(task,"periodic_axis",axis),(task,f"{task}_method",method),
            *((task,key,"parameter") for key in ("strain_range","num_points","output_prefix","output_report","output_plot")),
        )
    for method in ("energy","stress"):
        CASE_OPTIONS[f"schema_sheet_{task}_{method}"] = ((task,"lattice_dim","2d"),(task,f"{task}_method",method))
for mode, dim, free in [
    *[(m,"3d",False) for m in ("x","y","z","xy","yz","xz","xyz","shear_yz","shear_xz")],
    ("y","1d",False), ("xy","2d",False), ("x","3d",True),
]:
    key = f"schema_tensile_{mode}_{dim}" + ("_free" if free else "")
    CASE_OPTIONS[key] = (("tensile","deformation_mode",mode),("tensile","lattice_dim",dim))
    if free:
        CASE_OPTIONS[key] += tuple(("tensile",name,"parameter") for name in (
            "relax_transverse","transverse_stress_tol","output_prefix","output_report","output_plot",
        ))
for normal, method in [("z","fft_gradient"),("x","finite_diff"),("y","finite_diff")]:
    CASE_OPTIONS[f"schema_gsfe_{normal}_{method}"] = (
        ("gsfe","normal_axis",normal),("gsfe","stress_method",method),
        ("gsfe","relax_mode","clamped" if normal=="z" else "rigid"),
        *(("gsfe",key,"parameter") for key in (
            "grid_mesh","calc_shear_stress","fft_interpolate","interp_spacing","ground_state_filename",
            "export_ground_state","output_prefix","output_report","output_plot",
        )),
        *(("gsfe",key,"parameter") for key in {
            "z": ("calibrate_aa","resume_calc","slide_layer","z_gap_threshold"),
            "x": ("slide_atoms","fixed_atoms"),
            "y": ("select_y_range",),
        }[normal]),
        *({"z": (("gsfe","layer_mode","auto"),),
           "x": (), "y": (("gsfe","layer_mode","manual"),)}[normal]),
    )
