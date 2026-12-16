"""Independent reference probes for remaining mechanics and elastic APIs."""

from functools import partial
from importlib import import_module
from itertools import combinations, combinations_with_replacement, permutations, product
import json

import numpy as np

from ase_physics_cases import _calculator, _structure, FCC_PRIMITIVE, GPA_PER_EV_A3


CASES = []
CASE_ROWS = {}
EXISTING_CASE_ROWS = {}


def api(owner, *names, exported=()):
    return (
        *((f"canvas.{owner}.{name}", "module-level API candidate", f"canvas.{owner}")
          for name in names),
        *((f"canvas.{name}", "public export", f"canvas.{owner}") for name in exported),
    )


def schema(task, *names, **options):
    return (
        *((f"task:{task}.{name}", "parameter", "") for name in names),
        *((f"task:{task}.{name}", option, "") for name, values in options.items()
          for option in values),
    )


def register(name, rows, reference, observable, unit, function, atol=1e-8, rtol=1e-8):
    case_id = f"closure_mechanics_{name}"
    CASE_ROWS[case_id] = rows
    CASES.append((case_id, rows[0][0], reference, "independent reference",
                  observable, unit, atol, rtol, function))


def eos_models(provider, directory):
    volume = np.linspace(13, 25, 13)
    e0, b0, bp, v0 = -4.2, .57, 4.4, 19.
    bpp = -.08
    regular = {
        "murnaghan": "murnaghan",
        "bm3": "birchmurnaghan",
        "vinet": "vinet",
        "poirier_tarantola": "pouriertarantola",
        "anton_schmidt": "anton_schmidt",
    }
    singular = {"murnaghan": (0., 1.), "vinet": (1.,), "anton_schmidt": (2.,)}
    coeff = [8., -60., 53., 45.]
    if provider == "ase":
        from ase import eos
        from scipy.integrate import quad

        result = {name: getattr(eos, fn)(volume, e0, b0, bp, v0) for name, fn in regular.items()}
        result["parabolic"] = e0 + b0 * (volume - v0) ** 2 / (2 * v0)
        def pressure_bm4(v):
            f = (np.cbrt(v0 / v) ** 2 - 1) / 2
            q = b0 * GPA_PER_EV_A3 * bpp + bp ** 2 - 7 * bp + 143 / 9
            return 3 * b0 * f * (1 + 2 * f) ** 2.5 * (1 + 1.5 * (bp - 4) * f + 1.5 * q * f**2)
        result["bm4"] = [e0 - quad(pressure_bm4, v0, v)[0] for v in volume]
        result["sj"] = np.polynomial.polynomial.polyval(np.cbrt(1 / volume), coeff)
        slopes = {
            ("murnaghan", 0.): lambda v: b0 * np.log(v / v0),
            ("murnaghan", 1.): lambda v: b0 * (1 - v0 / v),
            ("vinet", 1.): lambda v: 3*b0 * (np.cbrt(v/v0)-1) / np.cbrt(v/v0)**2,
            ("anton_schmidt", 2.): lambda v: b0 * (v0 / v) * np.log(v / v0),
        }
        for (model, limit), deriv in slopes.items():
            result[f"{model}_{limit}"] = [e0 + quad(deriv, v0, v)[0] for v in volume]
        result["birch_murnaghan"] = result["bm3"]
        result["vinet_alias"] = result["vinet"]
        return result

    import canvas
    from canvas.eos import models
    result = {}
    for name in (*regular, "parabolic", "bm4", "sj"):
        attr = f"eos_{name}_energy"
        fn = getattr(models, attr)
        args = {
            "parabolic": (e0, b0 * GPA_PER_EV_A3, v0),
            "bm4": (e0, b0 * GPA_PER_EV_A3, bp, bpp, v0),
            "sj": coeff,
        }.get(name, (e0, b0 * GPA_PER_EV_A3, bp, v0))
        result[name] = fn(volume, *args)
        np.testing.assert_array_equal(getattr(canvas, attr)(volume, *args), result[name])
        for limit in singular.get(name, ()):
            result[f"{name}_{limit}"] = fn(volume, e0, b0 * GPA_PER_EV_A3, limit, v0)
    result["birch_murnaghan"] = canvas.birch_murnaghan(volume, e0, b0 * GPA_PER_EV_A3, bp, v0)
    result["vinet_alias"] = canvas.vinet(volume, e0, b0 * GPA_PER_EV_A3, bp, v0)
    return result


EOS_ENERGIES = tuple(f"eos_{name}_energy" for name in (
    "parabolic", "murnaghan", "bm3", "bm4", "vinet", "poirier_tarantola", "sj", "anton_schmidt",
))
register("eos_energy", api("eos.models", *EOS_ENERGIES,
                          exported=(*EOS_ENERGIES, "birch_murnaghan", "vinet")),
         "ase.eos, polynomial evaluation and quadrature of analytic pressure",
         "Energy across expansion and compression, including removable limits", "eV", eos_models,
         atol=2e-8)


def eos_fitting(provider, directory):
    from scipy.optimize import curve_fit

    v0, e0, bulk = 20., -3.6, .5
    volume = np.linspace(15., 24., 15)
    t0 = np.cbrt(1 / v0)
    t = np.cbrt(1 / volume)
    energy = e0 + 12. * (t-t0)**2 + 19. * (t-t0)**3
    parabola = e0 + .5 * bulk / v0 * (volume - v0)**2
    if provider == "ase":
        from ase.eos import EquationOfState

        ase_eos = EquationOfState(volume, energy, eos="sj")
        v_fit, e_fit, b_fit = ase_eos.fit()
        pp = np.poly1d(ase_eos.fit0)
        bp = 3 + t0 * pp.deriv(3)(t0) / (3 * pp.deriv(2)(t0))
        return dict(sj=[v_fit, e_fit, b_fit * GPA_PER_EV_A3, bp],
                    sample=pp(t), prior=[e0, bulk * GPA_PER_EV_A3, v0], fits=parabola)

    import canvas
    from canvas.eos.models import EOS_REGISTRY, fit_sjeos, get_eos_bounds, get_eos_initial_guess
    fit = fit_sjeos(volume, energy)
    assert canvas.fit_sjeos(volume, energy) == fit
    guess = get_eos_initial_guess(volume, parabola, "taylor")
    bounds = get_eos_bounds(volume, parabola, "parabolic")
    assert canvas.get_eos_initial_guess(volume, parabola, "taylor") == guess
    assert canvas.get_eos_bounds(volume, parabola, "parabolic") == bounds
    np.testing.assert_allclose(np.array(bounds)[:, 1], [.01, 3000.])
    np.testing.assert_allclose(np.array(bounds)[:, 2], [7.5, 48.])
    for name, model in EOS_REGISTRY.items():
        lo, hi = get_eos_bounds(volume, parabola, name)
        prior = get_eos_initial_guess(volume, parabola, name)
        assert len(lo) == len(hi) == len(prior) == len(model["param_names"])
        assert np.all(np.asarray(lo) < prior) and np.all(np.asarray(prior) < hi)
    popt, _ = curve_fit(EOS_REGISTRY["parabolic"]["energy"], volume, parabola, p0=guess, bounds=bounds)
    return dict(sj=fit[:4], sample=EOS_REGISTRY["sj"]["energy"](volume,*fit[4]),
                prior=guess, fits=EOS_REGISTRY["parabolic"]["energy"](volume,*popt))


EOS_FITS = ("fit_sjeos", "get_eos_initial_guess", "get_eos_bounds")
register("eos_fitting", api("eos.models", *EOS_FITS, exported=EOS_FITS),
         "ase.eos.EquationOfState and exact quadratic minimum",
         "SJEOS minimum and bulk modulus, admissible EOS priors and bounds", "Å³, eV, GPa",
         eos_fitting, atol=2e-6)


def strain_tensor(voigt):
    normal, shear = voigt[:3], voigt[3:] / 2
    out = np.diag(normal)
    tri = np.triu_indices(3, 1)
    out[tri] = shear[::-1]
    out[(tri[1], tri[0])] = shear[::-1]
    return out


def affine_finite(provider, directory):
    from scipy.linalg import sqrtm

    voigt = np.array([.017, -.013, .008, .024, -.01, .019])
    eps = strain_tensor(voigt)
    f_ref = sqrtm(np.eye(3) + 2 * eps)
    frac = [[.13, .28, .31]]
    atoms = _structure(provider, FCC_PRIMITIVE, frac)
    if provider == "ase":
        from ase.stress import voigt_6_to_full_3x3_strain

        eps = voigt_6_to_full_3x3_strain(voigt) - np.eye(3)
        calc = _calculator(provider)
        def deformation(f):
            atoms.set_cell(FCC_PRIMITIVE @ f.T, scale_atoms=True)
            return dict(cell=atoms.cell.array.copy(), coords=atoms.positions.copy())
        affine = deformation(np.eye(3) + eps)
        finite = deformation(f_ref)
        atoms.calc = calc
        # PK2 is the derivative of energy density against Green strain.
        pk2 = []
        for direction in np.eye(6):
            energies = []
            for sign in (1, -1):
                f = sqrtm(np.eye(3) + 2*strain_tensor(voigt + sign*1e-6*direction))
                deformation(f)
                energies.append(atoms.get_potential_energy())
            pk2.append((energies[0]-energies[1])/(2e-6*abs(np.linalg.det(FCC_PRIMITIVE))))
        return dict(eps=[eps]*3, affine=affine, finite=finite, f=f_ref, pk2=pk2)

    import canvas
    from canvas.core.symmetry import voigt_to_strain_tensor
    from canvas.soec import deformations as soec
    from canvas.toec import deformations as toec

    def record(struct):
        return dict(cell=struct.lattice, coords=struct.cart_coords)

    affine = soec.apply_affine_strain(atoms, voigt)
    np.testing.assert_array_equal(canvas.apply_affine_strain(atoms, voigt).lattice, affine.lattice)
    finite, f = toec.apply_finite_strain(atoms, voigt)
    np.testing.assert_allclose(toec.strain_tensor_to_deformation_gradient(eps), f, atol=1e-15)
    _, _, stress = _calculator(provider).compute(finite)
    pk2 = toec.cauchy_to_second_piola_kirchhoff(stress, f)
    return dict(eps=[voigt_to_strain_tensor(voigt), soec.voigt_to_strain_tensor(voigt),
                     toec.voigt_to_strain_tensor(voigt)],
                affine=record(affine), finite=record(finite), f=f,
                pk2=pk2[[0,1,2,1,0,0],[0,1,2,2,2,1]])


register("strain_kinematics", (
    *api("core.symmetry", "voigt_to_strain_tensor"),
    *api("soec.deformations", "apply_affine_strain", "voigt_to_strain_tensor",
         exported=("apply_affine_strain",)),
    *api("toec.deformations", "apply_finite_strain", "voigt_to_strain_tensor",
         "strain_tensor_to_deformation_gradient", "cauchy_to_second_piola_kirchhoff"),
), "ase.Atoms.set_cell, ase.stress and finite differences of ASE LJ energy",
   "Affine and Green strain cell geometry, deformation gradient and work-conjugate stress",
   "Å, eV/Å³", affine_finite)


def strain_modes(provider, directory):
    if provider == "canvas":
        import canvas
        from canvas.soec.deformations import get_energy_strain_modes, get_stress_strain_modes
        from canvas.toec.deformations import get_toec_energy_modes, get_toec_stress_modes

        stress = get_stress_strain_modes()
        energy = get_energy_strain_modes()
        for exported, local in zip(canvas.get_stress_strain_modes(), stress, strict=True):
            np.testing.assert_array_equal(exported[1], local[1])
        for exported, local in zip(canvas.get_energy_strain_modes(), energy, strict=True):
            np.testing.assert_array_equal(exported[2], local[2])
        result = dict(soec_stress=[tuple(np.flatnonzero(v)) for _,v in stress],
                      soec_energy=[key for _,key,_ in energy])
        for dimension, active in (("1d", [2]), ("2d", [0,1,5]), ("3d", list(range(6)))):
            modes = get_toec_stress_modes(dimension, periodic_axis_1d=2)
            cubic = get_toec_energy_modes(dimension, periodic_axis_1d=2)
            keys = list(combinations_with_replacement(active, 3))
            for _, key, v in [*modes, *cubic]:
                assert tuple(np.flatnonzero(v)) == key and np.all(abs(v[list(key)]) == 1)
            matrix = np.array([[v[i]*v[j]*v[k] for i,j,k in keys] for _,_,v in cubic])
            result[dimension] = [len(cubic), int(np.linalg.matrix_rank(matrix)),
                                 [key for _,key,_ in modes]]
        return result

    def subset(indices, count):
        return [key for order in range(1, count+1) for key in combinations(indices,order)]
    return dict(soec_stress=subset(range(6),1), soec_energy=subset(range(6),2),
                **{"1d": [1,1,[(2,)]], "2d": [10,10,subset([0,1,5],2)],
                   "3d": [56,56,[*subset(range(6),2),(0,1,2),(3,4,5)]]})


register("strain_modes", (
    *api("soec.deformations", "get_stress_strain_modes", "get_energy_strain_modes",
         exported=("get_stress_strain_modes", "get_energy_strain_modes")),
    *api("toec.deformations", "get_toec_stress_modes", "get_toec_energy_modes"),
), "independent quadratic subspace and cubic monomial ranks", "Active indices and independent tensor rank",
   "indices", strain_modes, atol=0, rtol=0)


def crystal_symmetry(provider, directory):
    from scipy.spatial.transform import Rotation

    basis_rotation = Rotation.from_euler("zyx", [22., 17., 11.], degrees=True).as_matrix()
    lattice = FCC_PRIMITIVE @ basis_rotation.T
    voigt = np.array([.1, .2, -.3, -.4, .5, .6])
    atoms = _structure(provider, lattice, [[0., 0., 0.]])
    rotations = [
        basis_rotation @ (np.eye(3)[list(order)] * np.array(signs)[:, None]) @ basis_rotation.T
        for order in permutations(range(3)) for signs in product((1, -1), repeat=3)
    ]

    def signature(matrices):
        return sorted(tuple(np.round(matrix.flatten(), 9)) for matrix in matrices)

    def energy_invariance(cls):
        audit = cls(atoms, "3d")
        matrices = []
        for rot in rotations:
            tensor = rot @ strain_tensor(voigt) @ rot.T
            eta = tensor[[0,1,2,1,0,0],[0,1,2,2,2,1]].copy()
            eta[3:] *= 2
            matrices.append([np.prod(eta[list(key)]) * len(set(permutations(key))) for key in audit.keys])
        invariants = np.array(matrices) @ audit.basis
        return int(audit.num_independent), float(np.max(abs(invariants-invariants[0])))

    if provider == "ase":
        return dict(space=[225, "Fm-3m", "m-3m", "Cubic"], rotations=signature(rotations),
                    soec=[3, 0.], toec=[6, 0.],
                    bond=(lambda s: s[[0,1,2,1,0,0],[0,1,2,2,2,1]] * [1,1,1,2,2,2])(
                        basis_rotation @ strain_tensor(voigt) @ basis_rotation.T))

    from canvas.core.symmetry import (
        CrystalSymmetry, CrystalSOECSymmetry, CrystalTOECSymmetry, compute_bond_matrix,
    )
    c = CrystalSymmetry(atoms)
    return dict(space=[c.space_group_number, c.space_group, c.point_group, c.crystal_system],
                rotations=signature(c.rotations), soec=energy_invariance(CrystalSOECSymmetry),
                toec=energy_invariance(CrystalTOECSymmetry),
                bond=compute_bond_matrix(basis_rotation) @ voigt)


register("crystal_symmetry", api("core.symmetry", "CrystalSymmetry", "CrystalSOECSymmetry",
                                 "CrystalTOECSymmetry", "compute_bond_matrix"),
         "analytical rotated FCC point group and polynomial energy invariants",
         "48 rotations, group identifiers, Bond strain transform and dimensions of invariant subspaces",
         "dimensionless", crystal_symmetry)


def elastic_packing(provider, directory):
    pairs = list(combinations_with_replacement(range(6), 2))
    triplets = list(combinations_with_replacement([0,1,5], 3))
    values = np.linspace(-5, 6, len(pairs))
    cubes = np.linspace(2, 8, len(triplets))
    if provider == "ase":
        lookup = dict(zip(triplets, cubes))
        matrix = np.zeros((6,6))
        matrix[np.triu_indices(6)] = values
        matrix += np.triu(matrix, 1).T
        tensor = np.array([lookup.get(tuple(sorted(t)), 0.) for t in np.ndindex(6,6,6)]).reshape(6,6,6)
        return dict(matrix=matrix, tensor=tensor, values=values)

    from canvas.core.symmetry import (
        soec_matrix_to_vector, soec_vector_to_matrix_6x6, toec_vector_to_tensor_6x6x6,
    )
    matrix = soec_vector_to_matrix_6x6(values, pairs)
    return dict(matrix=matrix, tensor=toec_vector_to_tensor_6x6x6(cubes, triplets),
                values=soec_matrix_to_vector(matrix, pairs))


register("elastic_packing", api("core.symmetry", "soec_matrix_to_vector",
                               "soec_vector_to_matrix_6x6", "toec_vector_to_tensor_6x6x6"),
         "independent sorted-index permutations", "Symmetric SOEC and reduced in-plane TOEC expansion",
         "dimensionless", elastic_packing)


def filters(provider, directory, kind, fixed):
    from scipy.linalg import expm

    ref = np.array([[6.4,.3,.2],[.15,6.7,.12],[.08,-.19,6.1]])
    frac = np.array([[.15,.2,.29],[.72,.26,.4]])
    # A boundary-crossing pair exercises both stress and fixed-fraction cell variation.
    feature = np.array([.012,-.017,.024,.037,-.028,.018])
    eps = strain_tensor(feature)
    lat = ref @ expm(eps)
    scale = np.cbrt(np.linalg.det(ref))
    mandel = feature.copy()
    mandel[3:] /= np.sqrt(2)
    if kind == "direct":
        p = lat.ravel() / scale
    else:
        p = mandel * scale
    p = np.r_[p, frac.ravel()]
    n = len(p) - 6
    pressure = 0.0015
    calc = _calculator(provider)
    atoms = _structure(provider, ref, frac)
    if provider == "ase":
        atoms.calc = calc
        def evaluate(x):
            if kind == "direct":
                cell = x[:n].reshape(3,3)*scale
            else:
                v = x[:n] / scale
                cell = ref @ expm(strain_tensor(v * [1,1,1,np.sqrt(2),np.sqrt(2),np.sqrt(2)]))
            if fixed:
                cell *= np.cbrt(np.linalg.det(ref) / np.linalg.det(cell))
            atoms.set_cell(cell)
            atoms.set_scaled_positions(x[n:].reshape(2,3))
            return atoms.get_potential_energy() + (0 if fixed else pressure * atoms.get_volume())
        delta = 2e-6
        gradient = np.array([(evaluate(p+delta*e)-evaluate(p-delta*e))/(2*delta) for e in np.eye(len(p))])
        energy = evaluate(p)
        result = dict(gradient=gradient, energy=energy, cell=atoms.cell.array, coords=atoms.positions)
        if kind == "frechet" and not fixed:
            result.update(pack=mandel*scale, unpack=lat, frechet=gradient[:6]*scale)
        if kind == "direct" and not fixed:
            result["analytic"] = gradient / np.r_[np.ones(9)*scale, np.ones(6)]
        if fixed:
            result["constrained"] = gradient[:n]
        return result

    import canvas
    from canvas.relax import filter as cell_filters
    from canvas.relax.gradients import (frechet_strain_gradient, get_analytical_gradients,
                                       pack_frechet_strain, unpack_frechet_strain,
                                       volume_constrained_cell_gradient)
    cls = cell_filters.UnitCellFilter if kind == "direct" else cell_filters.FrechetCellFilter
    assert getattr(canvas, cls.__name__) is cls
    f = cls(atoms, calc, target_p_gpa=pressure*GPA_PER_EV_A3, fix_volume=fixed)
    f.set_positions(p)
    energy, force, raw_force, stress = f.evaluate()
    result = dict(gradient=-force, energy=energy, cell=atoms.lattice, coords=atoms.cart_coords)
    if kind == "frechet" and not fixed:
        result.update(pack=pack_frechet_strain(lat, ref), unpack=unpack_frechet_strain(mandel*scale,ref),
                      frechet=frechet_strain_gradient(lat, ref, stress + np.eye(3)*pressure))
    if kind == "direct" and not fixed:
        analytic = get_analytical_gradients(atoms, raw_force, stress, pressure*GPA_PER_EV_A3,
                                            "both", np.arange(6))
        np.testing.assert_array_equal(canvas.get_analytical_gradients(
            atoms, raw_force, stress, pressure*GPA_PER_EV_A3, "both", np.arange(6)), analytic)
        result["analytic"] = analytic
    if fixed:
        result["constrained"] = volume_constrained_cell_gradient(
            p[:n], ref, stress, kind, np.ones((3,3), dtype=bool))
    (directory / "metrics.json").write_text(json.dumps(calc.audit))
    return result


register("direct_filter", (
    *api("relax.filter", "UnitCellFilter", exported=("UnitCellFilter",)),
    *api("relax.gradients", "get_analytical_gradients", exported=("get_analytical_gradients",)),
), "centered finite differences of ASE Lennard-Jones enthalpy",
   "Nine cell-basis and six fractional coordinate derivatives under hydrostatic load", "eV, Å",
   partial(filters, kind="direct", fixed=False))
register("frechet_filter", (
    *api("relax.filter", "FrechetCellFilter", exported=("FrechetCellFilter",)),
    *api("relax.gradients", "pack_frechet_strain", "unpack_frechet_strain", "frechet_strain_gradient"),
), "SciPy expm and centered finite differences of ASE Lennard-Jones enthalpy",
   "Six Mandel strains and coupled fractional coordinates under hydrostatic load", "eV, Å",
   partial(filters, kind="frechet", fixed=False), atol=1e-7)
register("isochoric", api("relax.gradients", "volume_constrained_cell_gradient"),
         "centered finite differences of ASE LJ on an independently volume-normalized cell",
         "Isochoric generalized forces for direct and logarithmic lattice parameters", "eV, Å",
         lambda p,d: [filters(p,d,k,True) for k in ("direct","frechet")])


def precon_and_mic(provider, directory):
    from ase.geometry import get_distances

    lattice = [[6.8,.3,.4],[1.3,6.3,.3],[0.,0.,9.]]
    frac = [[.02,.13,.4],[.75,.16,.4],[.48,.51,.61],[.39,.52,.84]]
    atoms = _structure(provider, lattice, frac, (True,True,False))
    probe = np.arange(12).reshape(4,3) / 20 + .4
    if provider == "ase":
        disp, rs = get_distances(atoms.positions, cell=atoms.cell, pbc=atoms.pbc)
        nearest = max(np.min(np.where(np.eye(4),np.inf,rs), axis=1))
        weights = np.where((rs > 1e-6) & (rs < 4.3), np.exp(-1.7*(rs/nearest-1.)),0.)
        p = 2.2*(np.diag(weights.sum(axis=1) + .13) - weights)
        return dict(displacements=disp, distances=rs, nearest=nearest, matrix=p, solved=np.linalg.solve(p,probe))

    import canvas
    from canvas.relax.precon import compute_mic_displacement_matrix, estimate_nearest_neighbor_distance, ExpPrecon
    rs, disp = compute_mic_displacement_matrix(atoms)
    nearest = estimate_nearest_neighbor_distance(atoms)
    assert canvas.estimate_nearest_neighbor_distance(atoms) == nearest and canvas.ExpPrecon is ExpPrecon
    p = ExpPrecon(A=1.7, mu=2.2, c_stab=.13, r_cut=4.3)
    p.build(atoms)
    return dict(displacements=disp, distances=rs, nearest=nearest, matrix=p.P_sparse.toarray(),
                solved=p.solve(probe))


register("precon_mic", api("relax.precon", "compute_mic_displacement_matrix",
                           "estimate_nearest_neighbor_distance", "ExpPrecon",
                           exported=("estimate_nearest_neighbor_distance", "ExpPrecon")),
         "ase.geometry.get_distances and dense weighted graph solves",
         "Skew-cell minimum images and exponential preconditioner", "Å, dimensionless", precon_and_mic)


def projected_stress(provider, directory):
    stress = np.array([[.12,.03,-.01],[.03,-.082,.027],[-.01,.027,.09]])
    mono = _structure(provider, np.diag([4.,5.,13.]), [[.2,.2,.3]], (True,True,False))
    wire = _structure(provider, np.diag([12.,13.,4.]), [[.2,.2,.3]], (False,False,True))
    cubic = _structure(provider, FCC_PRIMITIVE, [[0.,0.,0.]])
    force = np.array([[.12,-.04,.08]])
    if provider == "ase":
        from ase.constraints import FixSymmetry
        from ase.stress import full_3x3_to_voigt_6_stress, voigt_6_to_full_3x3_stress

        constraint = FixSymmetry(cubic)
        projected = full_3x3_to_voigt_6_stress(stress)
        constraint.adjust_stress(cubic, projected)
        constraint.adjust_forces(cubic, force)
        return dict(stress=voigt_6_to_full_3x3_stress(projected), force=force, residual=[
            max(abs(np.linalg.eigvalsh(stress[:2,:2]))) * 13 * 16.02176634,
            abs(stress[2,2]) * 12 * 13 * 1.602176634,
        ])

    import canvas
    from canvas.relax.gradients import SymmetryProjector, low_dimensional_cell_residual
    assert canvas.SymmetryProjector is SymmetryProjector
    s = SymmetryProjector(cubic, symmetry_tol=.002)
    return dict(stress=s.symmetrize_stress(stress), force=s.symmetrize_forces(force),
                residual=[low_dimensional_cell_residual(mono,stress,[0,1],2),
                          low_dimensional_cell_residual(wire,stress,[2],1)])


register("relax_symmetry", api("relax.gradients", "SymmetryProjector", "low_dimensional_cell_residual",
                               exported=("SymmetryProjector",)),
         "ase.constraints.FixSymmetry and surface/line virial reduction",
         "Cubic force/stress projection, surface stress and axial force", "eV/Å, eV/Å³, N/m, nN",
         projected_stress)


def line_solvers(provider, directory):
    lattice = np.eye(3)*10
    frac = [[.2,.3,.4],[.59,.31,.4]]
    atoms = _structure(provider, lattice, frac)
    calc = _calculator(provider)
    if provider == "ase":
        from scipy.linalg import expm

        atoms.calc = calc
        cart = atoms.positions.copy()
        force = atoms.get_forces()[1] @ lattice.T
        sig = atoms.get_stress(voigt=False)
        grad = atoms.get_volume() / 10 * sig
        mandel = grad[[0,1,2,1,0,0],[0,1,2,2,2,1]] * [1,1,1,np.sqrt(2),np.sqrt(2),np.sqrt(2)]
        eps = strain_tensor(-.00011/10 * mandel * [1,1,1,np.sqrt(2),np.sqrt(2),np.sqrt(2)])
        lat = lattice @ expm(eps)
        new_frac = cart @ np.linalg.inv(lattice)
        new_frac[1] += .00071*force
        return dict(cell=lat, coords=new_frac @ lat)

    import canvas
    from canvas.relax.filter import FrechetCellFilter
    from canvas.relax.solvers import LineSolvers
    assert canvas.LineSolvers is LineSolvers
    f = FrechetCellFilter(atoms, calc, free_idx=np.array([3,4,5]))
    LineSolvers.step_steepest_descent(f, alpha_cell=.00011, alpha_pos=.00071)
    result = dict(cell=atoms.lattice.copy(), coords=atoms.cart_coords.copy())
    same = _structure(provider, lattice, frac)
    cg = FrechetCellFilter(same, calc, free_idx=np.array([3,4,5]))
    LineSolvers.run_conjugate_gradient(cg, maxiter=1, alpha_cell=.00011, alpha_pos=.00071)
    np.testing.assert_allclose(same.lattice, result["cell"], atol=1e-13)
    np.testing.assert_allclose(same.cart_coords, result["coords"], atol=1e-13)
    return result


register("line_solvers", api("relax.solvers", "LineSolvers", exported=("LineSolvers",)),
         "ASE LJ gradient and independent expm update of a Frechet filter",
         "Separate line-search scaling for cell and mobile fractional coordinates", "Å", line_solvers)


def guarded_failure(provider, directory):
    from scipy.optimize import minimize_scalar

    frac = [[.2,.3,.4],[.592,.3,.4]]
    atoms = _structure(provider,np.eye(3)*10,frac,(False,)*3)
    calc = _calculator(provider)
    if provider == "ase":
        atoms.calc = calc

        def energy(x):
            atoms.positions[1,0] = x
            return atoms.get_potential_energy()

        out = minimize_scalar(energy, bounds=(5.7,6.3), method="bounded", options={"xatol":1e-11})
        return dict(p=out.x, energy=out.fun, rejected=True)

    from canvas.relax.solvers import InvalidGeometry, guarded_lbfgs
    rejected = []

    def objective(x):
        if x[0] < 5.7:
            rejected.append(float(x[0]))
            raise InvalidGeometry("below admissible pair distance")
        atoms.frac_coords = [[.2,.3,.4],[x[0]/10,.3,.4]]
        return calc.compute(atoms)

    fit = guarded_lbfgs(lambda x: objective(x)[0], [5.92],
                        jac=lambda x: -objective(x)[1][1,:1], gtol=1e-8,
                        step_limiter=lambda x,d,cap: d * max(1., 1./np.linalg.norm(d)))
    return dict(p=fit.x[0], energy=fit.fun, rejected=bool(rejected))


register("guarded_lbfgs", api("relax.solvers", "guarded_lbfgs", "InvalidGeometry"),
         "ase.calculators.lj and SciPy bounded scalar minimization",
         "Feasible LJ endpoint and rejection of geometry-invalid line searches", "Å, eV", guarded_failure,
         atol=1e-6)


EXISTING_CASE_ROWS.update({
    "schema_relax_solver_fire": api("relax.solvers", "FireSolver", exported=("FireSolver",)),
    "schema_relax_solver_quickmin": api("relax.solvers", "QuickMinSolver", exported=("QuickMinSolver",)),
    "neb-double-well": api("neb.optimizer", "NEBFIREOptimizer", exported=("NEBFIREOptimizer",)),
    "schema_neb_quickmin": api("neb.optimizer", "NEBQuickMinOptimizer", exported=("NEBQuickMinOptimizer",)),
})


EXISTING_CASE_ROWS.update({
    "relax-cell": schema("relax", "stress_tol"),
    "schema_relax_hybrid": schema("relax", "fire_fmax", "relax_restarts"),
    "schema_tensile_x_3d_free": schema("tensile", "max_trans_cycles", "effective_modulus", "transverse_damping"),
    "schema_eos_vinet_relaxed": schema("eos", "force_tol", "grad_tol", "max_iters"),
    "neb-double-well": EXISTING_CASE_ROWS["neb-double-well"] + schema("neb", "force_tol", "climb_image"),
    "schema_neb_idpp": schema("neb", "idpp_max_iters"),
})


def relax_flags(provider, directory):
    from scipy.optimize import brentq

    lattice = np.diag([4., 7., 7.])
    atoms = _structure(provider, lattice, [[.1,.4,.5]], (True,)*3)
    pressure = .05
    calc = _calculator(provider)
    if provider == "ase":
        atoms.calc = calc
        def residual(length):
            atoms.set_cell(np.diag([length, 7., 7.]), scale_atoms=True)
            return atoms.get_stress()[0] + pressure / GPA_PER_EV_A3
        optimized = brentq(residual,3.7,4.1)
        residual(optimized)
        return dict(cell=atoms.cell.array, frac=atoms.get_scaled_positions(), energy=atoms.get_potential_energy())

    from canvas.relax.optimizer import StructureOptimizer
    optim = StructureOptimizer(atoms, calc, dict(
        relax_mode="positions", relax_cell=True, relax_atoms=False,
        relax_axes="x", cell_filter="direct", external_stress=[-pressure]*3+[0]*3,
        stress_tol=1e-6, grad_tol=1e-11, max_iters=160, traj_interval=0, print_interval=0,
        output_structure=False,
    ))
    out = optim.run()
    assert optim.result.converged, optim.result.termination_reason
    return dict(cell=out.lattice, frac=out.frac_coords, energy=optim.result.final_energy)


register("relax_flags", schema("relax", "relax_cell", "relax_atoms", "external_stress"),
         "ASE Lennard-Jones stress and axial root with hydrostatic target", "Cell-only DOFs override relax_mode",
         "eV, Å", relax_flags, atol=2e-6)


def tensile_selectors(provider, directory, dimension):
    from unittest.mock import patch

    lattice = np.diag([7.4,7.3,7.1])
    frac = [[.16,.18,.23],[.16,.18,.79]]
    atoms = _structure(provider,lattice,frac)
    calc = _calculator(provider)
    strains = [.00,.01,.02]
    if provider == "ase":
        from ase.constraints import FixAtoms
        from ase.optimize import BFGS

        atoms.symbols[1] = "Kr"
        atoms.set_constraint(FixAtoms(indices=[0]))
        atoms.calc = calc
        energies = []
        coords = []
        for strain in strains:
            atoms.set_cell(lattice @ np.diag([1+strain,1,1]), scale_atoms=True)
            assert BFGS(atoms, logfile=None).run(fmax=1e-8, steps=60)
            energies.append(atoms.get_potential_energy())
            coords.append(atoms.get_scaled_positions())
        return dict(energies=energies, coords=coords, dimension=3)

    from canvas.tensile.engine import TensileEngine

    # The selector intersection leaves only atom 2 mobile.
    atoms.elements[1] = "Kr"
    params = dict(lattice_dim=dimension, deformation_mode="x", relax_transverse=False,
                  max_strain=.02, strain_step=.01, force_tol=3e-6, max_iters=70,
                  select_atoms="2", select_species="Kr", select_x_range="1,1.3",
                  select_y_range="1.2,1.5", select_z_range="5.5,5.7", noise_amplitude=0.,
                  output_prefix="probe", resume_calc=False)
    check_atoms = atoms.copy()
    check_atoms.frac_coords = [[.16,.18,.23],[.2,.24,.79]]
    selectors = {
        "select_atoms": "2",
        "select_species": "Kr",
        "select_x_range": "1.4,1.6",
        "select_y_range": "1.7,1.9",
        "select_z_range": "5.5,5.7",
    }
    for name, selection in selectors.items():
        fixture = TensileEngine(check_atoms,calc,{name:selection,"resume_calc":False})
        np.testing.assert_array_equal(fixture.struct.selective_mask[:,0],[False,True])
    with patch("canvas.tensile.result.TensileResult.plot"):
        engine = TensileEngine(atoms,calc,params)
        np.testing.assert_array_equal(engine.struct.selective_mask[:,0], [False, True])
        result = engine.run()
        replay_calc = _calculator(provider)
        replay = TensileEngine(atoms,replay_calc,{**params,"resume_calc":True}).run()
    np.testing.assert_array_equal(replay.energies, result.energies)
    assert replay_calc.audit["calculator_calls"] == 0
    return dict(energies=result.energies, coords=[s.frac_coords for s in result.structures],
                dimension=engine.dimension)


register("tensile_selectors", schema("tensile", "select_atoms", "select_species", "select_x_range",
                                      "select_y_range", "select_z_range", "force_tol", "max_iters",
                                      "resume_calc", lattice_dim=("auto","")),
         "ASE Lennard-Jones and FixAtoms/BFGS",
         "Constrained relaxed-ion loading curve and completed replay without force work", "eV, fraction",
         lambda p,d: [tensile_selectors(p,d,x) for x in ("auto",None)], atol=2e-6)


def tensile_noise(provider, directory):
    base = np.diag([6.,6.4,14.])
    frac = np.array([[.03,.04,.25],[.99,.98,.62]])
    atoms = _structure(provider,base,frac,(True,True,False))
    strain = .03
    seeds = (292, 294)
    if provider == "ase":
        from ase.geometry import find_mic

        lat = base.copy()
        lat[0] *= 1+strain
        values = []
        for seed in seeds:
            hit = np.random.Generator(np.random.PCG64(seed)).normal(0.,.2,size=(2,3))
            hit[0] = 0
            hit[:,2] = 0
            atoms.set_cell(lat)
            atoms.positions = frac @ lat + hit
            wrapped = atoms.get_positions(wrap=True)
            unwrapped = frac @ lat + find_mic(wrapped-frac@lat,lat,pbc=[True,True,False])[0]
            values.append(dict(wrapped=wrapped, frames=unwrapped))
        return values

    from canvas.tensile.engine import TensileEngine
    from canvas.core.structure import ExtXYZWriter, read_extxyz

    atoms.selective_mask = np.array([[False]*3,[True]*3])
    values = []
    for seed in seeds:
        engine = TensileEngine(atoms,_calculator(provider),dict(
            deformation_mode="x", lattice_dim="2d", random_seed=seed, noise_amplitude=.2,
            resume_calc=False, unwrap_positions=True, output_prefix=f"noise{seed}",
        ))
        trial = engine._apply_strain_step(engine.struct,{0:6.},strain)
        scaled = atoms.copy()
        scaled.lattice = trial.lattice
        trajectory = directory / f"{seed}.extxyz"
        with ExtXYZWriter(trajectory, unwrap_positions=engine.unwrap_positions) as writer:
            writer.write_frame(scaled)
            writer.write_frame(trial)
        values.append(dict(wrapped=trial.cart_coords, frames=read_extxyz(trajectory,frame_idx=1).cart_coords))
    return values


register("tensile_noise", schema("tensile","noise_amplitude","random_seed","unwrap_positions"),
         "NumPy seeded Gaussian variates, ASE wrap/MIC and trajectory reader",
         "Two seed-specific mobile perturbations, vacuum/fixed atom and continuous exported positions",
         "Å", tensile_noise, atol=1e-7)


def neb_controls(provider, directory):
    from ase_schema_relax_neb_cases import SaddlePotential, _endpoints
    from contextlib import redirect_stdout
    from io import StringIO
    import re
    from unittest.mock import patch

    dt_init, dt_min, dt_max = .07, .06, .075
    # Keep the initial timestep inside the ladder and exercise an immediate floor
    # followed by the positive-power growth ceiling.
    cap = .00013
    if provider == "ase":
        # Along the sole symmetric central image, the projected force is
        # 2*(.15-y) and lies entirely perpendicular to the path.
        y, velocity, dt = 0., 0., dt_min
        progression = []
        for i in range(1,10):
            if i > 6:
                dt = min(dt*1.1, dt_max)
            velocity += dt*2*(.15-y)
            dr = min(cap, velocity*dt)
            velocity = dr/dt
            y += dr
            progression.append(dt)
        return dict(y=y, dt=progression, print_steps=[1,3,6,9],
                    climbing=[False,True,True,False])

    from canvas.neb.engine import NEBEngine
    initial, final = _endpoints(provider,anchor=False)
    params = dict(final_structure=final, n_images=1, interp_method="linear", use_mic=False,
                  climb_min_iters=2, climb_threshold=.01, force_tol=1e-7, max_iters=9,
                  dt_init=dt_init,dt_max=dt_max,dt_min=dt_min, max_step=cap, print_interval=3)
    engine = NEBEngine(initial,SaddlePotential(True),params)
    progression = []
    update = engine.optimizer.step

    def record(*args, **kwargs):
        updated = update(*args, **kwargs)
        progression.append(engine.optimizer.solver.dt)
        return updated

    with (patch.object(engine.optimizer,"step",record),
          patch("canvas.neb.plotter.NEBPlotter.plot_mep"),
          patch("canvas.neb.plotter.NEBPlotter.plot_summary"),
          redirect_stdout(StringIO()) as output):
        result = engine.run()
    assert not result.is_converged and result.fmax == 1e-7
    print_steps = [int(m) for m in re.findall(r"^\s*(\d+)\s+\|",output.getvalue(),re.M)]
    coords = [s.cart_coords for s in result.path_structures]
    engine.climb_min_iters = 20
    engine.climb_force_threshold = .4
    early = engine._audit_path(coords,initial.lattice,None,1)[0]
    engine.climbing_image = False
    disabled = engine._audit_path(coords,initial.lattice,None,99)[0]
    rows = re.findall(r"^\s*\d+\s+\|.+\|\s*(OFF|#\d+)\s+\|", output.getvalue(),re.M)
    return dict(y=coords[1][0,1]-4., dt=progression, print_steps=print_steps,
                climbing=[rows[0] != "OFF", rows[-1] != "OFF", early, disabled])


register("neb_controls", schema("neb","climb_image","climb_threshold","climb_min_iters",
                                 "force_tol","max_step","dt_init","dt_max","dt_min","print_interval"),
         "analytic symmetric double-well transverse force and cap/FIRE timestep recurrence",
         "Climb warm-up/cutoff, constrained iterations, logged cadence and FIRE timestep floor/ceiling",
         "Å, fs, iterations", neb_controls)


def elastic_controls(provider, directory, order):
    from ase_schema_relax_neb_cases import BOND
    from unittest.mock import patch

    # Two separated periodic dimensions and one off-equilibrium dimer.
    # Reference pre-relaxation must keep the sheet cell fixed.
    lattice = np.diag([9.2,8.1,13.])
    frac = [[.15,.15,.3],[.15+(BOND+.18)/9.2,.15,.3]]
    calc = _calculator(provider)
    atoms = _structure(provider,lattice,frac,(True,True,False))
    if provider == "ase":
        from ase.constraints import FixAtoms
        from ase.optimize import BFGS

        atoms.calc = calc
        atoms.set_constraint(FixAtoms(indices=[0]))
        initial_e = atoms.get_potential_energy()
        assert BFGS(atoms,logfile=None).run(fmax=1e-8,steps=80)
        relaxed_e = atoms.get_potential_energy()
        return dict(lattice=atoms.cell.array, relaxed_energy=relaxed_e,
                    pinned=atoms.positions[0], clamped=initial_e,
                    relaxed_sample=relaxed_e, budget_stop=True, sample_stop=True, symprec=[.00055,.000024])

    engine_module = import_module(f"canvas.{'soec' if order == 2 else 'toec'}.engine")
    engine_type = getattr(engine_module,"SOECEngine" if order == 2 else "TOECEngine")
    atoms.selective_mask = np.array([[False]*3,[True]*3])
    params = dict(lattice_dim="auto", relax_atoms=True, auto_relax=True, force_tol=1e-6,
                  max_iters=80, symmetry_prec=.00055)
    engine = engine_type(atoms,calc,params)
    e_struct, e_relaxed = engine._pre_relax()
    unrelaxed = engine_type(atoms,calc,{**params,"auto_relax":False,"relax_atoms":False,
                                      "symmetry_prec":.000024})
    _, e_initial = unrelaxed._pre_relax()
    evaluate_args = () if order == 2 else (np.eye(3),)
    e_sample = engine._evaluate_state(atoms,*evaluate_args)[0]
    e_clamped = unrelaxed._evaluate_state(atoms,*evaluate_args)[0]
    np.testing.assert_allclose(e_clamped,e_initial,atol=1e-13)
    limited = engine_type(atoms,calc,{**params,"max_iters":1,"force_tol":1e-10})
    try:
        limited._pre_relax()
    except RuntimeError as error:
        assert "did not converge" in str(error)
        stopped = True
    else:
        stopped = False
    with patch.object(engine_module,"StructureOptimizer",wraps=engine_module.StructureOptimizer) as sample:
        try:
            limited._evaluate_state(atoms,*evaluate_args)
        except RuntimeError as error:
            assert "did not converge" in str(error)
            sample_stopped = True
        else:
            sample_stopped = False
        assert sample.call_args.args[2]["max_iters"] == 1
    return dict(lattice=e_struct.lattice,relaxed_energy=e_relaxed,pinned=e_struct.cart_coords[0],
                clamped=e_clamped,relaxed_sample=e_sample,budget_stop=stopped,
                sample_stop=sample_stopped, symprec=[engine.symmetry.symprec,unrelaxed.symmetry.symprec])


for task, order in (("soec",2),("toec",3)):
    register(f"{task}_controls", schema(task,"relax_atoms","auto_relax","force_tol","max_iters",
                                         "symmetry_prec",lattice_dim=("auto",)),
             "ASE Lennard-Jones with FixAtoms/BFGS",
             "Fixed-cell pre-relaxation and internal-relaxation gating, budget and tolerance routing",
             "eV, Å",partial(elastic_controls,order=order),atol=2e-6)
    EXISTING_CASE_ROWS[f"{task}-static"] = schema(task,lattice_dim=("3d",))


def elastic_resume(provider, directory, order):
    from unittest.mock import patch
    from ase_physics_cases import soec, toec

    if provider == "ase":
        return (soec if order == 2 else toec)(provider,directory)

    task = "soec" if order == 2 else "toec"
    key = task.upper() + "Engine"
    engine_type = getattr(import_module(f"canvas.{task}.engine"),key)
    atoms = _structure(provider,FCC_PRIMITIVE,[[0,0,0]])
    params = dict(lattice_dim="3d", strain_range=.001,num_points=5,relax_atoms=False,auto_relax=False,
                  checkpoint_file=f"{task}-replay.json",
                  **{f"{task}_method":"stress" if order == 2 else "energy"})
    cls = task.upper() + "Result"
    with patch(f"canvas.{task}.result.{cls}.plot"):
        engine_type(atoms,_calculator(provider),{**params,"resume_calc":False}).run()
        calc = _calculator(provider)
        result = engine_type(atoms,calc,{**params,"resume_calc":True}).run()
    # Initial reference-state energy is recalculated; strain samples are reused.
    assert calc.audit["calculator_calls"] == 1, calc.audit
    if order == 2:
        return result.stiffness_matrix
    directions = np.array([[1,0,0,0,0,0],[1,1,0,0,0,0],[1,1,1,0,0,0],[1,0,0,1,0,0],
                           [1,0,0,0,1,0],[0,0,0,1,1,1]])
    return np.einsum("ni,nj,nk,ijk->n",directions,directions,directions,result.toec_tensor_6x6x6)


for task, order in (("soec",2),("toec",3)):
    register(f"{task}_resume", schema(task,"resume_calc"),
             "ASE stress/energy derivatives on bulk FCC and observed CANVAS force count",
             "Resumed strain response and no repeated strain evaluations", "GPa",
             partial(elastic_resume,order=order),atol=.035,rtol=3e-4)


def thermal_soec(provider, directory):
    from unittest.mock import patch
    from ase_physics_cases import FCC_CONVENTIONAL, FCC_BASIS

    atoms = _structure(provider,FCC_CONVENTIONAL,FCC_BASIS)
    calc = _calculator(provider)
    strain = .002
    points = np.array([-strain,strain])
    dt = .005
    npt_steps, nvt_steps, discard = 10, 4, .5
    if provider == "ase":
        atoms.calc = calc
        stiffness = []
        for direction in np.eye(6):
            samples = []
            for delta in points:
                deform = np.eye(3) + strain_tensor(direction*delta)
                atoms.set_cell(FCC_CONVENTIONAL @ deform,scale_atoms=True)
                samples.append(atoms.get_stress())
            stiffness.append((samples[1]-samples[0])/(2*strain)*GPA_PER_EV_A3)
        stiffness = np.asarray(stiffness)
        return dict(stiffness=(stiffness+stiffness.T)/2, method="thermal_1K",
                    steps=[[npt_steps,dt]]+[[nvt_steps,dt]]*12,
                    cutoff=int(nvt_steps*discard))

    import canvas
    from canvas.md.engine import MDEngine
    from canvas.soec.engine import SOECEngine
    from canvas.soec.thermal import ThermalSOECEngine

    assert canvas.ThermalSOECEngine is ThermalSOECEngine
    before = MDEngine.run
    observed = []
    sampled_stress = []
    npt_cells = []
    def record(md):
        sampled_stress.clear()
        md.params["auto_plot"] = False
        def sample(state):
            sampled_stress.append((state.step_count,state.stress_tensor_ev_per_ang3.copy()))
        md.integrator.attach(sample,interval=1)
        value = before(md)
        if not observed:
            npt_cells.extend(value.trajectory_cells)
        observed.append([md.integrator.step_count,md.params["timestep_fs"]])
        return value

    orig_npt = ThermalSOECEngine.equilibrate_thermal_expansion
    orig_nvt = ThermalSOECEngine._sample_nvt_virial_stress

    def lattice_audit(engine):
        value = orig_npt(engine)
        np.testing.assert_allclose(value.lattice,np.mean(npt_cells[int(len(npt_cells)*discard):],axis=0))
        return value

    def sample_audit(engine,state):
        stress = orig_nvt(engine,state)
        selected = [value for step,value in sampled_stress if step >= int(nvt_steps*discard)]
        assert len(selected) == 3
        np.testing.assert_allclose(stress,np.mean(selected,axis=0),atol=1e-14)
        return stress
    params = dict(temperature_k=1., lattice_dim="3d", thermal_npt_steps=npt_steps,
                  thermal_nvt_steps=nvt_steps, timestep_fs=dt, discard_fraction=discard,
                  strain_range=strain,num_points=2,output_prefix="thermalprobe")
    with (patch.object(MDEngine,"run",record),
          patch.object(ThermalSOECEngine,"equilibrate_thermal_expansion",lattice_audit),
          patch.object(ThermalSOECEngine,"_sample_nvt_virial_stress",sample_audit),
          patch("canvas.soec.result.SOECResult.plot")):
        result = SOECEngine(atoms,calc,params).run()
    assert observed and result.method == "thermal_1K", (observed,result.method)
    return dict(stiffness=result.stiffness_matrix,method=result.method,steps=observed,cutoff=2)


register("thermal_soec", (*api("soec.thermal","ThermalSOECEngine",exported=("ThermalSOECEngine",)),
         *schema("soec","temperature_k","thermal_npt_steps","thermal_nvt_steps","timestep_fs","discard_fraction")),
         "ASE LJ stress derivatives in the short low-temperature limit",
         "Thermal route, actual MD stage budgets/timestep, and finite-temperature stiffness near static limit",
         "GPa, fs, steps",thermal_soec,atol=.002,rtol=1e-4)


CASE_PHASES = {f"closure_mechanics_{name}": "force" for name in (
    "strain_kinematics","direct_filter","frechet_filter","isochoric","line_solvers","guarded_lbfgs",
    "relax_flags","tensile_selectors","neb_controls","soec_controls","toec_controls","soec_resume",
    "toec_resume","thermal_soec",
)}


def relax_symprec(provider, directory):
    if provider == "ase":
        # Signed coordinate permutations preserving a distinguished tetragonal
        # axis give 16 operations; allowing all 6 permutations gives 48.
        return [2 * 8, 6 * 8]

    from canvas.relax.optimizer import StructureOptimizer
    lattice = FCC_PRIMITIVE @ np.diag([1.003,1,1])
    atoms = _structure(provider,lattice,[[0,0,0]])
    return [StructureOptimizer(atoms,_calculator(provider),dict(
        relax_mode="positions",preserve_symmetry=True,symmetry_tol=tol,
    )).sym_projector.num_operations for tol in (1e-5,.05)]


register("relax_symprec", schema("relax","symmetry_tol"), "analytical tetragonal and cubic point groups",
         "Resolving or ignoring a small tetragonal distortion with two tolerances", "count",
         relax_symprec, atol=0, rtol=0)


def relax_stall(provider, directory):
    from ase_schema_relax_neb_cases import BOND

    lattice = np.eye(3)*14
    frac = [[.3,.5,.5],[.3+(BOND+.00015)/14,.5,.5]]
    atoms = _structure(provider,lattice,frac,(False,)*3)
    calc = _calculator(provider)
    if provider == "ase":
        atoms.calc = calc
        atoms.positions[1,0] = atoms.positions[0,0] + BOND
        return dict(energy=atoms.get_potential_energy(),distance=BOND,
                    converged=[False,True,True],stalled=[True,False,False])

    from canvas.relax.optimizer import StructureOptimizer
    atoms.selective_mask = np.array([[False]*3,[True]*3])
    converged = []
    stalled = []
    for window, relative in [(2,.999999), (20,.999999), (2,0.)]:
        solver = StructureOptimizer(atoms,calc,dict(
            relax_mode="positions",relax_method="fire_lbfgs", fire_fmax=1.,
            force_tol=1e-10,grad_tol=1e-15,relax_restarts=0,max_iters=20,
            stall_window=window,stall_relative_improvement=relative,traj_interval=0,
            print_interval=0,output_structure=False,verbose=False,
        ))
        final = solver.run()
        result = solver.result
        converged.append(result.converged)
        stalled.append("stalled" in result.stages[-1]["reason"])
        if stalled[-1]:
            assert result.total_steps == window and result.final_fmax > 1e-10
    return dict(energy=result.final_energy,distance=np.linalg.norm(np.diff(final.cart_coords,axis=0)),
                converged=converged,stalled=stalled)


register("relax_stall", schema("relax","stall_window","stall_relative_improvement"),
         "ASE LJ minimum and controlled short-window threshold comparison",
         "Stagnation gate contrasted with the independently known physical endpoint",
         "Å, eV", relax_stall, atol=0.0000002)
CASE_PHASES["closure_mechanics_relax_stall"] = "force"


def idpp_budget(provider, directory):
    coords = np.array([[[4,4,4],[5.5,4+np.sqrt(6.75),4]],
                       [[4,4,4],[5.5,4-np.sqrt(6.75),4]]])
    lattice = np.eye(3)*10
    calc = _calculator(provider)
    initial, final = [_structure(provider,lattice,x/10,(False,)*3) for x in coords]
    distances = []
    if provider == "ase":
        from ase.constraints import FixAtoms
        from ase.mep import NEB
        from ase.mep.neb import idpp_interpolate
        from ase.optimize import BFGS

        for steps in (1,200):
            images = [initial.copy(),initial.copy(),final.copy()]
            for image in images:
                image.calc = calc
                image.set_constraint(FixAtoms(indices=[0]))
            path = NEB(images,method="improvedtangent",allow_shared_calculator=True)
            path.interpolate(apply_constraint=True)
            idpp_interpolate(path,traj=None,log=None,fmax=1e-10,optimizer=BFGS,
                             steps=steps,mic=False)
            distances.append(images[1].get_distance(0,1))
    else:
        from canvas.neb.engine import NEBEngine

        initial.selective_mask = final.selective_mask = np.array([[False]*3,[True]*3])
        for steps in (1,200):
            engine = NEBEngine(initial,calc,dict(
                final_structure=final,n_images=1,interp_method="idpp",use_mic=False,
                idpp_max_iters=steps,idpp_tol=1e-10,resume_calc=False,
            ))
            engine._initialize_path()
            pair = engine.all_structures[1].cart_coords
            distances.append(np.linalg.norm(pair[1]-pair[0]))
    return dict(capped=abs(distances[0]-3.)>1e-2, optimized=distances[1])


register("idpp_budget", schema("neb","idpp_max_iters"), "ase.mep.idpp_interpolate with BFGS",
         "Short iteration budget retains pair error, longer budget reaches target distance",
         "Å", idpp_budget, atol=3e-6)
CASE_PHASES["closure_mechanics_idpp_budget"] = "force"
