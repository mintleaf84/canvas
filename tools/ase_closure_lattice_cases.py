"""Independent lattice dynamics and reciprocal-space validation of remaining rows."""

from functools import partial
import re

import numpy as np

from ase_physics_cases import _calculator, _structure, FCC_PRIMITIVE
from ase_schema_lattice_cases import THZ, LENGTH, SPRINGS, ZeroForce, _monatomic_ifc, _frequencies
from ase_schema_lattice_force_cases import CUBIC, N, ChainPotential, _chain


def _schema(task, *names):
    return tuple((f"task:{task}.{name}", "parameter", "") for name in names)


def _api(owner, name, export=None):
    rows = ((f"{owner}.{name}", "module-level API candidate", owner),)
    if export:
        rows += ((f"canvas.{export}", "public export", owner),)
    return rows


EXISTING_CASE_ROWS = {
    "schema_phonon_fd_checkpoint": _api("canvas.phonon.displacement", "DisplacementRunner", "DisplacementRunner"),
    "schema_ifc3_restarted_bond_chain": _api("canvas.anharmonic.engine", "AnharmonicEngine", "IFC3Engine"),
    "schema_anharmonic_scattering_phase": _api("canvas.anharmonic.scattering", "ThreePhononScatteringEngine"),
    "schema_ifc3_asr_iterative": _api("canvas.anharmonic.triplets", "AnharmonicTripletEngine"),
    "schema_qha_cold_murnaghan": _schema("qha", "mesh_symmetry", "symmetry_prec"),
    **{
        f"schema_unfolding_dos_{method}": (("task:unfolding.smearing_method", method, ""),)
        for method in ("tetrahedron", "blochl", "ltm")
    },
}


def skew_unfolding_mapper(provider, directory):
    matrix = np.array([[2, 1, 0], [0, 3, 0], [0, 0, 1]])
    probes = np.array([[.11, .27, .04], [.32, .47, .12], [-.32, -.47, -.12]])
    lattice = np.diag([2.2, 3.6, 4.2])
    expansion = abs(round(np.linalg.det(matrix)))

    def sorted_fractional(points):
        return sorted(map(tuple, np.round(np.mod(points + 1e-10, 1), 8)))

    if provider == "ase":
        from ase.build import make_supercell
        from ase import Atoms

        structure = make_supercell(Atoms("Ar", cell=lattice, pbc=True), matrix)
        quotient = make_supercell(Atoms("Ar", cell=np.eye(3), pbc=True), matrix.T)
        g = sorted_fractional(quotient.get_scaled_positions())
        fractional = structure.get_scaled_positions()
        folded = probes @ matrix.T
        folded -= np.floor(folded + .5)
        shifts = probes - folded @ np.linalg.inv(matrix.T)
        translation_map = sorted_fractional(fractional)
        elements = structure.get_chemical_symbols()
    else:
        from canvas import UnfoldingMapper, get_commensurate_points
        from canvas.core.structure import Structure
        from canvas.core.builder import StructureBuilder
        from canvas.phonon.force_constants import StrictForceConstants
        from canvas.unfolding.mapper import UnfoldingMapper as ModuleMapper, get_commensurate_points as module_points

        assert UnfoldingMapper is ModuleMapper and get_commensurate_points is module_points
        primitive = Structure(lattice, ["Ar"], [[0, 0, 0]], backend="native")
        structure, sites, r = StructureBuilder.make_supercell(primitive, matrix)
        fc = StrictForceConstants(primitive, structure, matrix,
                                  np.zeros((1, 3, expansion, 3)), sites, r)
        mapper = UnfoldingMapper(fc, supercell_matrix=matrix)
        g = sorted_fractional(get_commensurate_points(matrix))
        folded, shifts = map(np.asarray, zip(*(mapper.fold_qpoint(q) for q in probes)))
        translation_map = sorted_fractional(mapper.trans_s)
        elements = mapper.supercell.elements
    return {"quotient": g, "folded": folded, "folding_cosets": np.mod(shifts + 1e-10, 1) - 1e-10,
            "translations": translation_map, "elements": list(elements)}


def mesh_and_displacement_symmetry(provider, directory):
    mesh = (4, 4, 4)
    shift = .5
    lattice = LENGTH * np.eye(3)
    springs = np.array([[3.1, 1.4, 1.4], [1.4, 3.1, 1.4], [1.4, 1.4, 3.1]])
    mass = 26.9815385
    if provider == "ase":
        from ase.dft.kpoints import monkhorst_pack

        grid = monkhorst_pack(mesh)
        orbit_keys = np.sort(np.abs(grid), axis=1)
        counts = np.unique(orbit_keys, axis=0, return_counts=True)[1]
        frac = np.mod(grid + .5, 1)
        return {"orbits": sorted(counts), "orthogonal_permutations": 48,
                "spectrum": np.sort(_frequencies(frac, mass, springs), axis=1),
                "reconstructed_ifc": np.eye(3)}

    from canvas.core.structure import Structure
    from canvas.phonon.displacement_symmetry import DisplacementSymmetry, symmetry_operations
    from canvas.phonon.engine import PhononEngine
    from canvas.phonon.mesh import MeshSymmetry

    primitive = Structure(lattice, ["Al"], [[0, 0, 0]], backend="native")
    files = _monatomic_ifc(directory, lattice, [3, 3, 3], springs)
    phonon = PhononEngine(primitive, ZeroForce(), {**files, "asr_type": "none", "atomic_masses": [mass]})
    solver = phonon._make_solver(phonon.extract_ifc())
    frac = (np.indices(mesh).reshape(3, -1).T + shift) / np.array(mesh)
    mesh_symmetry = MeshSymmetry(primitive, mesh, [shift] * 3, frac, 1e-6)
    frequencies, _, info = mesh_symmetry.sample(solver, frac, frac @ primitive.reciprocal_lattice)
    assert info["eigensolutions"] < np.prod(mesh), info
    displacement = DisplacementSymmetry(primitive, [0], 1e-6)
    assert len(displacement.tasks) == 1
    direction = displacement.directions[displacement.tasks[0]]
    raw = np.full((1, 3, 1, 3), np.nan)
    # Reconstruction consumes directional responses indexed by source and slot.
    raw[0, 0, 0] = direction
    reconstructed = displacement.reconstruct(raw)
    return {"orbits": sorted(mesh_symmetry.weights),
            "orthogonal_permutations": len(symmetry_operations(primitive, 1e-6)),
            "spectrum": frequencies, "reconstructed_ifc": reconstructed[0, :, 0, :]}


def chain_modes(provider, directory):
    from scipy.constants import h, atomic_mass, elementary_charge
    from ase.io import read

    length = 2.4
    lattice = np.diag([length, 9., 11.])
    springs = np.array([[1.3, 3.4, 6.2], [0, 0, 0], [0, 0, 0]])
    wave = np.array([1/3, 0., 0.])
    mass, amplitude = 26.9815385, .2
    if provider == "ase":
        from ase import Atoms
        from ase.build import make_supercell

        primitive = Atoms("Al", cell=lattice, pbc=True)
        sc = make_supercell(primitive, np.diag([3, 1, 1]))
        phases = np.exp(2j * np.pi * (sc.positions[:, 0] / length) * wave[0])
        spectrum = _frequencies(wave.reshape(1, 3), mass, springs)[0]
        step = 1e-6
        offset = np.array([[step * length, 0., 0.]])
        forward = _frequencies(wave + offset, mass, springs)[0]
        backward = _frequencies(wave - offset, mass, springs)[0]
        positions = sc.positions
        positions[:, 1] += amplitude * phases.real
        frame_y = amplitude * np.real(phases[None] * np.exp(-2j * np.pi * np.arange(6)[:, None] / 6))
        velocity = np.column_stack(((forward - backward) * 1e2 / (2 * step), np.zeros((3, 2))))
    else:
        from canvas.core.structure import Structure
        from canvas.phonon.engine import PhononEngine
        from canvas.phonon.modulation import PhononModulationEngine
        from canvas.phonon.velocity import PhononVelocityEngine

        primitive = Structure(lattice, ["Al"], [[0, 0, 0]], backend="native", pbc=(True, False, False))
        files = _monatomic_ifc(directory, lattice, [3, 1, 1], springs)
        phonon = PhononEngine(primitive, ZeroForce(), {**files, "asr_type": "none", "atomic_masses": [mass]})
        fc = phonon.extract_ifc()
        spectrum, velocity = PhononVelocityEngine(phonon._make_solver(fc)).compute_group_velocities(
            wave @ primitive.reciprocal_lattice)
        modulation = PhononModulationEngine(fc)
        distorted = modulation.create_modulated_structure(2, wave, amplitude=amplitude)
        ordering = np.argsort(distorted.cartesian_coords[:, 0])
        positions = distorted.cartesian_coords[ordering]
        path = modulation.export_vibration_animation(2, wave, amplitude=amplitude,
                                                     num_frames=6, filename="mode.xyz")
        frames = read(path, index=":")
        frame_y = np.array([f.positions[np.argsort(f.positions[:, 0]), 1] for f in frames])
    return {"spectrum": spectrum, "velocity": velocity, "positions": positions, "animation_y": frame_y}


def legacy_ifc3(provider, directory):
    if provider == "ase":
        tensor = np.zeros((3, N, 3, N, 3))
        for bond in range(N):
            amplitude = np.eye(N)[(bond + 1) % N] - np.eye(N)[bond]
            for axis, cubic in enumerate(CUBIC):
                tensor[axis, :, axis, :, axis] += cubic * amplitude[0] * np.outer(amplitude, amplitude)
        return tensor

    from canvas.phonon.anharmonic import AnharmonicEngine

    engine = AnharmonicEngine(_chain(), ChainPotential(), supercell_matrix=[N, 1, 1],
                               cutoff=1.1, displacement_distance=.025)
    actual = engine.run()
    order = np.argsort(np.rint(engine.r_shifts[:, 0]).astype(int) % N)
    assert (directory / "force_constants_3rd.npz").is_file()
    return np.take(np.take(actual[0], order, axis=1), order, axis=3)


def tetrahedron_moments(provider, directory):
    mesh = (4, 5, 6)
    grid = np.linspace(-.1, 3.1, 201)
    fraction = np.indices(mesh).reshape(3, -1).T / np.array(mesh)
    values = 1.5 + np.cos(2 * np.pi * fraction).sum(axis=1) * .5
    if provider == "ase":
        from ase.dft.dos import linear_tetrahedron_integration
        density = linear_tetrahedron_integration(np.eye(3), values.reshape(*mesh, 1), grid)
        return {"dos": density, "vertex_counts": np.full(len(fraction), 24),
                "integrated_dos": 1.}

    from canvas.phonon.tetrahedron import ProductionBlochlEngine, TetrahedronTopology

    topology = TetrahedronTopology(2 * np.pi * np.eye(3), mesh)
    density, _, integrated = ProductionBlochlEngine(topology).integrate(values[:, None], grid, method="ltm")
    return {"dos": density, "vertex_counts": np.bincount(topology.tetra_indices.ravel()),
            "integrated_dos": integrated[-1]}


def tetrahedron_demonstration(provider, directory):
    if provider == "ase":
        return {"area": 1., "integrated_dos": 1.}
    from canvas.phonon.tetrahedron import run_clean_verification
    from contextlib import redirect_stdout
    from io import StringIO

    stream = StringIO()
    with redirect_stdout(stream):
        run_clean_verification()
    assert (directory / "tetrahedron_verification.pdf").read_bytes().startswith(b"%PDF")
    area, integrated = re.search(r"area=([\d.]+), IDOS=([\d.]+)", stream.getvalue()).groups()
    return {"area": float(area), "integrated_dos": float(integrated)}


CASES = [
    ("closure_unfolding_skew_mapper", "UnfoldingMapper and get_commensurate_points",
     "ASE make_supercell with real and dual integer expansions", "ASE + analytic",
     "non-diagonal direct and reciprocal integer cosets and q folding", "dimensionless",
     1e-8, 1e-8, skew_unfolding_mapper),
    ("closure_phonon_symmetry", "MeshSymmetry, symmetry_operations and DisplacementSymmetry",
     "ASE Monkhorst-Pack and cubic signed permutations", "ASE + analytic",
     "shifted cubic mesh spectra and force-response reconstruction", "THz; eV/Å²",
     3e-6, 2e-7, mesh_and_displacement_symmetry),
    ("closure_phonon_chain_modes", "PhononModulationEngine and PhononVelocityEngine",
     "ASE XYZ and commensurate chain Bloch modes", "ASE + analytic",
     "Cartesian group velocities, frozen-mode displacements and six animation phases", "THz; m/s; Å",
     6e-7, 2e-6, chain_modes),
    ("closure_legacy_ifc3", "canvas.phonon.anharmonic.AnharmonicEngine",
     "signed third derivatives of an independent periodic bond energy", "analytic",
     "all Cartesian tensor components and an IFC3 archive", "eV/Å³", 2e-10, 2e-9, legacy_ifc3),
    ("closure_tetrahedron_ase", "TetrahedronTopology and ProductionBlochlEngine",
     "ASE linear_tetrahedron_integration", "ASE",
     "full density of states and periodic tetrahedron incidence", "states per energy",
     3e-3, 5e-3, tetrahedron_moments),
    ("closure_tetrahedron_script", "run_clean_verification",
     "one-band state counting on a simple cubic lattice", "analytic",
     "DOS integral, IDOS endpoint and exported PDF", "states", 5e-3, 1e-6, tetrahedron_demonstration),
]

CASE_ROWS = {
    "closure_unfolding_skew_mapper": (
        _api("canvas.unfolding.mapper", "UnfoldingMapper", "UnfoldingMapper") +
        _api("canvas.unfolding.mapper", "get_commensurate_points", "get_commensurate_points")
    ),
    "closure_phonon_symmetry": (
        _api("canvas.phonon.displacement_symmetry", "symmetry_operations") +
        _api("canvas.phonon.displacement_symmetry", "DisplacementSymmetry") +
        _api("canvas.phonon.mesh", "MeshSymmetry")
    ),
    "closure_phonon_chain_modes": (
        _api("canvas.phonon.modulation", "PhononModulationEngine") +
        _api("canvas.phonon.velocity", "PhononVelocityEngine")
    ),
    "closure_legacy_ifc3": _api("canvas.phonon.anharmonic", "AnharmonicEngine"),
    "closure_tetrahedron_ase": (
        _api("canvas.phonon.tetrahedron", "TetrahedronTopology") +
        _api("canvas.phonon.tetrahedron", "ProductionBlochlEngine")
    ),
    "closure_tetrahedron_script": _api("canvas.phonon.tetrahedron", "run_clean_verification"),
}

def tdep_iterations(provider, directory, scope):
    """Identify nonzero ridge, damping and cutoff effects from a quartic dimer."""
    from scipy.constants import Boltzmann, elementary_charge

    spring = np.array([2.1, 2.9, 4.1])
    quartic = np.array([18., 31., 47.])
    step, temp, seed, samples = .01, 620., 718, 48
    geometry = np.array([[.25, .25, .25], [.75, .75, .75]])
    lattice = 12 * np.eye(3)
    origin = geometry @ lattice
    masses = 39.95
    symmetry_row = np.kron([[1., -1.], [-1., 1.]], np.eye(3))
    internal = np.linalg.qr(np.tile(np.eye(3), (2, 1)), mode="complete")[0][:, 3:]
    configurations = [
        (.13, .25, 3, 1e-10, False),
        (.67, .75, 3, 1e-10, False),
        (.13, .25, 3, 10., False),
        (.13, .25, 2, 1e-10, True),
        (.13, .25, 1, 1e-10, False),
    ]
    outputs = []
    for index, (ridge, mixing, maximum, tolerance, spatial) in enumerate(configurations):
        if provider == "ase":
            baseline = symmetry_row @ np.diag(np.tile(spring + quartic * step**2, 2))
            current = baseline.copy()
            for iteration in range(1, maximum + 1):
                stiffness, polarizations = np.linalg.eigh(internal.T @ current @ internal)
                variance = (Boltzmann / elementary_charge) * temp / stiffness
                root = (polarizations * np.sqrt(variance)) @ polarizations.T
                normals = np.random.default_rng(seed).normal(size=(samples, 3))
                probe = (normals @ root @ internal.T).reshape(samples, 2, 3)
                u = probe.reshape(samples, 6)
                rel = probe[:, 1] - probe[:, 0]
                f = spring * rel + quartic * rel**3
                f = np.hstack([f, -f])
                residual = f + u @ baseline.T
                design = u - u.mean(axis=0)
                correction = np.linalg.solve(design.T @ design + ridge * np.eye(6),
                                             design.T @ (residual - residual.mean(axis=0)))
                fitted = baseline - correction.T
                if spatial:
                    fitted = (np.trace(fitted[:3, :3])/3) * symmetry_row
                fitted = .5 * (fitted + fitted.T)
                change = np.linalg.norm(fitted-current)/np.linalg.norm(current)
                if change <= tolerance:
                    break
                current = mixing*fitted + (1-mixing)*current
            eigen = np.maximum(np.linalg.eigvalsh(fitted / masses), 0)
            outputs.append({"samples": iteration * samples, "probe_rms": np.sqrt(np.mean(probe**2)),
                            "optical": THZ * np.sqrt(eigen[-3:])})
            continue

        from canvas.core.structure import Structure
        from canvas.controller import CalculateController
        from canvas.phonon.engine import PhononEngine

        class QuarticDimer:
            def __init__(self):
                self.displacements = []

            def compute(self, structure, **kwargs):
                u = structure.cartesian_coords-origin
                self.displacements.append(u.copy())
                relative = u[1]-u[0]
                f = spring*relative+quartic*relative**3
                e = np.sum(.5*spring*relative**2+.25*quartic*relative**4)
                return float(e), np.array([f,-f]), np.zeros((3,3))

        primitive = Structure(lattice, ["Ar","Ar"], geometry, backend="native")
        pot = QuarticDimer()
        params = {
            "phonon_method": "tdep", "auto_relax": False, "auto_kpath": False, "asr_type": "simple",
            "tdep_sampling_method": "canonical", "tdep_samples": samples, "temperature_k": temp,
            "tdep_random_seed": seed, "tdep_ridge_alpha": ridge, "tdep_max_iterations": maximum,
            "tdep_convergence_tol": tolerance, "tdep_mixing": mixing, "tdep_symmetrize": spatial,
            "symmetry_prec": 3e-6, "finite_disp": step, "displacement_symmetry": False,
            "output_prefix": f"trial{index}", "calculate_dos": False, "verify": False,
            "qpath_segments": [("A", np.zeros(3), "B", np.array([.2,0,0]), 2)],
            "checkpoint_file": f"progress{index}.json",
        }
        if scope == "phonon":
            engine = PhononEngine(primitive, pot, {**params, "supercell_matrix": [1,1,1]})
            fc = engine.extract_ifc()
            frequencies, _ = engine._make_solver(fc).solve_eigenvalues(np.zeros(3))
            assert engine.tdep_diagnostics["iterations"][-1]["fit"]["spatial_symmetrization"] == spatial
        else:
            result = CalculateController(primitive, pot, {**params, "ifc_supercell": [1,1,1]}).run("unfolding")
            frequencies = result.discrete_bands[0]
        probe = np.array(pot.displacements[-samples:])
        outputs.append({"samples": len(pot.displacements) - 12,
                        "probe_rms": np.sqrt(np.mean(probe**2)), "optical": frequencies[-3:]})
    return outputs


def relaxed_lj_dimer(provider, directory, task):
    """Force thresholds bracket the starting residual of a displaced Ar dimer."""
    from ase_physics_cases import SIGMA, EPSILON, CUTOFF

    length = 15.
    lattice = length*np.eye(3)
    starting_bond = 1.17*SIGMA
    geometry = np.array([[.25, .36, .41],[.25+starting_bond/length,.36,.41]])
    tolerances = (2e-6, .5)
    if provider == "ase":
        from ase.optimize import BFGS

        bonds = []
        for i, tolerance in enumerate(tolerances):
            atoms = _structure(provider, lattice, geometry, (False,)*3)
            atoms.calc = _calculator(provider)
            assert BFGS(atoms, logfile=None).run(fmax=tolerance, steps=100)
            bonds.append(atoms.get_distance(0,1))
        return {"bonds": bonds + [starting_bond], "volume": length**3}

    from canvas.phonon.engine import PhononEngine
    from canvas.anharmonic.engine import AnharmonicEngine
    from canvas.controller import CalculateController
    from canvas.sscha.engine import SSCHAEngine

    structure = _structure(provider, lattice, geometry, (False,)*3)
    bonds = []
    for index, (enabled,tolerance) in enumerate([(True,t) for t in tolerances]+[(False,tolerances[0])]):
        calc = _calculator(provider)
        params = {
            "supercell_matrix": [1,1,1], "force_tol": tolerance, "auto_relax": enabled,
            "auto_kpath": False, "calculate_dos": False, "asr_type": "none",
            "output_prefix": f"relax{index}", "verify": False, "pair_cutoff": CUTOFF,
            "qpath_segments": [("G",np.zeros(3),"G",np.zeros(3),2)],
        }
        if task == "phonon":
            final = PhononEngine(structure, calc, params).extract_ifc().primitive
        elif task == "anharmonic":
            final = AnharmonicEngine(structure, calc, {
                **params,"calculate_scattering": False, "asr_mode":"none",
            }).run().primitive
        elif task == "sscha":
            final = SSCHAEngine(structure, calc, {
                **params, "num_samples": 12, "max_iters": 1, "calculate_scattering": False,
            }).run().primitive
        else:
            final = CalculateController(structure, calc, {
                **params, "ifc_supercell": [1,1,1],
            }).run("unfolding").reference_primitive
        bonds.append(np.linalg.norm(np.diff(final.cartesian_coords,axis=0)))
    return {"bonds": bonds, "volume": final.volume}


def phonon_paths_and_output(provider, directory):
    from ase_physics_cases import FCC_CONVENTIONAL, FCC_BASIS

    spacings = [.065, .085]
    if provider == "ase":
        conventional = _structure(provider, FCC_CONVENTIONAL, FCC_BASIS)
        primitive = _structure(provider, FCC_PRIMITIVE, [[0,0,0]])
        assert np.isclose(conventional.get_volume(), 4 * primitive.get_volume())
        return {"atom_counts": [1,4], "volume_ratio": 4., "half_edge": [.5,.5,0.]}

    from canvas.phonon.engine import PhononEngine
    from canvas.core.structure import Structure

    atoms = _structure(provider, FCC_CONVENTIONAL, FCC_BASIS)
    auto = PhononEngine(atoms, ZeroForce(), {"auto_kpath": True, "qpath_spacing": spacings[0]})
    explicit = PhononEngine(atoms, ZeroForce(), {"auto_kpath": False})
    assert auto.qpath_segments and auto.primitive.num_atoms == 1
    lattice = LENGTH * np.eye(3)
    prim = Structure(lattice, ["Al"], [[0,0,0]], backend="native")
    half_edge = np.array([.5,.5,0])
    files = _monatomic_ifc(directory, lattice, [3,3,3], SPRINGS)
    line = [("G",np.zeros(3),"M",half_edge,None)]
    for index, spacing in enumerate(spacings):
        result = PhononEngine(prim, ZeroForce(), {
            **files,"auto_kpath":False,"asr_type":"none","calculate_dos":False,
            "qpath_spacing":spacing,"qpath_segments":line,"output_prefix":f"path{index}",
            "output_fatband_plot":f"chosen{index}.pdf",
        }).run()
        length = 2*np.pi*np.linalg.norm(half_edge)/LENGTH
        expected = np.linspace(np.zeros(3), half_edge, max(15, int(round(length/spacing))))
        np.testing.assert_allclose(result.q_coords_frac, expected, atol=1e-12)
        assert any(p.read_bytes().startswith(b"%PDF") for p in directory.glob(f"chosen{index}*.pdf"))
    return {"atom_counts": [auto.primitive.num_atoms,explicit.primitive.num_atoms],
            "volume_ratio": explicit.primitive.volume/auto.primitive.volume,
            "half_edge": result.q_coords_frac[-1]}


for _scope in ("phonon", "unfolding"):
    _case_id = f"closure_{_scope}_tdep_iterations"
    CASES.append((_case_id, f"{_scope} TDEP workflow", "independent centered ridge fit and quartic force law",
                  "analytic + numerical", "mixing-dependent covariance and frequencies, tolerance and iteration budget",
                  "Å; THz", 4e-6, 3e-6, partial(tdep_iterations, scope=_scope)))
    CASE_ROWS[_case_id] = _schema(_scope, "tdep_max_iterations", "tdep_convergence_tol", "tdep_mixing",
                                  "tdep_symmetrize", "tdep_ridge_alpha", "symmetry_prec")

for _scope in ("phonon", "unfolding", "anharmonic", "sscha"):
    _case_id = f"closure_{_scope}_dimer_relax"
    CASES.append((_case_id, f"{_scope} automatic pre-relaxation", "ASE LennardJones and BFGS",
                  "ASE", "fixed-cell bond lengths with active, loose and disabled relaxation",
                  "Å; Å³", 3e-6, 1e-8, partial(relaxed_lj_dimer, task=_scope)))
    CASE_ROWS[_case_id] = _schema(_scope,"auto_relax","force_tol")

CASES.append(("closure_phonon_paths", "PhononEngine.run", "ASE fcc cell and Cartesian reciprocal spacing",
              "ASE + analytic", "standardization switch, per-segment sampling and named fatband PDF",
              "dimensionless", 1e-10, 1e-9, phonon_paths_and_output))
CASE_ROWS["closure_phonon_paths"] = _schema("phonon","auto_kpath","output_fatband_plot")


def unfolding_gaussian_selectors(provider, directory):
    from scipy.integrate import trapezoid

    lattice = np.diag([2.5, 9., 11.])
    springs = np.array([[.8, 1.75, 3.2], [0, 0, 0], [0, 0, 0]])
    mass, width = 36.5, .29
    start, end = [.08, 0, 0], [.37, 0, 0]
    q = np.linspace(start,end,3)
    n = 15
    if provider == "ase":
        fractions = np.column_stack(((np.arange(n) + .5) / n, np.zeros((n,2))))
        mesh_f = _frequencies(fractions, mass, springs)
        return {"path": q, "frequencies": _frequencies(q,mass,springs),
                "channels": [[1.,2.]]*3,"dos_area": [1.,2.],
                "dos_second_moment": np.mean(np.sum(mesh_f**2 + width**2,axis=1))}

    from canvas.core.structure import Structure
    from canvas.unfolding.engine import PhononUnfoldingEngine
    from canvas.phonon.engine import PhononEngine
    from ase_schema_lattice_cases import _write_full_ifc

    basis = [[.1,.23,.49]]
    primitive = Structure(lattice, ["Al"], basis, backend="native", pbc=(True,False,False))
    def blocks(a,b,shift):
        s = shift[0]
        return np.diag(springs[0]) * (2 if s == 0 else -1)
    files = _write_full_ifc(directory, lattice, [3,1,1], blocks, basis=basis)
    fc = PhononEngine(primitive, ZeroForce(), {**files, "asr_type":"none"}).extract_ifc()
    result = PhononUnfoldingEngine(fc, {
        "atomic_masses":[mass], "asr_type":"none", "verify":False, "calculate_dos":True,
        "smearing_method":"gaussian", "smearing_width":width, "qpoint_mesh":[n,1,1],
        "qpoint_shift":[.5,0,0], "qpath_segments":[("A",q[0],"B",q[-1],len(q))],
        "select_species":"Al", "select_y_range":"1.9,2.2", "select_z_range":"5.2,5.5",
        "select_x_range":"0.1,0.4", "channel_labels":["Cut"], "complement_channel":True,
        "output_prefix":"selector",
    }).run()
    assert result.channel_labels == ["Cut","Bulk / Host"]
    return {"path": result.q_coords_frac, "frequencies": result.discrete_bands,
            "channels":result.partial_weights.sum(axis=2).T,
            "dos_area": trapezoid(result.pdos_channels,result.dos_omega,axis=0),
            "dos_second_moment":trapezoid(result.total_dos*result.dos_omega**2,result.dos_omega)}


def anharmonic_checkpoint_cadence(provider, directory):
    from contextlib import redirect_stdout
    from io import StringIO

    configurations = [(2, 7), (4, 13)]
    # One isolated atom has three diagonal and three mixed derivative blocks,
    # giving the cumulative single-point schedule 2, 6, 10, 12, 16, 18.
    cumulative = [2, 6, 10, 12, 16, 18]
    if provider == "ase":
        return [{"checkpoints":[k for k in range(1,7)
                                if k % checkpoint == 0 or k == 6],
                 "printed":[e for e in cumulative if e % printing < 4 or e == 18],
                 "ifc3_amplitude": 0.}
                for checkpoint, printing in configurations]

    from canvas.anharmonic.engine import AnharmonicEngine

    result = []
    for index, (checkpoint, printing) in enumerate(configurations):
        saved = []

        class CheckpointAudit(AnharmonicEngine):
            def _save_checkpoint(self, completed, ifc3):
                saved.append(len(completed))
                super()._save_checkpoint(completed, ifc3)
                assert self.checkpoint_file.is_file()

        stream = StringIO()
        with redirect_stdout(stream):
            engine = CheckpointAudit(_chain(), ChainPotential(), params={
                "supercell_matrix":[1,1,1], "pair_cutoff":.6, "auto_relax":False,
                "calculate_scattering":False, "asr_mode":"none",
                "checkpoint_interval":checkpoint,"print_interval":printing,
                "checkpoint_file":str(directory/f"progress{index}.json"),
            })
            ifc3,*_ = engine.extract_ifc3()
        actual = re.findall(r"^\s*\d+\s*\|\s*(\d+)\s*/\s*18\s*\|",stream.getvalue(),re.M)
        result.append({"checkpoints":saved,"printed":list(map(int,actual)),
                       "ifc3_amplitude":float(np.max(np.abs(ifc3)))})
    return result


CASES.extend([
    ("closure_unfolding_gaussian_alias", "PhononUnfoldingEngine.run",
     "analytic Gaussian moments and unfolded spectral weights", "analytic",
     "DOS broadening and Cartesian/species selector projections",
     "THz; THz²; states", 2e-5, 5e-7, unfolding_gaussian_selectors),
    ("closure_ifc3_progress_intervals", "AnharmonicEngine.extract_ifc3",
     "counting independent diagonal and mixed differences", "analytic",
     "persisted checkpoints and emitted progress at alternate cadences",
     "counts", 1e-12, 1e-12, anharmonic_checkpoint_cadence),
])
CASE_ROWS["closure_unfolding_gaussian_alias"] = _schema("unfolding","smearing_width",
    "select_species","select_y_range","select_z_range") + (("task:unfolding.smearing_method","gaussian",""),)
CASE_ROWS["closure_ifc3_progress_intervals"] = _schema("anharmonic","checkpoint_interval","print_interval")

def lattice_mesh_spacing(provider, directory, scope):
    from ase.dft.kpoints import monkhorst_pack
    from ase_physics_cases import PLANCK_EV_THz

    lattice = LENGTH * np.eye(3)
    wave = np.array([[.09,.13,.17],[.37,.17,.13]])
    mass = 26.9815385
    dims, spacing = 12, 2*np.pi / LENGTH / 11.6
    if provider == "ase":
        q = monkhorst_pack([dims]*3)
        mesh_f = _frequencies(q, mass, SPRINGS)
        bands = _frequencies(wave, mass, SPRINGS)
        return {"zpe": .5*PLANCK_EV_THz*np.mean(mesh_f.sum(axis=1)),
                "bands": bands, "report": True}

    from canvas.core.structure import Structure
    from canvas.phonon.engine import PhononEngine
    from canvas.unfolding.engine import PhononUnfoldingEngine

    prim = Structure(lattice, ["Al"], [[0,0,0]], backend="native")
    files = _monatomic_ifc(directory, lattice, [3,3,3], SPRINGS)
    params = {**files, "atomic_masses":[mass], "asr_type":"none",
              "qpoint_mesh":[7,7,7],"k_spacing":spacing,"qpoint_shift":[.5,.5,.5],
              "smearing_method":"gaussian","smearing_width":.13,
              "qpath_segments":[("A",wave[0],"B",wave[1],2)], "verify":False,
              "output_phonon_file":"chosen-phonon.txt",
              "output_phonon_plot":"chosen-phonon.pdf",
              "output_fatband_plot":"chosen-fatbands.pdf",
              "output_fc_file":"chosen-ifc.npz"}
    phonon = PhononEngine(prim, ZeroForce(), params)
    if scope == "phonon":
        result = phonon.run()
        report = directory / "chosen-phonon.txt"
        assert report.is_file()
        body = report.read_text()
        reported = [float(f) for f in re.findall(r"Frequency:\s*([0-9.]+) THz", body)]
        np.testing.assert_allclose(np.reshape(reported,(2,3)),result.bands,atol=5.1e-5)
        assert "F(cell)" in body
        return {"zpe": result.zpe_ev, "bands": result.bands, "report": True}
    result = PhononUnfoldingEngine(phonon.extract_ifc(), params).run()
    for name in ("chosen-phonon.pdf","chosen-fatbands.pdf"):
        assert (directory / name).read_bytes().startswith(b"%PDF")
    with np.load(directory / "chosen-ifc.npz") as written:
        np.testing.assert_array_equal(written["ifc"],result.fc_data.ifc)
    return {"zpe": result.zpe_ev, "bands": result.discrete_bands,
            "report": (directory / "chosen-phonon.txt").is_file()}


for _scope in ("phonon", "unfolding"):
    _case_id = f"closure_{_scope}_mesh_spacing"
    CASES.append((_case_id,f"{_scope} mesh and phonon report",
                  "ASE Monkhorst-Pack and Cartesian harmonic dispersion", "ASE + analytic",
                  "ZPE under override mesh and complete report at the selected path", "eV; THz", 3e-6, 1e-6,
                  partial(lattice_mesh_spacing, scope=_scope)))
    CASE_ROWS[_case_id] = _schema(_scope, "k_spacing", "output_phonon_file")

CASE_ROWS["closure_unfolding_mesh_spacing"] += _schema(
    "unfolding","output_phonon_plot","output_fatband_plot","output_fc_file")

def sscha_harmonic_scattering(provider, directory):
    from ase_zero_analysis_cases import _three_atom_ifc, _sscha_covariance

    hessian, _ = _three_atom_ifc()
    sizes = [1, 3]
    widths = [.39, .82]
    if provider == "ase":
        frequencies = _sscha_covariance(provider, directory)["frequencies"]
        optical = frequencies[3:]
        f0, f1, f2 = np.ix_(optical, optical, optical)
        outputs = []
        for count, width in zip(sizes,widths):
            gauss = lambda x: np.exp(-.5*(x/width)**2)/(np.sqrt(2*np.pi)*width)
            plus = np.r_[np.zeros(3),gauss(f0+f1-f2).sum(axis=(1,2))]
            minus = np.r_[np.zeros(3),.5*gauss(f0-f1-f2).sum(axis=(1,2))]
            q = np.arange(count)/count
            outputs.append({"q":q-np.rint(q),"plus":np.tile(plus,(count,1)),
                            "minus":np.tile(minus,(count,1)),"linewidth":0.})
        return outputs

    from ase_schema_lattice_followup_cases import HarmonicPath
    from ase_zero_analysis_cases import _three_atom_structure
    from canvas.core.builder import StructureBuilder
    from canvas.phonon.force_constants import StrictForceConstants
    from canvas.sscha.engine import SSCHAEngine

    primitive = _three_atom_structure()
    sc, ids, shifts = StructureBuilder.make_supercell(primitive,[1,1,1])
    trial = StrictForceConstants(primitive,sc,np.eye(3,dtype=int),ids,shifts,hessian)
    out = []
    for index,(count,width) in enumerate(zip(sizes,widths)):
        pot = HarmonicPath(sc.cartesian_coords,hessian)
        result = SSCHAEngine(primitive,pot,{
            "auto_relax":False,"supercell_matrix":[1,1,1],"num_samples":18,"max_iters":2,
            "temperature_k":325.,"calculate_scattering":True,"extract_fc3":True,
            "qpoint_mesh":[count,1,1],"smearing_width":width,"output_prefix":f"scattering{index}",
            "seed":868, "freq_conv_tol":1e-6,
        },fc2_0k_data=trial).run()
        rates = result.anharmonic_result
        assert rates is not None
        report = (directory / f"scattering{index}_report.txt").read_text()
        assert "SSCHA-RENORMALIZED RTA LATTICE THERMAL CONDUCTIVITY" in report
        out.append({"q":rates.q_frac[:,0],"plus":rates.w_plus_thz_inv,
                    "minus":rates.w_minus_thz_inv,"linewidth":float(np.max(np.abs(rates.linewidths_thz)))})
    return out


def unfolding_stress_free(provider, directory):
    spring = np.array([[3.2,1.7,.8],[0,0,0],[0,0,0]])
    lattice, mass = np.diag([2.4, 9., 11.]), 26.9815385
    q = np.column_stack((np.linspace(.09,.34,3),np.zeros((3,2))))
    if provider == "ase":
        cleaned = spring.copy()
        cleaned[0,1:] = 0.
        return {"q":q,"bands":np.sort(_frequencies(q,mass,cleaned),axis=1),
                "weights":[3.]*len(q)}

    from canvas.core.structure import Structure
    from canvas.phonon.engine import PhononEngine
    from canvas.unfolding.engine import PhononUnfoldingEngine

    primitive = Structure(lattice,["Al"],[[0,0,0]],backend="native",pbc=(True,False,False))
    files = _monatomic_ifc(directory,lattice,[3,1,1],spring)
    fc = PhononEngine(primitive,ZeroForce(),{**files,"asr_type":"none"}).extract_ifc()
    result = PhononUnfoldingEngine(fc,{
        "asr_type":"stress_free","calculate_dos":False,"verify":False,"atomic_masses":[mass],
        "qpath_segments":[("A",q[0],"B",q[-1],len(q))],
    }).run()
    return {"q":result.q_coords_frac,"bands":result.discrete_bands,
            "weights":result.weights.sum(axis=1)}


def anharmonic_regularization(provider, directory):
    # A single cubic optical mode has identical activities at every q.
    # At zero temperature only emission contributes and the chosen
    # floors bracket its frequency, fixing the linewidth ratio independently.
    masses = 39.95
    spring = np.array([.7, 1.3, 2.3])
    optical = THZ*np.sqrt(2*spring/masses)
    floors = [.1, 12.]
    if provider == "ase":
        return {"ratio": (optical[0]/floors[1])**3, "frequency":optical[0]}

    from canvas.core.structure import Structure
    from canvas.anharmonic.engine import AnharmonicEngine

    origin = np.array([[2.,3.,4.],[3.,3.,4.]])
    lattice = 10.*np.eye(3)
    primitive = Structure(lattice,["Ar","Ar"],origin/10,backend="native")

    class CubicDimer:
        def compute(self, structure, **kwargs):
            xyz = structure.cartesian_coords-origin
            u = xyz[1]-xyz[0]
            cubic = np.array([.17,0.,0.])
            f = spring*u+.5*cubic*u**2
            e = .5*np.dot(spring,u**2) + np.dot(cubic,u**3)/6
            return float(e), np.array([f,-f]), np.zeros((3,3))

    results = []
    for i,floor in enumerate(floors):
        result = AnharmonicEngine(primitive,CubicDimer(),params={
            "supercell_matrix":[1,1,1],"ifc2_supercell":[1,1,1],"pair_cutoff":2.,
            "auto_relax":False,"asr_mode":"none","calculate_scattering":True,
            "qpoint_mesh":[1,1,1],"temperatures":[0.],"reference_temperature":0.,
            "smearing_width":2.2,"freq_regularization_thz":floor,"output_prefix":f"floor{i}",
            "checkpoint_file":f"floor{i}.json",
        }).run()
        results.append(result.linewidths_thz[0,0,3])
        frequency = result.frequencies_thz[0,3]
    assert results[0] > 0 and results[1] > 0
    return {"ratio":results[1]/results[0],"frequency":frequency}


CASES.extend([
    ("closure_sscha_scattering_phase", "SSCHAEngine.run with 3-phonon scattering",
     "harmonic fixed point and independent Gaussian three-mode phase sum", "analytic",
     "changing q-point grid and Gaussian width changes scattering phase space", "THz^-1; THz",
     4e-7, 3e-6, sscha_harmonic_scattering),
    ("closure_unfolding_stress_free", "PhononUnfoldingEngine.run",
     "Born-Huang constraints on a monatomic chain", "analytic",
     "stress-free IFC allows longitudinal stiffness and projects transverse curvature", "THz",
     3e-6, 2e-6, unfolding_stress_free),
    ("closure_ifc3_linewidth_floor", "AnharmonicEngine.run",
     "analytic zero-temperature cubic-oscillator linewidth ratio", "analytic",
     "two nonzero linewidths differ by regularized denominator ratio", "dimensionless; THz",
     3e-6, 2e-6, anharmonic_regularization),
])
CASE_ROWS["closure_sscha_scattering_phase"] = _schema("sscha","calculate_scattering","qpoint_mesh","smearing_width")
CASE_ROWS["closure_unfolding_stress_free"] = (("task:unfolding.asr_type","stress_free",""),)
CASE_ROWS["closure_ifc3_linewidth_floor"] = _schema("anharmonic","freq_regularization_thz")

CASE_PHASES = {case_id: "force" for case_id in (
    "closure_legacy_ifc3", "closure_phonon_tdep_iterations", "closure_unfolding_tdep_iterations",
    "closure_phonon_dimer_relax", "closure_unfolding_dimer_relax", "closure_anharmonic_dimer_relax",
    "closure_sscha_dimer_relax", "closure_ifc3_progress_intervals", "closure_sscha_scattering_phase",
    "closure_ifc3_linewidth_floor",
)}


def unfolding_lj_displacements(provider, directory):
    from ase_physics_cases import DISPLACEMENT, SUPERCELL, PLANCK_EV_THz, _ase_phonons

    q = np.array([[.06,.11,.15],[.16,.21,.25]])
    p = _structure(provider, FCC_PRIMITIVE, [[0,0,0]])
    if provider == "ase":
        bands = _ase_phonons(p,_calculator(provider),q,directory/"lj-fcc") / PLANCK_EV_THz
        return {"bands":[bands,bands], "force_calls":[2,6]}

    from canvas.controller import CalculateController

    output = {"bands": [], "force_calls": []}
    for enabled in (True,False):
        calc = _calculator(provider)
        matrix_key = "ifc_supercell" if enabled else "supercell_matrix"
        result = CalculateController(p,calc,{
            matrix_key:SUPERCELL,"displacement_symmetry":enabled,
            "symmetry_prec":3e-6,"finite_disp":DISPLACEMENT,"auto_relax":False,
            "auto_kpath":False,"verify":False,"calculate_dos":False,
            "qpath_segments":[("A",q[0],"B",q[-1],len(q))],
            "output_prefix":f"lj-{enabled}","checkpoint_file":f"lj-{enabled}.json",
        }).run("unfolding")
        assert result.unfolding_supercell.num_atoms == 27
        output["bands"].append(result.discrete_bands)
        output["force_calls"].append(calc.audit["force_evaluations"])
    return output


def qha_acoustic_modes(provider, directory):
    from ase_schema_spectral_more_cases import ToyQHA, QHA_SPRINGS, H_THZ_EV, _synthetic_energy

    mass, v0, pinning = 39.95, 21.3, .19
    volumes = v0*np.linspace(.93,1.07,7)
    mesh, shift = (4,4,4), .5
    modes = ("none","simple","reciprocal")
    if provider == "ase":
        from ase.dft.kpoints import monkhorst_pack

        q = monkhorst_pack(mesh)
        raw = 4*np.sin(np.pi*q)**2 @ QHA_SPRINGS
        # The compact IFC has three translations on each axis. The WS
        # interpolation of uniform Gamma-only corrections is a product of sums.
        interpolation = np.prod((1+2*np.cos(2*np.pi*q))/3,axis=1)
        return [(_synthetic_energy("murnaghan",volumes)+
                 .5*H_THZ_EV*THZ*np.mean(np.sqrt((raw+pinning*effect[:,None])/mass).sum(axis=1)))
                for effect in (np.ones(len(q)),1-interpolation,1-interpolation)]

    from canvas.core.structure import Structure
    from canvas.qha.engine import QHAEngine

    class PinnedQHA(ToyQHA):
        def compute(self, structure):
            energy,forces,stress = super().compute(structure)
            if structure.num_atoms > 1:
                scale = np.diag(structure.lattice)/3
                x = structure.cartesian_coords
                disp = x-scale*np.rint(x/scale)
                energy += .5*pinning*np.sum(disp**2)
                forces -= pinning*disp
            return energy,forces,stress

    p = Structure(np.cbrt(v0)*np.eye(3),["Ar"],[[0,0,0]],backend="native")
    output = []
    for mode in modes:
        result = QHAEngine(p,PinnedQHA("murnaghan"),{
            "asr_type":mode,"eos_model":"murnaghan","strain_range":.07,"num_volumes":7,
            "temp_min":0.,"temp_max":150.,"temp_step":150.,"supercell_matrix":[3,3,3],
            "relax_atoms":False,"qpoint_mesh":list(mesh),"qpoint_shift":[shift]*3,
            "smearing_method":"gaussian","smearing_width":.09,"output_prefix":f"qha-{mode}",
        }).run()
        output.append(result.fv_surface[:,0])
    return output


CASES.extend([
    ("closure_unfolding_lj_displacements","CalculateController.run('unfolding')",
     "ASE Lennard-Jones finite-displacement phonons", "ASE",
     "fcc bands and central-difference force counts with optional symmetry reduction", "THz; count",
     5e-5, 3e-5, unfolding_lj_displacements),
    ("closure_qha_acoustic_modes", "QHAEngine.run",
     "ASE Monkhorst-Pack and analytic projection of a uniform IFC residual", "ASE + analytic",
     "zero-temperature free-energy surface under all declared acoustic sum rules", "eV",
     7e-6, 4e-7, qha_acoustic_modes),
])
CASE_PHASES.update(closure_unfolding_lj_displacements="force",closure_qha_acoustic_modes="force")
CASE_ROWS["closure_unfolding_lj_displacements"] = _schema("unfolding","displacement_symmetry","symmetry_prec","supercell_matrix")
CASE_ROWS["closure_qha_acoustic_modes"] = tuple(("task:qha.asr_type",mode,"") for mode in ("none","simple","reciprocal"))


def sscha_mixing_and_tolerance(provider, directory):
    configs = [(.1, 1, 1e-9), (.4, 1, 1e-9), (.3, 3, 1e-9), (.3, 3, 1.)]
    if provider == "ase":
        return {"ratio":4., "steps":[1,1,3,2], "converged":[False,False,False,True]}

    from ase_schema_lattice_followup_cases import HarmonicPath
    from ase_zero_analysis_cases import _three_atom_ifc, _three_atom_structure
    from canvas.core.builder import StructureBuilder
    from canvas.phonon.force_constants import StrictForceConstants
    from canvas.sscha.engine import SSCHAEngine

    hessian, _ = _three_atom_ifc()
    prim = _three_atom_structure()
    sc, ids, shifts = StructureBuilder.make_supercell(prim,[1,1,1])
    trial = StrictForceConstants(prim,sc,np.eye(3,dtype=int),ids,shifts,hessian)
    result = []
    for i,(alpha,iterations,threshold) in enumerate(configs):
        pot = HarmonicPath(sc.cartesian_coords,1.2*hessian)
        result.append(SSCHAEngine(prim,pot,{
            "auto_relax":False,"supercell_matrix":[1,1,1],"num_samples":24,
            "temperature_k":325.,"seed":710,"freq_conv_tol":threshold,"max_iters":iterations,
            "mixing_alpha":alpha,"output_prefix":f"sscha-controls{i}",
        },fc2_0k_data=trial).run())
    small, large = (r.fc2_sscha_data.ifc-hessian for r in result[:2])
    assert np.linalg.norm(small) > .001
    np.testing.assert_allclose(large,4*small,atol=2e-11)
    return {"ratio":np.linalg.norm(large)/np.linalg.norm(small),
            "steps":[r.iterations_completed for r in result],"converged":[r.converged for r in result]}


def sscha_lj_cell_relax(provider, directory):
    scale = 1.03
    p = _structure(provider, scale*FCC_PRIMITIVE, [[0,0,0]])
    if provider == "ase":
        from ase.filters import FrechetCellFilter
        from ase.optimize import BFGS

        p.calc = _calculator(provider)
        initial = p.get_volume()
        target = FrechetCellFilter(p, hydrostatic_strain=True)
        assert BFGS(target,logfile=None).run(fmax=1e-7,steps=100)
        return {"volume":[initial,p.get_volume()]}

    from canvas.sscha.engine import SSCHAEngine

    volumes = []
    for active in (False,True):
        calc = _calculator(provider)
        result = SSCHAEngine(p,calc,{
            "auto_relax":True,"relax_cell":active,"force_tol":1e-5,
            "temperature_k":10.,"supercell_matrix":[2,2,2],"max_iters":1,
            "num_samples":12,"output_prefix":f"sscha-cell{active}",
        }).run()
        volumes.append(result.primitive.volume)
    return {"volume":volumes}


def lattice_hermiticity_tolerance(provider, directory, scope):
    import warnings

    lattice = np.diag([2.4, 9., 11.])
    wave = np.array([.123,0,0])
    spring = np.array([[1.2,2.3,4.1],[0,0,0],[0,0,0]])
    tolerance = (5e-5, .05)
    bias, mass = .006, 26.9815385
    bands = _frequencies(wave.reshape(1,3),mass,spring)[0]
    if provider == "ase":
        # The opposing image error contributes only to Im D(q), so its
        # Hermitian average leaves the exact chain branches.
        return {"bands": [bands,bands] if scope == "phonon" else [bands],
                "tight_diagnostic": True, "loose_diagnostic": False}

    from ase_schema_lattice_cases import _write_full_ifc
    from canvas.core.structure import Structure
    from canvas.phonon.engine import PhononEngine
    from canvas.unfolding.engine import PhononUnfoldingEngine

    def blocks(a,b,shift):
        x = shift[0]
        diagonal = (2*spring[0] if not x else -spring[0]).copy()
        diagonal[0] += bias*x
        return np.diag(diagonal)

    primitive = Structure(lattice,["Al"],[[0,0,0]],backend="native",pbc=(True,False,False))
    data = _write_full_ifc(directory,lattice,[3,1,1],blocks)
    values = []
    flags = []
    for i, tol in enumerate(tolerance):
        key = ("herm_tol" if scope == "unfolding" else "hermitian_tol")
        params = {**data,"auto_kpath":False,"asr_type":"none","atomic_masses":[mass],
                  "verify":False,"calculate_dos":False,key:tol}
        phonon = PhononEngine(primitive,ZeroForce(),params)
        fc = phonon.extract_ifc()
        if scope == "phonon":
            with warnings.catch_warnings(record=True) as diagnostics:
                warnings.simplefilter("always")
                spectrum = phonon._make_solver(fc).solve_eigenvalues(wave @ primitive.reciprocal_lattice)[0]
            flags.append(any("raw non-Hermitian drift" in str(w.message) for w in diagnostics))
            values.append(spectrum)
        else:
            engine = PhononUnfoldingEngine(fc, params)
            try:
                spectrum = engine.run(path_definition=[("A",wave,"B",wave*1.1,2)]).discrete_bands[0]
                values.append(spectrum)
                flags.append(False)
            except ValueError as error:
                if "non-Hermitian" not in str(error) and "Hermiticity" not in str(error):
                    raise
                flags.append(True)
    return {"bands":values,"tight_diagnostic":flags[0],"loose_diagnostic":flags[1]}


CASES.extend([
    ("closure_sscha_mixing_tolerance", "SSCHAEngine.run",
     "linear first-update damping identity and physical convergence gate", "analytic",
     "actual IFC change, early convergence and bounded iteration exit", "dimensionless",
     1e-10,1e-9,sscha_mixing_and_tolerance),
    ("closure_sscha_lj_cell", "SSCHAEngine.run",
     "ASE LennardJones, FrechetCellFilter and BFGS", "ASE",
     "fixed strained volume versus relaxed equilibrium volume", "Å³",
     2e-4,2e-6,sscha_lj_cell_relax),
])
CASE_ROWS["closure_sscha_mixing_tolerance"] = _schema("sscha","mixing_alpha","freq_conv_tol")
CASE_ROWS["closure_sscha_lj_cell"] = _schema("sscha","relax_cell")
CASE_PHASES.update(closure_sscha_mixing_tolerance="force",closure_sscha_lj_cell="force")

for _scope,_task,_field in (
    ("phonon","phonon","hermitian_tol"),
    ("unfolding","unfolding","herm_tol"),
    ("unfolding_alias","unfolding","hermitian_tol"),
):
    _case_id = f"closure_{_scope}_hermiticity"
    CASES.append((_case_id,f"{_task} dynamical-matrix diagnostics",
                  "analytic odd-image perturbation and exact Hermitian Fourier spectrum", "analytic",
                  "configurable tolerance on a biased IFC and repaired spectrum when accepted",
                  "THz",3e-6,2e-6,partial(lattice_hermiticity_tolerance,scope=_scope)))
    CASE_ROWS[_case_id] = _schema(_task,_field)
