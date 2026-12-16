"""Small independent ASE references for CANVAS force-consuming workflows."""

from functools import partial, wraps
import json

import numpy as np


EPSILON = 0.2
SIGMA = 3.405
CUTOFF = 4.7
GPA_PER_EV_A3 = 160.2176634
PLANCK_EV_THz = 0.004135667696
FCC_A = SIGMA * 2 ** (2 / 3)
FCC_PRIMITIVE = 0.5 * FCC_A * (np.ones((3, 3)) - np.eye(3))
FCC_CONVENTIONAL = FCC_A * np.eye(3)
FCC_BASIS = np.array([[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])
ARGON_MASS = 39.95
SUPERCELL = (3, 3, 3)
DISPLACEMENT = 1e-3
QPOINTS = np.array([[0, 0, 0], [0.1, 0.2, 0.3], [0.5, 0.5, 0.5]])


def _record(calc, forces, stress):
    audit = calc.audit
    audit["calculator_calls"] += 1
    if forces is not None:
        audit["force_evaluations"] += 1
        audit["max_force_ev_a"] = max(
            audit["max_force_ev_a"], float(np.linalg.norm(forces, axis=1).max()))
    if stress is not None:
        audit["stress_evaluations"] += 1
        audit["max_stress_ev_a3"] = max(audit["max_stress_ev_a3"], float(abs(stress).max()))


def _double_well(positions):
    x, y, z = positions[0] - 4.0
    dy = y - 0.15 * (1.0 - x * x)
    energy = 0.5 * (x * x - 1.0) ** 2 + dy * dy + z * z
    force = -np.array([[2.0 * x * (x * x - 1.0) + 0.6 * x * dy, 2 * dy, 2 * z]])
    return float(energy), force


def _calculator(provider, well=False):
    if provider == "ase":
        from ase.calculators.calculator import Calculator, all_changes
        from ase.calculators.lj import LennardJones

        class ObservedLJ(LennardJones):
            def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
                super().calculate(atoms, properties, system_changes)
                _record(self, self.results["forces"], self.results.get("stress"))

        class DoubleWell(Calculator):
            implemented_properties = ["energy", "forces"]

            def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
                super().calculate(atoms, properties, system_changes)
                energy, forces = _double_well(self.atoms.positions)
                self.results.update(energy=energy, forces=forces)
                _record(self, forces, None)

        calc = DoubleWell() if well else ObservedLJ(epsilon=EPSILON, sigma=SIGMA, rc=CUTOFF)
    else:
        from canvas.potentials.lennard_jones import LennardJonesPotential

        class ObservedLJ(LennardJonesPotential):
            def compute(self, struct, compute_forces=True, compute_stress=True):
                energy, forces, stress = super().compute(struct, compute_forces, compute_stress)
                _record(self, forces, stress)
                return energy, forces, stress

        class DoubleWell(ObservedLJ):
            def compute(self, struct, compute_forces=True, compute_stress=True):
                energy, forces = _double_well(struct.cart_coords)
                forces = forces if compute_forces else None
                _record(self, forces, None)
                return energy, forces, None

        calc = (DoubleWell if well else ObservedLJ)(epsilon=EPSILON, sigma=SIGMA, cutoff=CUTOFF)
    calc.audit = dict(calculator_calls=0, force_evaluations=0, max_force_ev_a=0.0,
                      stress_evaluations=0, max_stress_ev_a3=0.0)
    return calc


def _structure(provider, lattice, fractional, pbc=(True, True, True)):
    species = ["Ar"] * len(fractional)
    if provider == "ase":
        from ase import Atoms
        return Atoms(species, scaled_positions=fractional, cell=lattice, pbc=pbc,
                     masses=[ARGON_MASS] * len(species))

    from canvas.core.structure import Structure
    return Structure(lattice, species, fractional, backend="native",
                     pbc_dimension=sum(pbc), pbc=pbc)


def _instrument(function):
    @wraps(function)
    def evaluate(provider, directory, **options):
        calc = _calculator(provider, well=function.__name__ == "neb")
        try:
            result = function(provider, directory, calc, **options)
            return np.asarray(result, dtype=float).tolist()
        finally:
            (directory / "metrics.json").write_text(json.dumps(calc.audit, indent=2) + "\n")

    return evaluate


def _ase_phonons(atoms, calc, qpoints, name):
    from ase.phonons import Phonons
    phonons = Phonons(atoms, calc, supercell=SUPERCELL, delta=DISPLACEMENT, name=str(name))
    phonons.run()
    phonons.read(method="standard", acoustic=True)
    return phonons.band_structure(qpoints, verbose=False)


@_instrument
def phonon(provider, directory, calc):
    atoms = _structure(provider, FCC_PRIMITIVE, [[0, 0, 0]])
    if provider == "ase":
        return _ase_phonons(atoms, calc, QPOINTS, directory / "displacements") / PLANCK_EV_THz

    from canvas.phonon.engine import PhononEngine
    engine = PhononEngine(atoms, calc, dict(
        supercell_matrix=SUPERCELL, finite_disp=DISPLACEMENT, auto_relax=False,
        auto_kpath=False, calculate_dos=False, displacement_symmetry=False,
        qpath_segments=[
            ("G", QPOINTS[0], "Q", QPOINTS[1], 2),
            ("Q", QPOINTS[1], "L", QPOINTS[2], 2),
        ], resume_calc=False,
    ))
    result = engine.run()
    frequencies = []
    for qpoint in QPOINTS:
        indices = np.flatnonzero(np.all(np.isclose(result.q_coords_frac, qpoint), axis=1))
        frequencies.append(np.sort(result.bands[indices[0]]))
    return frequencies


@_instrument
def eos(provider, directory, calc):
    atoms = _structure(provider, FCC_PRIMITIVE, [[0, 0, 0]])
    if provider == "ase":
        from ase.eos import EquationOfState
        volumes, energies = [], []
        for ratio in np.linspace(0.94, 1.06, 9):
            strained = atoms.copy()
            strained.calc = calc
            strained.set_cell(atoms.cell * ratio ** (1 / 3), scale_atoms=True)
            volumes.append(strained.get_volume())
            energies.append(strained.get_potential_energy())
        v0, e0, bulk = EquationOfState(volumes, energies, eos="birchmurnaghan").fit()
        return [*volumes, *energies, v0, e0, bulk * GPA_PER_EV_A3]

    from canvas.eos.engine import EOSEngine
    result = EOSEngine(atoms, calc, dict(
        strain_range=0.06, num_points=9, eos_model="bm3", relax_atoms=False,
        compare_all=False, resume_calc=False,
    )).run()
    return [*result.raw_volumes, *result.raw_energies,
            result.v0_ang3, result.e0_ev, result.b0_gpa]


@_instrument
def relax(provider, directory, calc):
    box = np.eye(3) * 14
    atoms = _structure(provider, box, [[0.3, 0.5, 0.5], [0.6, 0.5, 0.5]], (False,) * 3)
    tolerance = 1e-6
    if provider == "ase":
        from ase.constraints import FixAtoms
        from ase.optimize import BFGS
        atoms.calc = calc
        atoms.set_constraint(FixAtoms(indices=[0]))
        assert BFGS(atoms, logfile=None).run(fmax=tolerance, steps=120)
        return [*atoms.positions.ravel(), atoms.get_potential_energy()]

    from canvas.relax.engine import RelaxEngine
    atoms.selective_mask = np.array([[False] * 3, [True] * 3])
    result = RelaxEngine(atoms, calc, dict(
        relax_mode="positions", optimizer_type="fire", force_tol=tolerance,
        max_iters=300, traj_interval=0,
    )).run()
    assert result.converged, result.termination_reason
    return [*result.structure.cart_coords.ravel(), result.final_energy]


@_instrument
def relax_cell(provider, directory, calc, cell_filter="frechet"):
    atoms = _structure(provider, 1.03 * FCC_PRIMITIVE, [[0, 0, 0]])
    pressure_gpa = 0.5
    if provider == "ase":
        from ase.filters import FrechetCellFilter
        from ase.optimize import BFGS

        atoms.calc = calc
        filtered = FrechetCellFilter(
            atoms, hydrostatic_strain=True, scalar_pressure=pressure_gpa / GPA_PER_EV_A3,
        )
        assert BFGS(filtered, logfile=None).run(fmax=1e-7, steps=120)
        pressure = -np.mean(atoms.get_stress()[:3]) * GPA_PER_EV_A3
        return [*np.asarray(atoms.cell).ravel(), atoms.get_volume(),
                atoms.get_potential_energy(), pressure]

    from canvas.relax.engine import RelaxEngine
    result = RelaxEngine(atoms, calc, dict(
        relax_mode="cell", optimizer_type="lbfgs", cell_filter=cell_filter,
        preserve_symmetry=True, target_pressure=pressure_gpa, stress_tol=1e-5,
        grad_tol=1e-8, max_iters=120, traj_interval=0,
    )).run()
    assert result.converged, result.termination_reason
    return [*result.structure.lattice.ravel(), result.structure.volume,
            result.final_energy, result.final_pressure]


@_instrument
def soec(provider, directory, calc):
    atoms = _structure(provider, FCC_PRIMITIVE, [[0, 0, 0]])
    if provider == "ase":
        stiffness = np.zeros((6, 6))
        step = 1e-5
        for i, (x, y) in enumerate(((0, 0), (1, 1), (2, 2), (1, 2), (2, 0), (0, 1))):
            deformation = np.zeros((3, 3))
            deformation[x, y] += 0.5
            deformation[y, x] += 0.5
            stress = []
            for sign in (-1, 1):
                strained = atoms.copy()
                strained.calc = calc
                strained.set_cell(atoms.cell @ (np.eye(3) + sign * step * deformation),
                                  scale_atoms=True)
                stress.append(strained.get_stress())
            stiffness[:, i] = (stress[1] - stress[0]) / (2 * step) * GPA_PER_EV_A3
        return stiffness

    from canvas.soec.engine import SOECEngine
    result = SOECEngine(atoms, calc, dict(
        lattice_dim="3d", soec_method="stress", relax_atoms=False, auto_relax=False,
        strain_range=1e-3, num_points=5, resume_calc=False,
    )).run()
    return result.stiffness_matrix


@_instrument
def toec(provider, directory, calc):
    atoms = _structure(provider, FCC_PRIMITIVE, [[0, 0, 0]])
    # Directional contractions probe the six independent cubic coefficients.
    directions = np.array([
        [1, 0, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0], [1, 1, 1, 0, 0, 0],
        [1, 0, 0, 1, 0, 0], [1, 0, 0, 0, 1, 0], [0, 0, 0, 1, 1, 1],
    ])
    if provider == "ase":
        result = []
        strain = np.linspace(-1e-3, 1e-3, 5)
        for xx, yy, zz, yz, xz, xy in directions:
            eta = np.array([[xx, xy / 2, xz / 2], [xy / 2, yy, yz / 2],
                            [xz / 2, yz / 2, zz]])
            energies = []
            for delta in strain:
                eigvals, eigvecs = np.linalg.eigh(np.eye(3) + 2 * delta * eta)
                stretch = (eigvecs * np.sqrt(eigvals)) @ eigvecs.T
                strained = atoms.copy()
                strained.calc = calc
                strained.set_cell(atoms.cell @ stretch, scale_atoms=True)
                energies.append(strained.get_potential_energy())
            coefficient = np.polynomial.polynomial.polyfit(strain, energies, 3)[3]
            result.append(6 * coefficient / atoms.get_volume() * GPA_PER_EV_A3)
        return result

    from unittest.mock import patch
    from canvas.toec.engine import TOECEngine

    # Keep the complete sampling and tensor fit while skipping 56 fit PDFs.
    with patch("canvas.toec.result.TOECResult.plot"):
        result = TOECEngine(atoms, calc, dict(
            lattice_dim="3d", toec_method="energy", relax_atoms=False, auto_relax=False,
            strain_range=1e-3, num_points=5, resume_calc=False,
        )).run()
    return np.einsum("ni,nj,nk,ijk->n", directions, directions, directions,
                     result.toec_tensor_6x6x6)


@_instrument
def tensile(provider, directory, calc):
    atoms = _structure(provider, FCC_CONVENTIONAL, FCC_BASIS)
    if provider == "ase":
        samples = []
        for strain in (0, 0.01, 0.02, 0.03):
            strained = atoms.copy()
            strained.calc = calc
            strained.set_cell(atoms.cell @ np.diag([1 + strain, 1, 1]), scale_atoms=True)
            samples.append([strain, np.log1p(strain),
                            strained.get_stress()[0] * GPA_PER_EV_A3,
                            strained.get_potential_energy(), strained.get_volume()])
        return samples

    from canvas.tensile.engine import TensileEngine
    result = TensileEngine(atoms, calc, dict(
        deformation_mode="x", lattice_dim="3d", relax_transverse=False,
        noise_amplitude=0, max_strain=0.03, strain_step=0.01,
        resume_calc=False,
    )).run()
    return np.column_stack((result.engineering_strains, result.true_strains,
                            result.tensile_stresses, result.energies, result.volumes))


@_instrument
def gsfe(provider, directory, calc):
    box = np.diag([5.6, 5.6, 16.0])
    fractional = [[0.25, 0.25, 0.35], [0.25, 0.25, 0.56]]
    atoms = _structure(provider, box, fractional, (True, True, False))
    if provider == "ase":
        shifts = np.array([(i / 4, j / 4) for i in range(4) for j in range(4)])
        energies = []
        for x, y in shifts:
            shifted = atoms.copy()
            shifted.calc = calc
            shifted.positions[1] += np.array([x, y, 0]) @ box
            energies.append(shifted.get_potential_energy())
        gamma = (energies - np.min(energies)) / (5.6 ** 2) * 16021.76634
        return np.column_stack((shifts, gamma))

    from canvas.gsfe.engine import GSFEngine
    result = GSFEngine(atoms, calc, dict(
        grid_mesh=[4, 4], relax_mode="rigid", calibrate_aa=False, slide_atoms="2",
        fixed_atoms="1", calc_shear_stress=False, fft_interpolate=False, resume_calc=False,
    )).run()
    return np.column_stack((result.disp_fractional, result.gamma_mj_per_m2))


@_instrument
def neb(provider, directory, calc, constrain_y=False, optimizer_type="fire"):
    box = np.eye(3) * 8
    initial = _structure(provider, box, [[3 / 8, 0.5, 0.5]], (False,) * 3)
    final = _structure(provider, box, [[5 / 8, 0.5, 0.5]], (False,) * 3)
    tolerance = 5e-5
    if provider == "ase":
        from ase.constraints import FixCartesian
        from ase.mep import NEB
        from ase.optimize import FIRE

        images = [initial] + [initial.copy() for _ in range(3)] + [final]
        for image in images:
            image.calc = calc
            if constrain_y:
                image.set_constraint(FixCartesian(0, mask=(False, True, False)))
        path = NEB(images, k=0.25, climb=True, method="improvedtangent",
                   allow_shared_calculator=True)
        path.interpolate()
        assert FIRE(path, logfile=None).run(fmax=tolerance, steps=500)
        energies = np.array([image.get_potential_energy() for image in images])
        maximum = energies.argmax()
        outputs = [energies[maximum] - energies[0], energies[maximum] - energies[-1],
                   *images[maximum].positions[0]]
        if constrain_y:
            outputs.extend(image.positions[0, 1] for image in images)
        return outputs

    from canvas.neb.engine import NEBEngine
    if constrain_y:
        initial.selective_mask = final.selective_mask = np.array([[True, False, True]])
    result = NEBEngine(initial, calc, dict(
        final_structure=final, n_images=3, interp_method="linear", use_mic=False,
        spring_constant=0.25, adaptive_springs=False, climb_image=True, optimizer_type=optimizer_type,
        climb_min_iters=1, force_tol=tolerance, max_iters=500, resume_calc=False,
    )).run()
    assert result.is_converged
    maximum = result.energies.argmax()
    outputs = [result.forward_barrier, result.reverse_barrier,
               *result.path_structures[maximum].cart_coords[0]]
    if constrain_y:
        outputs.extend(image.cart_coords[0, 1] for image in result.path_structures)
    return outputs


@_instrument
def qha(provider, directory, calc, eos_model="bm3"):
    atoms = _structure(provider, FCC_PRIMITIVE, [[0, 0, 0]])
    temperatures = np.array([0, 10, 20, 30])
    mesh = (6, 6, 6)
    strain_range = 0.06
    points = 7
    if provider == "ase":
        from ase.dft.kpoints import monkhorst_pack
        from ase.eos import EquationOfState
        from ase.units import kB

        qpoints = monkhorst_pack(mesh)
        volumes, rows = [], []
        for index, ratio in enumerate(np.linspace(1 - strain_range, 1 + strain_range, points)):
            strained = atoms.copy()
            strained.calc = calc
            strained.set_cell(atoms.cell * ratio ** (1 / 3), scale_atoms=True)
            energy = strained.get_potential_energy()
            modes = _ase_phonons(strained, calc, qpoints, directory / f"volume-{index}")
            assert np.min(modes) > 0
            zpe = (0.5 * modes).sum() / len(qpoints)
            free = [
                energy + zpe + (kB * temp * np.log(-np.expm1(-modes / (kB * temp))).sum()
                                / len(qpoints) if temp else 0.0)
                for temp in temperatures
            ]
            volumes.append(strained.get_volume())
            rows.append(free)

        ase_model = {"bm3": "birchmurnaghan", "vinet": "vinet"}[eos_model]
        fit = [EquationOfState(volumes, values, eos=ase_model).fit()
               for values in np.transpose(rows)]
        volume, minimum, bulk = np.transpose(fit)
        return [*np.ravel(rows), *volume, *minimum, *(bulk * GPA_PER_EV_A3)]

    from canvas.qha.engine import QHAEngine
    result = QHAEngine(atoms, calc, dict(
        strain_range=strain_range, num_volumes=points, eos_model=eos_model, relax_atoms=False,
        temp_min=0, temp_max=30, temp_step=10, qpoint_mesh=mesh,
        supercell_matrix=SUPERCELL, finite_disp=DISPLACEMENT,
        displacement_symmetry=False, qpoint_shift=[0.5, 0.5, 0.5],
        smearing_method="gaussian", smearing=0.01,
    )).run()
    np.testing.assert_array_equal(result.temperatures, temperatures)
    return [*result.fv_surface.ravel(), *result.v0_t, *result.helmholtz_f, *result.b_t]


CASES = [
    ("phonon-fd", "PhononEngine.run", "ase.phonons.Phonons", "ASE native",
     "Sorted frequencies at Γ, (0.1, 0.2, 0.3), and L", "THz", 2e-5, 2e-5, phonon),
    ("eos-bm3", "EOSEngine.run", "ase.eos.EquationOfState", "ASE native",
     "Sample volumes and energies; fitted V₀, E₀ and B₀", "Å³, eV, GPa", 2e-5, 2e-5, eos),
    ("relax-dimer", "RelaxEngine.run", "ase.optimize.BFGS", "ASE native",
     "Fixed-atom relaxed dimer coordinates and energy", "Å, eV", 2e-5, 1e-6, relax),
    ("relax-cell", "RelaxEngine.run", "ase.filters.FrechetCellFilter + ase.optimize.BFGS",
     "ASE native", "Relaxed FCC cell, volume, energy and pressure at 0.5 GPa",
     "Å, Å³, eV, GPa", 2e-5, 1e-6, relax_cell),
    ("soec-static", "SOECEngine.run", "ASE LJ + central differences", "ASE calculator + numerical reference",
     "Full cubic stiffness matrix from clamped-ion deformation", "GPa", 2e-3, 3e-4, soec),
    ("toec-static", "TOECEngine.run", "ASE LJ + Green-Lagrange energy derivatives",
     "ASE calculator + numerical reference", "Six independent cubic TOEC contractions",
     "GPa", 5e-3, 5e-4, toec),
    ("tensile-clamped", "TensileEngine.run", "ASE LJ + affine deformation",
     "ASE calculator + numerical reference", "Engineering and true strain, stress, energy and volume",
     "dimensionless, GPa, eV, Å³", 2e-6, 1e-6, tensile),
    ("gsfe-rigid", "GSFEngine.run", "ASE LJ + rigid registry shifts", "ASE calculator + numerical reference",
     "Fractional shifts and sampled gamma relative to grid minimum", "dimensionless, mJ/m²", 1e-6, 1e-6, gsfe),
    ("neb-double-well", "NEBEngine.run", "ase.mep.NEB + ase.optimize.FIRE", "ASE native",
     "Forward and reverse barriers and transition-state coordinates", "eV, Å", 5e-5, 1e-6, neb),
    ("neb-constrained", "NEBEngine.run", "ase.mep.NEB + ase.constraints.FixCartesian",
     "ASE native", "Constrained barrier, transition state, and frozen y of every image",
     "eV, Å", 5e-5, 1e-6, partial(neb, constrain_y=True)),
    ("qha-thermal", "QHAEngine.run", "ASE Phonons + harmonic mode sum + ASE EquationOfState",
     "ASE components + numerical reference", "Free-energy surface and fitted volumes, energies and moduli",
     "eV, Å³, GPa", 5e-5, 5e-4, qha),
]
