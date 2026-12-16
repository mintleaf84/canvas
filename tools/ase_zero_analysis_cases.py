"""Force-free checks with independent ASE and analytic references."""

from functools import partial

import numpy as np


GPA = 160.2176634  # SI conversion from the exact elementary charge.
H_THZ_EV = 4.135667696e-3


def _structure_frames():
    cell = np.array([[8., 0., 0.], [1.4, 8., 0.], [0.8, 1.2, 12.]])
    xyz = np.array([
        [[.3, .4, 1.1], [7.22, .49, 1.5], [.81, 1.68, 1.3], [4., 4., 6.]],
        [[.3, .4, 1.1], [6.68, .49, 1.5], [.83, 2.22, 2.7], [4., 4., 6.]],
        [[.3, .4, 1.1], [7.49, .49, 1.5], [.55, 1.49, 3.3], [4., 4., 6.]],
        [[.3, .4, 1.1], [5.78, .49, 1.5], [.73, 1.82, 3.0], [4., 4., 6.]],
    ])
    return xyz, cell, ["Na", "Cl", "Cl", "Ne"]


def _geometry(provider, directory, observable):
    xyz, cell, species = _structure_frames()
    radius = 3.0
    n_bins = 12
    if provider == "canvas":
        from canvas.md.analysis import TrajectoryAnalyzer

        analysis = TrajectoryAnalyzer(xyz, species, cell)
        if observable == "rdf":
            return analysis.calculate_rdf("Na", "Cl", radius, n_bins=n_bins, stride=1)
        if observable == "block-rdf":
            return analysis.calculate_time_resolved_rdf("Na", "Cl", radius, n_bins, 2)
        if observable == "rdf-2d":
            return analysis.calculate_rdf_2d("Na", "Cl", radius, n_bins, block_frames=2)
        if observable == "angle":
            return analysis.calculate_angle_distribution("Na", "Cl", radius, 12, 1)
        if observable == "dynamic-coordination":
            return analysis.calculate_dynamic_coordination("Na", "Cl", 2.0)
        return analysis.calculate_coordination_number("Na", "Cl", radius, stride=1)

    from ase import Atoms
    from ase.geometry.rdf import get_rdf

    frames = [Atoms(species, positions=x, cell=cell, pbc=True) for x in xyz]
    matrices = [frame.get_all_distances(mic=True) for frame in frames]
    distances = np.array(matrices)[:, 0, 1:3]
    if observable in {"rdf", "block-rdf"}:
        # ASE's distance_matrix path uses its own minimum-image calculation.
        values = [get_rdf(frame, radius, n_bins, elements=("Na", "Cl"), distance_matrix=matrix)
                  for frame, matrix in zip(frames, matrices)]
        hist, radii = zip(*values)
        if observable == "rdf":
            return radii[0], np.mean(hist, axis=0)
        return radii[0], np.array(hist).reshape(2, 2, n_bins).mean(axis=1), [[0, 2], [2, 4]]
    if observable == "rdf-2d":
        # Explicit periodic images in the in-plane metric, then annulus normalization.
        edges = np.linspace(0, radius, n_bins + 1)
        plane = cell[:2, :2]
        images = np.array([(i, j) for i in range(-1, 2) for j in range(-1, 2)]) @ plane
        delta = xyz[:, 1:3, :2] - xyz[:, :1, :2]
        r = np.min(np.linalg.norm(delta[:, :, None, :] + images, axis=-1), axis=-1)
        hist = np.array([np.histogram(row, edges)[0] for row in r])
        area = abs(np.linalg.det(plane))
        shells = np.pi * np.diff(edges**2)
        return (edges[:-1] + edges[1:])/2, hist.reshape(2, 2, n_bins).mean(axis=1)*area/(2*shells), [[0, 2], [2, 4]]
    if observable == "angle":
        angles = [frame.get_angle(1, 0, 2, mic=True) for frame, row in zip(frames, distances)
                  if np.all(row < radius)]
        edges = np.linspace(0, 180, 13)
        return (edges[:-1] + edges[1:])/2, np.histogram(angles, edges, density=True)[0]
    if observable == "dynamic-coordination":
        return (distances < 2).sum(axis=1, keepdims=True)
    edges = np.linspace(0, radius, 151)
    return (edges[:-1] + edges[1:])/2, (distances[:, :, None] < edges[1:]).sum(axis=(0, 1))/len(frames)


def _random_walk():
    from scipy.linalg import hadamard

    n_steps = 12
    # Orthogonal steps over the atom ensemble give exact linear MSD for
    # every starting frame, so ASE's single-origin estimator can be compared.
    signs = hadamard(64)[:, 1:3*n_steps+1].T.reshape(n_steps, 3, 64).transpose(0, 2, 1)
    amplitudes = np.array([.08, .13, .19])
    xyz = np.concatenate((np.zeros((1, 64, 3)), np.cumsum(signs*amplitudes, axis=0)))
    return xyz, amplitudes, 5.0


def _transport(provider, directory, observable):
    xyz, amplitudes, dt = _random_walk()
    species = ["Ar"] * xyz.shape[1]
    if provider == "canvas":
        from canvas.md.analysis import TrajectoryAnalyzer

        analysis = TrajectoryAnalyzer(xyz, species, 9*np.eye(3), timestep_fs=dt)
        if observable == "msd":
            time, total, components = analysis.calculate_msd("Ar", return_components=True)
            return time, total, components
        if observable == "diffusion":
            diffusion, r2 = analysis.calculate_diffusion_coefficient("Ar", fit_range=(0, 1))
            in_plane, plane_r2 = analysis.calculate_diffusion_coefficient(
                "Ar", fit_range=(0, 1), dim=2, axes=(0, 1)
            )
            return [diffusion, in_plane, r2, plane_r2]
        if observable == "van-hove":
            return analysis.calculate_van_hove("Ar", 1, r_max=1, n_bins=10)
        if observable == "non-gaussian":
            return analysis.calculate_non_gaussian("Ar", max_lag=1)
    if observable in {"msd", "diffusion"}:
        from ase import Atoms
        from ase.md.analysis import DiffusionCoefficient
        from ase.units import fs

        diffusion = DiffusionCoefficient([Atoms(species, positions=x) for x in xyz], dt*fs)
        diffusion.calculate()
        if observable == "msd":
            components = 2*diffusion.xyz_segment_ensemble_average[0, 0].T
            return np.arange(len(xyz))*dt/1000, components.sum(axis=1), components
        slope, _ = diffusion.get_diffusion_coefficients()
        # 1 Å²/fs = 0.1 cm²/s.
        return [slope[0]*fs*.1, diffusion.slopes[0, 0, :2].mean()*fs*.1, 1., 1.]
    if observable == "van-hove":
        edges = np.linspace(0, 1, 11)
        shell = 4*np.pi/3*np.diff(edges**3)
        hist = np.histogram([np.linalg.norm(amplitudes)], edges)[0]
        return (edges[:-1]+edges[1:])/2, hist/shell
    # Every one-step displacement has the same magnitude, so alpha_2 = -2/5.
    return [dt/1000], [-.4]


def _velocity(provider, directory, observable):
    n_frames, dt = 128, 4.0
    frequency = 9*1000/(n_frames*dt)
    phase = np.arange(n_frames)*2*np.pi*frequency*dt/1000
    v = np.zeros((n_frames, 2, 3))
    v[:, 0, 0] = .02*np.cos(phase)
    v[:, 1, 1] = .02*np.sin(phase)
    if provider == "canvas":
        from canvas.md.analysis import TrajectoryAnalyzer

        analysis = TrajectoryAnalyzer(np.zeros_like(v), ["Ar", "Ar"], 9*np.eye(3), dt, v)
        if observable == "vacf":
            return analysis.calculate_vacf()
        freq, power = analysis.calculate_vdos(max_freq_thz=500)
        return [freq[np.argmax(power)], np.trapz(power, freq)]
    if observable == "vacf":
        # Quadrature components make the finite-window dot product
        # independent of the initial phase for all time origins.
        return np.arange(n_frames)*dt/1000, np.cos(phase)
    return [frequency, 1.]


def _synthetic_energy(model, volume):
    e0, v0, b, bp, bpp = -4.37, 21.3, .68, 4.35, -.012
    ratio = volume/v0
    strain = (ratio**(-2/3) - 1)/2
    log_ratio = np.log(ratio)
    if model == "parabolic":
        return e0 + b*v0*(ratio - 1)**2/2
    if model == "sj":
        inverse_scale = ratio**(-1/3) - 1
        return e0 + 4.5*b*v0*inverse_scale**2 + 5*inverse_scale**3
    if model == "murnaghan":
        return e0 + b*v0/bp*(ratio - 1 + (ratio**(1-bp)-1)/(bp-1))
    if model == "bm3":
        return e0 + 4.5*b*v0*(strain**2 + (bp-4)*strain**3)
    if model == "bm4":
        gamma = GPA*b*bpp + bp*(bp-7) + 143/9
        return e0 + 4.5*b*v0*(strain**2 + (bp-4)*strain**3 + .75*gamma*strain**4)
    if model == "vinet":
        z = 1.5*(bp-1)*(1-ratio**(1/3))
        return e0 + 4*b*v0*(1+(z-1)*np.exp(z))/(bp-1)**2
    if model == "poirier_tarantola":
        return e0 + b*v0*(log_ratio**2/2 - (bp-2)*log_ratio**3/6)
    exponent = 1-bp/2
    return e0 + b*v0*(1 + ratio**exponent*(exponent*log_ratio-1))/exponent**2


_EOS_ASE = {
    "parabolic": "taylor", "murnaghan": "murnaghan", "bm3": "birchmurnaghan",
    "vinet": "vinet", "poirier_tarantola": "pouriertarantola", "sj": "sj",
    "anton_schmidt": "anton-schmidt",
}


def _eos_fit(provider, directory, model):
    v0, strain, n_points = 21.3, .15, 17
    samples = v0*np.linspace(1-strain, 1+strain, n_points)
    probes = v0*np.array([.89, 1., 1.11])
    if provider == "canvas":
        from canvas.core.structure import Structure
        from canvas.eos.engine import EOSEngine

        class VolumeEnergy:
            config = {"synthetic_eos": model}

            def compute(self, structure):
                return float(_synthetic_energy(model, structure.volume)), None, None

        lattice = np.cbrt(v0)*np.eye(3)
        engine = EOSEngine(Structure(lattice, [[0, 0, 0]], ["Ar"]), VolumeEnergy(), {
            "eos_model": model, "strain_range": strain, "num_points": n_points,
            "relax_atoms": False, "compare_all": False, "resume_calc": False,
            "output_prefix": str(directory/"fit"), "checkpoint_file": str(directory/"checkpoint.json"),
        })
        result = engine.run()
        if result.model_name != model:
            raise AssertionError(f"Unexpected fitted EOS {result.model_name!r}")
        return {
            "equilibrium": [result.v0_ang3, result.e0_ev, result.b0_gpa],
            "energy": result.energy(probes), "pressure": result.pressure(probes),
        }

    if model == "bm4":
        equilibrium = [v0, -4.37, .68*GPA]
        energy = lambda volume: _synthetic_energy(model, volume)
    else:
        from ase.eos import EquationOfState

        fit = EquationOfState(samples, _synthetic_energy(model, samples), eos=_EOS_ASE[model])
        volume, minimum, bulk = fit.fit()
        equilibrium = [volume, minimum, bulk*GPA]
        energy = (lambda volume: fit.fit0(volume**(-1/3))) if model == "sj" else (
            lambda volume: fit.func(volume, *fit.eos_parameters)
        )
    # Complex-step derivative avoids sensitivity to a finite-difference interval.
    return {"equilibrium": equilibrium, "energy": energy(probes),
            "pressure": -energy(probes.astype(complex)+1e-20j).imag*GPA/1e-20}


def _tensor(provider, directory, observable):
    eta = np.array([.011, -.023, .037, .042, -.057, .084])
    sigma = np.array([[.17, -.049, .078], [-.049, -.14, .107], [.078, .107, .031]])
    f = np.array([[1.08, .041, .03], [0., .94, -.06], [0., 0., 1.03]])
    if provider == "canvas":
        if observable == "voigt":
            from canvas.core.symmetry import voigt_to_strain_tensor as symmetry_strain
            from canvas.soec.deformations import stress_tensor_to_voigt, voigt_to_strain_tensor
            from canvas.toec.deformations import voigt_to_strain_tensor as finite_strain

            return {
                "symmetry_strain": symmetry_strain(eta), "linear_strain": voigt_to_strain_tensor(eta),
                "finite_strain": finite_strain(eta), "stress_gpa": stress_tensor_to_voigt(sigma),
            }
        if observable == "second-piola":
            from canvas.toec.deformations import stress_tensor_to_voigt_2nd_pk

            return stress_tensor_to_voigt_2nd_pk(sigma, f)
        from canvas.relax.gradients import mandel_voigt_to_symmetric_tensor, symmetric_tensor_to_mandel_voigt

        vector = symmetric_tensor_to_mandel_voigt(sigma)
        return {"vector": vector, "roundtrip": mandel_voigt_to_symmetric_tensor(vector),
                "squared_norm": np.dot(vector, vector)}

    from ase.stress import full_3x3_to_voigt_6_stress, voigt_6_to_full_3x3_strain

    if observable == "voigt":
        strain = voigt_6_to_full_3x3_strain(eta) - np.eye(3)
        return {"symmetry_strain": strain, "linear_strain": strain, "finite_strain": strain,
                "stress_gpa": full_3x3_to_voigt_6_stress(sigma)*GPA}
    if observable == "second-piola":
        # Apply the inverse deformation via solves on each tensor index.
        transformed = np.linalg.solve(f, np.linalg.solve(f, sigma).T).T
        return np.linalg.det(f)*full_3x3_to_voigt_6_stress(transformed)*GPA
    return {"vector": full_3x3_to_voigt_6_stress(sigma)*np.sqrt([1, 1, 1, 2, 2, 2]),
            "roundtrip": sigma, "squared_norm": np.sum(sigma*sigma)}


def _spring_blocks(translations, unstable=False):
    # A monatomic simple cubic crystal with distinct Cartesian spring
    # constants and nearest-neighbor translations along each axis.
    k = np.array([[2.6, 3.9, 6.1], [1.8, 2.7, 4.2], [1.1, 1.9, 2.9]])
    if unstable:
        k[:, 0] *= -1
    blocks = np.zeros((len(translations), 3, 3))
    home = np.all(translations == 0, axis=1)
    blocks[home] = 2*np.diag(k.sum(axis=0))
    for axis in range(3):
        neighbor = np.sum(translations**2, axis=1) == 1
        neighbor &= translations[:, axis] != 0
        blocks[neighbor] = -np.diag(k[axis])
    return blocks


def _phonon(provider, directory, observable):
    lattice = 3.2*np.eye(3)
    mesh, supercell, mass = (4, 4, 4), (3, 3, 3), 27.0
    q = np.array([[0, 0, 0], [.13, .23, -.32], [.37, .19, .19], [.5, .5, .5]])
    unstable = observable == "unstable"
    if provider == "canvas":
        from canvas.core.builder import StructureBuilder
        from canvas.core.structure import Structure
        from canvas.phonon.adp import AtomicDisplacementEngine
        from canvas.phonon.dos import PhononDosIntegrator
        from canvas.phonon.force_constants import StrictForceConstants
        from canvas.phonon.solver import StrictPhononSolver

        prim = Structure(lattice, [[0, 0, 0]], ["Al"])
        sc, indices, translations = StructureBuilder.make_supercell(prim, supercell)
        scaled = np.rint(np.linalg.solve(lattice.T, translations.T).T).astype(int)
        scaled = (scaled+1) % 3 - 1
        blocks = _spring_blocks(scaled, unstable)
        fc = StrictForceConstants(prim, sc, np.array(supercell), indices, translations, blocks.transpose(1, 0, 2)[None])
        if observable == "adp":
            solver = StrictPhononSolver(fc, quiet=True)
            return AtomicDisplacementEngine(solver, mesh).compute_adp_tensors([0, 175, 600])["U_cart"][:, 0]
        solver = StrictPhononSolver(fc, quiet=True, masses=[mass])
        q_cart = q @ prim.reciprocal_lattice
        if observable in {"bands", "unstable"}:
            solutions = np.array([solver.solve_eigenvalues(point)[0] for point in q_cart])
            return solutions
        if observable == "velocity":
            return np.array([solver.group_velocities(point, *solver.solve_eigenvalues(point)) for point in q_cart[1:3]])
        width = .12
        integrator = PhononDosIntegrator(solver, mesh, width, "gaussian")
        integrator.qpoint_shift = (.5, .5, .5)  # Same q points as ASE for even meshes.
        nu, dos, pdos, zpe, stable = integrator.integrate(num_omega=3201)
        return [np.trapz(dos, nu), np.trapz(pdos[:, 0], nu), np.trapz(nu*dos, nu), zpe, int(stable)]

    from ase import Atoms
    from ase.data import atomic_masses, atomic_numbers
    from ase.phonons import Phonons
    from scipy.constants import Boltzmann, atomic_mass, hbar

    if observable == "adp":
        mass = atomic_masses[atomic_numbers["Al"]]
    atoms = Atoms("Al", cell=lattice, pbc=True, masses=[mass])
    ph = Phonons(atoms, supercell=supercell, name=str(directory/"ase-phonons"))
    lattice_vectors = ph.compute_lattice_vectors().T
    ph.C_N = _spring_blocks(lattice_vectors, unstable)
    ph.D_N = ph.C_N/mass
    ph.m_inv_x = np.full(3, mass**-.5)
    if observable in {"bands", "unstable"}:
        return ph.band_structure(q, verbose=False)/H_THZ_EV
    if observable == "velocity":
        step = 2e-6
        # Cartesian angular wavevector q, yielding velocity 2π*dν/dq.
        frac_offsets = step*lattice.T/(2*np.pi)
        velocity = []
        for point in q[1:3]:
            plus = ph.band_structure(point+frac_offsets, verbose=False)
            minus = ph.band_structure(point-frac_offsets, verbose=False)
            velocity.append((plus-minus).T*(2*np.pi*.1)/(2*step*H_THZ_EV))
        return velocity
    if observable == "adp":
        grid = np.indices(mesh).reshape(3, -1).T/mesh
        freq = ph.band_structure(grid[1:], verbose=False)/H_THZ_EV
        omega = 2*np.pi*freq*1e12
        output = []
        for t in [0, 175, 600]:
            factor = 1 if t == 0 else 1/np.tanh(hbar*omega/(2*Boltzmann*t))
            adp = 1e20*hbar*factor/(2*mass*atomic_mass*omega)
            output.append(np.diag(adp.sum(axis=0)/len(grid)))
        return output
    dos = ph.get_dos(kpts=mesh, verbose=False)
    projected = ph.get_dos(kpts=mesh, indices=[0], verbose=False)
    energy, weights = dos.get_energies(), dos.get_weights()
    first_moment = np.dot(energy, weights)
    return [weights.sum(), projected.get_weights().sum(), first_moment/H_THZ_EV, .5*first_moment, 1]


def _crystal_thermo(provider, directory):
    nu = np.linspace(1, 32, 3101)
    dos = sum(np.exp(-.5*((nu-center)/.25)**2) for center in [4.5, 13.7, 27.2])
    dos *= 3/np.trapz(dos, nu)
    temperatures = np.array([60., 300., 900.])
    avogadro_times_ev = 96485.33212331001
    if provider == "canvas":
        from canvas.phonon.result import PhononResult

        empty = np.empty(0)
        result = PhononResult(empty, empty, empty, np.empty((0, 3)), empty, empty, [], [],
                              nu, dos, dos[:, None], None, True, None)
        props = result.compute_thermal_properties(temperatures)
        return {"internal": props["U_vib_ev"], "helmholtz": props["F_vib_ev"],
                "entropy": props["S_vib"]/avogadro_times_ev, "heat_capacity": props["Cv_per_cell"]}
    from ase.thermochemistry import CrystalThermo
    from ase.units import kB as ase_kb
    from scipy.constants import Boltzmann, elementary_charge

    # Match kB*T across the two CODATA releases, then apply the chain rule to S and Cv.
    scale = Boltzmann/(elementary_charge*ase_kb)
    temperatures *= scale
    thermo = CrystalThermo(dos/H_THZ_EV, nu*H_THZ_EV)
    internal = partial(thermo.get_internal_energy, verbose=False)
    return {
        "internal": [internal(t) for t in temperatures],
        "helmholtz": [thermo.get_helmholtz_energy(t, verbose=False) for t in temperatures],
        "entropy": [thermo.get_entropy(t, verbose=False)*scale for t in temperatures],
        "heat_capacity": [(internal(t+.01)-internal(t-.01))*scale/.02 for t in temperatures],
    }


CASES = [
    ("md-rdf-3d", "TrajectoryAnalyzer.calculate_rdf", "ase.geometry.rdf.get_rdf",
     "ASE", "bin centers and partial RDF", "Å; dimensionless", 1e-10, 1e-10, partial(_geometry, observable="rdf")),
    ("md-rdf-blocks", "TrajectoryAnalyzer.calculate_time_resolved_rdf", "ase.geometry.rdf.get_rdf",
     "ASE", "block RDF and frame intervals", "Å; dimensionless", 1e-10, 1e-10, partial(_geometry, observable="block-rdf")),
    ("md-rdf-2d", "TrajectoryAnalyzer.calculate_rdf_2d", "explicit periodic images and annuli",
     "analytic", "projected area-normalized partial RDF by block", "Å; dimensionless", 1e-10, 1e-10, partial(_geometry, observable="rdf-2d")),
    ("md-coordination", "TrajectoryAnalyzer.calculate_coordination_number", "ase.Atoms.get_all_distances",
     "ASE+analytic", "cumulative coordination with MIC", "Å; neighbors/atom", 1e-10, 1e-10, partial(_geometry, observable="coordination")),
    ("md-dynamic-coordination", "TrajectoryAnalyzer.calculate_dynamic_coordination", "ase.Atoms.get_all_distances",
     "ASE+analytic", "coordination count per frame", "neighbors/atom", 0, 0, partial(_geometry, observable="dynamic-coordination")),
    ("md-bond-angle", "TrajectoryAnalyzer.calculate_angle_distribution", "ase.Atoms.get_angle",
     "ASE+analytic", "bond-angle distribution with MIC", "degree; degree^-1", 1e-10, 1e-10, partial(_geometry, observable="angle")),
    ("md-msd", "TrajectoryAnalyzer.calculate_msd", "ase.md.analysis.DiffusionCoefficient.calculate",
     "ASE", "lag axis, total and Cartesian MSD", "ps; Å²", 1e-12, 1e-10, partial(_transport, observable="msd")),
    ("md-diffusion", "TrajectoryAnalyzer.calculate_diffusion_coefficient", "ase.md.analysis.DiffusionCoefficient",
     "ASE+analytic", "3D and in-plane Einstein coefficients and fit quality", "cm²/s; dimensionless", 1e-12, 1e-10, partial(_transport, observable="diffusion")),
    ("md-self-van-hove", "TrajectoryAnalyzer.calculate_van_hove", "constant one-step radial displacement",
     "analytic", "volume-normalized self van Hove distribution", "Å; Å^-3", 1e-10, 1e-10, partial(_transport, observable="van-hove")),
    ("md-non-gaussian", "TrajectoryAnalyzer.calculate_non_gaussian", "constant one-step radial displacement",
     "analytic", "non-Gaussian factor of a single radial shell", "ps; dimensionless", 1e-12, 1e-10, partial(_transport, observable="non-gaussian")),
    ("md-vacf", "TrajectoryAnalyzer.calculate_vacf", "quadrature sinusoid correlation",
     "analytic", "normalized VACF at each lag", "ps; dimensionless", 1e-12, 1e-10, partial(_velocity, observable="vacf")),
    ("md-vdos", "TrajectoryAnalyzer.calculate_vdos", "exact periodic sinusoid",
     "analytic", "VDOS peak and unit-area normalization", "THz; dimensionless", 1e-10, 1e-10, partial(_velocity, observable="vdos")),
    ("tensor-voigt", "symmetry/soec/toec.voigt_to_strain_tensor; soec.stress_tensor_to_voigt",
     "ase.stress.voigt_6_to_full_3x3_strain / full_3x3_to_voigt_6_stress",
     "ASE", "engineering shear factors and Cauchy stress order", "dimensionless; GPa", 1e-10, 1e-7,
     partial(_tensor, observable="voigt")),
    ("tensor-second-piola", "toec.stress_tensor_to_voigt_2nd_pk", "linear solve and ase.stress.full_3x3_to_voigt_6_stress",
     "ASE+analytic", "Cauchy to second Piola-Kirchhoff stress", "GPa", 1e-10, 1e-7,
     partial(_tensor, observable="second-piola")),
    ("tensor-mandel", "relax.gradients.symmetric_tensor_to_mandel_voigt / mandel_voigt_to_symmetric_tensor",
     "ase.stress.full_3x3_to_voigt_6_stress with Mandel weights",
     "ASE+analytic", "Mandel components, inverse and Frobenius norm", "eV/Å³; (eV/Å³)²", 1e-12, 1e-10,
     partial(_tensor, observable="mandel")),
    ("phonon-ifc-bands", "StrictPhononSolver.solve_eigenvalues", "ase.phonons.Phonons.band_structure",
     "ASE", "Γ acoustic zeros and nonzero-q eigenfrequencies", "THz", 2e-6, 1e-7,
     partial(_phonon, observable="bands")),
    ("phonon-ifc-imaginary", "StrictPhononSolver.solve_eigenvalues", "ase.phonons.Phonons.band_structure",
     "ASE", "signed imaginary modes and nonzero-q stable modes", "THz", 2e-6, 1e-7,
     partial(_phonon, observable="unstable")),
    ("phonon-ifc-group-velocity", "StrictPhononSolver.group_velocities", "ase.phonons.Phonons.band_structure / central difference",
     "ASE+analytic", "Cartesian group velocity by mode", "km/s", 2e-6, 2e-7,
     partial(_phonon, observable="velocity")),
    ("phonon-ifc-dos", "PhononDosIntegrator.integrate", "ase.phonons.Phonons.get_dos",
     "ASE", "three modes, primitive-atom PDOS, first moment, ZPE and stability on matched meshes",
     "modes/cell; modes·THz/cell; eV/cell; dimensionless", 2e-6, 2e-7, partial(_phonon, observable="dos")),
    ("phonon-ifc-adp", "AtomicDisplacementEngine.compute_adp_tensors", "ASE phonon frequencies and harmonic oscillator variance",
     "ASE+analytic", "Γ acoustic exclusion and anisotropic displacement tensors", "Å²", 1e-9, 2e-6,
     partial(_phonon, observable="adp")),
    ("phonon-crystal-thermodynamics", "PhononResult.compute_thermal_properties", "ase.thermochemistry.CrystalThermo",
     "ASE", "internal and Helmholtz energy, entropy and heat capacity", "eV/cell; eV/(K·cell)",
     1e-9, 1e-6, _crystal_thermo),
]

for model in (*_EOS_ASE, "bm4"):
    reference = ("ase.eos.EquationOfState.fit:" + _EOS_ASE[model]) if model in _EOS_ASE else "analytic fourth-order Eulerian strain EOS"
    CASES.append((
        "eos-synthetic-" + model.replace("_", "-"), "EOSEngine.run / EOSResult.energy / EOSResult.pressure",
        reference, "ASE+analytic" if model in _EOS_ASE else "analytic",
        "equilibrium volume, minimum energy, bulk modulus and off-equilibrium E/P",
        "Å³; eV; GPa", 1e-5, 4e-7, partial(_eos_fit, model=model),
    ))


def _unfolding(provider, directory):
    from scipy.constants import atomic_mass, elementary_charge

    length, mass = 2.4, 28.085
    basis = np.diag([length, 9., 11.])
    matrix = np.diag([3, 1, 1])
    springs = np.array([.8, 1.75, 3.2])
    qx = .137
    offsets = np.array([-1/3, 0, 1/3])
    conversion = np.sqrt(elementary_charge/(atomic_mass*1e-20))/(2*np.pi*1e12)
    if provider == "ase":
        return {"cosets": offsets, "dispersions": 2*np.abs(np.sin(np.pi*(qx+offsets)))[:, None]
                *np.sqrt(springs/mass)*conversion,
                "weight_total": [3., 3., 3.], "sum_over_cosets": np.ones(9),
                "maximum_leakage": 0., "weighted_modes": np.full(3, 3)}

    from canvas.core.builder import StructureBuilder
    from canvas.core.structure import Structure
    from canvas.phonon.force_constants import StrictForceConstants
    from canvas.unfolding.dynmat import SupercellDynamicalMatrixSolver
    from canvas.unfolding.mapper import UnfoldingMapper
    from canvas.unfolding.projector import UnfoldingProjector

    primitive = Structure(basis, [[0, 0, 0]], ["Si"])
    sc, ids, shifts = StructureBuilder.make_supercell(primitive, matrix)
    radial = np.rint(shifts[:, 0]/length).astype(int) % 3
    blocks = np.array([2., -1., -1.])[radial, None, None]*np.diag(springs)
    fc = StrictForceConstants(primitive, sc, matrix, ids, shifts, blocks.transpose(1, 0, 2)[None])
    mapper = UnfoldingMapper(fc)
    solver = SupercellDynamicalMatrixSolver(mapper)
    projector = UnfoldingProjector(mapper)
    k, _ = mapper.fold_qpoint(np.array([qx, 0., 0.]))
    frequencies, modes = solver.solve(k @ sc.reciprocal_lattice)
    weight_rows, dispersion, counts = [], [], []
    order = np.argsort(mapper.commensurate_points[:, 0])
    for g in mapper.commensurate_points[order]:
        weights, _ = projector.compute_weights(g, modes)
        weight_rows.append(weights)
        active = weights > .5
        dispersion.append(frequencies[active])
        counts.append(active.sum())
    weights = np.array(weight_rows)
    return {"cosets": mapper.commensurate_points[order, 0], "dispersions": np.array(dispersion),
            "weight_total": weights.sum(axis=1), "sum_over_cosets": weights.sum(axis=0),
            "maximum_leakage": np.max(np.minimum(weights, np.abs(1.-weights))), "weighted_modes": counts}


def _three_atom_ifc():
    # Three atoms joined by two Cartesian-anisotropic springs. The path
    # graph Laplacian has eigenvalues 0, 1, and 3.
    bond = np.diag([.85, 2.3, 5.7])
    laplacian = np.array([[1., -1., 0.], [-1., 2., -1.], [0., -1., 1.]])
    return np.kron(laplacian, bond).reshape(3, 3, 3, 3), np.diag(bond)


def _three_atom_structure():
    from canvas.core.structure import Structure

    return Structure(np.diag([10., 12., 13.]), [[.15, .3, .2], [.4, .25, .32], [.62, .28, .36]], ["Si"]*3)


def _tdep(provider, directory):
    target, _ = _three_atom_ifc()
    offset = np.array([[.02, -.04, .01], [-.03, .03, -.02], [.01, .01, .01]])
    if provider == "ase":
        return {"ifc": target, "offset": offset, "rmse": 0.}

    from canvas.core.builder import StructureBuilder
    from canvas.phonon.force_constants import StrictForceConstants
    from canvas.phonon.tdep import TDEPEngine

    primitive = _three_atom_structure()
    supercell, ids, shifts = StructureBuilder.make_supercell(primitive, (1, 1, 1))
    baseline = StrictForceConstants(primitive, supercell, np.eye(3, dtype=int), ids, shifts, .55*target)
    # A balanced orthogonal design and nonzero sample mean test the fitted
    # slope separately from the intercept. No calculator is used.
    orthogonal = .02*np.eye(9).reshape(9, 3, 3)
    coords = np.concatenate((orthogonal, -orthogonal)) + .009
    forces = -np.einsum("iajb,tjb->tia", target, coords) + offset
    engine = TDEPEngine(primitive, None, (1, 1, 1), baseline_fc=baseline, ridge_alpha=0.)
    fc = engine.fit_force_constants(coords, forces)
    return {"ifc": fc.ifc, "offset": engine.fit_diagnostics["constant_force_offsets"],
            "rmse": engine.fit_diagnostics["force_rmse_ev_per_angstrom"]}


def _ifc3_projection(provider, directory):
    from itertools import permutations

    rng = np.random.default_rng(120)
    raw = rng.normal(size=(9, 9, 9))
    if provider == "ase":
        # For a one-cell motif all Cartesian DOFs appear in the compact tensor.
        # The three acoustic projectors commute with the permutation average.
        relative = np.eye(9) - np.kron(np.full((3, 3), 1/3), np.eye(3))
        symmetric = sum(raw.transpose(p) for p in permutations(range(3)))/6
        projected = np.einsum("ia,jb,kc,abc->ijk", relative, relative, relative, symmetric)
        return {"tensor": projected, "asr_drift": 0., "idempotence": 0.}

    from canvas.anharmonic.triplets import AnharmonicTripletEngine

    options = {"supercell": _three_atom_structure(), "prim_indices": np.arange(3),
               "r_shifts": np.zeros((3, 3)), "tol": 1e-13}
    projected = AnharmonicTripletEngine.enforce_third_order_asr(raw.reshape((3, 3)*3), **options)
    repeated = AnharmonicTripletEngine.enforce_third_order_asr(projected, **options)
    return {"tensor": projected.reshape(9, 9, 9),
            "asr_drift": AnharmonicTripletEngine.compute_max_asr_drift(projected),
            "idempotence": np.max(np.abs(repeated-projected))}


def _sscha_covariance(provider, directory):
    from scipy.constants import Boltzmann, atomic_mass, elementary_charge, hbar

    hessian, springs = _three_atom_ifc()
    temperatures = (0., 325.)
    if provider == "ase":
        mass = 28.085*atomic_mass
        eigenvectors = np.array([[1., 0., -1.], [1., -2., 1.]]) / np.sqrt([[2.], [6.]])
        omega = np.sqrt(np.array([[1.], [3.]])*springs*elementary_charge/(mass*1e-20))
        covariance = []
        for t in temperatures:
            coth = 1 if t == 0 else 1/np.tanh(hbar*omega/(2*Boltzmann*t))
            weights = 1e20*hbar*coth/(2*mass*omega)
            covariance.append(np.einsum("ki,ka,kj,ab->iajb", eigenvectors, weights, eigenvectors, np.eye(3)).reshape(9, 9))
        frequencies = np.concatenate((np.zeros(3), np.sort(omega.ravel())/(2*np.pi*1e12)))
        return {"frequencies": frequencies, "covariance": covariance, "ifc2": hessian,
                "harmonic_ifc3": np.zeros((3, 3)*3)}

    from canvas.sscha.correlation import SupercellCorrelationMatrix
    from canvas.sscha.ensemble import StochasticFCExtractor

    corr = SupercellCorrelationMatrix(_three_atom_structure(), hessian)
    covariance = [corr.compute_matrices(t)[0] for t in temperatures]
    # Use deterministic points with exactly the target covariance. Pairwise
    # sign symmetry gives zero third-order moments for a harmonic ensemble.
    values, vectors = np.linalg.eigh(covariance[-1])
    samples = vectors*np.sqrt(9*np.maximum(values, 0.))
    samples = np.concatenate((samples.T, -samples.T)).reshape(18, 3, 3)
    forces = -np.einsum("iajb,tjb->tia", hessian, samples)
    fit = StochasticFCExtractor.extract_fc2(samples, forces, corr.upsilon_matrix)
    cubic = StochasticFCExtractor.extract_fc3_compact(samples, forces, fit, [0, 1, 2], corr.upsilon_matrix)
    return {"frequencies": corr.frequencies_thz, "covariance": covariance, "ifc2": fit, "harmonic_ifc3": cubic}


def _isf(provider, directory):
    velocity = np.array([[.044, -.01, .02], [-.012, .025, .011], [.098, -.036, -.013]])
    time = np.arange(11)
    coords = time[:, None, None]*velocity + np.array([[0, 0, 0], [3, 0, 0], [1, 2, 0]])
    q = np.array([[.31, -.23, .09], [.11, .29, -.18]])
    if provider == "canvas":
        from canvas.md.analysis import TrajectoryAnalyzer

        lags, value = TrajectoryAnalyzer(coords, ["Ar"]*3, 9*np.eye(3)).calculate_isf("Ar", q, max_lag=6)
    else:
        lags = np.arange(7)
        value = np.exp(1j*lags[:, None, None]*(q @ velocity.T)).mean(axis=2)
    return {"lags": lags, "real": value.real, "imag": value.imag}


def _residence(provider, directory):
    contact = np.array([[1, 1, 0, 1, 1], [0, 1, 1, 0, 1], [0, 0, 1, 0, 0]], dtype=bool)
    if provider == "canvas":
        from canvas.md.analysis import TrajectoryAnalyzer

        analysis = TrajectoryAnalyzer(np.zeros((5, 3, 3)), ["Ar"]*3, 8*np.eye(3))
        return {"intermittent": analysis.calculate_residence(contact),
                "continuous": analysis.calculate_residence(contact, continuous=True)}

    expected = {}
    for continuous in (False, True):
        survived = np.zeros(5)
        origins = np.zeros(5, int)
        for lag in range(5):
            for pair in contact:
                for start in np.flatnonzero(pair[:len(pair)-lag]):
                    origins[lag] += 1
                    survived[lag] += all(pair[start:start+lag+1]) if continuous else pair[start+lag]
        expected["continuous" if continuous else "intermittent"] = (survived/origins, origins)
    return expected


CASES.extend([
    ("phonon-unfolding-commensurate", "SupercellDynamicalMatrixSolver.solve / UnfoldingProjector.compute_weights",
     "monatomic spring chain dispersion and discrete Fourier orthogonality",
     "analytic", "pristine unfolded branches, mode count and weight completeness", "THz; dimensionless",
     1e-8, 2e-7, _unfolding),
    ("phonon-tdep-known-forces", "TDEPEngine.fit_force_constants",
     "Cartesian spring network, deterministic displacements and force offsets",
     "analytic", "IFC2, residual force bias and fit error", "eV/Å²; eV/Å", 1e-11, 1e-9, _tdep),
    ("phonon-ifc3-s3-asr", "AnharmonicTripletEngine.enforce_third_order_asr",
     "orthogonal projection with graph translation nullspace and S3 average",
     "analytic", "full IFC3, acoustic sum rule, projection idempotence", "eV/Å³", 1e-11, 1e-10, _ifc3_projection),
    ("sscha-harmonic-covariance", "SupercellCorrelationMatrix.compute_matrices / StochasticFCExtractor.extract_fc2 and extract_fc3_compact",
     "three-atom spring path and quantum oscillator normal coordinates",
     "analytic", "harmonic covariance, exact IFC2 recovery and vanishing IFC3", "THz; Å²; eV/Å²; eV/Å³",
     1e-10, 1e-7, _sscha_covariance),
    ("md-self-isf", "TrajectoryAnalyzer.calculate_isf", "constant-velocity phase evolution",
     "analytic", "complex self intermediate scattering at two q vectors", "dimensionless", 1e-12, 1e-10, _isf),
    ("md-contact-residence", "TrajectoryAnalyzer.calculate_residence", "explicit origin enumeration",
     "analytic", "intermittent and continuous survival with origin counts", "dimensionless", 1e-12, 1e-10, _residence),
])
