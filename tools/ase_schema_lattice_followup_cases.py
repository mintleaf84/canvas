"""Additional schema behavior on independent lattice dynamics references."""

from functools import partial
import json

import numpy as np
from scipy.constants import Boltzmann, elementary_charge

from ase_physics_cases import qha
from ase_schema_lattice_cases import LENGTH, SPRINGS, THZ, ZeroForce, _frequencies, _monatomic_ifc
from ase_zero_analysis_cases import _sscha_covariance, _three_atom_ifc, _three_atom_structure


def _options(task, *names):
    return tuple((task, name, "parameter") for name in names)


def _ifc_engine(directory, **params):
    from canvas.core.structure import Structure
    from canvas.phonon.engine import PhononEngine

    lattice = LENGTH*np.eye(3)
    atoms = Structure(lattice, ["Al"], [[0,0,0]], backend="native")
    error = params.pop("onsite_error", 0.)
    springs = params.pop("fixture_springs", SPRINGS)
    files = _monatomic_ifc(directory, lattice, [3,3,3], springs, onsite_error=error)
    defaults = dict(auto_kpath=False, calculate_dos=False, atomic_masses=[26.], output_prefix="lattice-check")
    return PhononEngine(atoms, ZeroForce(), {**defaults, **files, **params})


def acoustic_projection(provider, directory, mode):
    mass, shift = 26., .41
    q = np.array([[0.,0.,0.],[.19,.23,-.25],[1/3,1/3,0.]])
    if provider == "ase":
        raw = (2*np.sin(np.pi*q))**2 @ SPRINGS + shift
        if mode == "simple":
            raw -= shift*np.prod((1+2*np.cos(2*np.pi*q))/3, axis=1)[:,None]
        return {"frequencies": np.sign(raw)*THZ*np.sqrt(abs(raw)/mass),
                "row_sum": np.eye(3)*(shift if mode == "none" else 0.)}
    engine = _ifc_engine(directory, asr_type=mode, onsite_error=shift, hermitian_tol=1e-7)
    fc = engine.extract_ifc()
    solver = engine._make_solver(fc)
    frequencies = [solver.solve_eigenvalues(s @ fc.primitive.reciprocal_lattice)[0] for s in q]
    return {"frequencies": frequencies, "row_sum": fc.ifc[0].sum(axis=1)}


def crossing_bands(provider, directory):
    spring = np.array([[.9,3.4,6.],[4.1,1.2,8.],[0.,0.,0.]])
    path = np.linspace([.32,0.,0.],[0.,.37,0.],6)
    if provider == "ase":
        raw = _frequencies(path, 26., spring)
        return {"q": path, "connected": raw, "sorted": np.sort(raw, axis=1)}

    curves = {}
    for sorted_bands, label in ((True,"connected"),(False,"sorted")):
        path_dir = directory/label
        path_dir.mkdir()
        engine = _ifc_engine(path_dir, fixture_springs=spring, asr_type="none", sort_bands=sorted_bands)
        fc = engine.extract_ifc()
        _, q, _, bands, *_ = engine.solve_dispersion(engine._make_solver(fc), path_definition=[
            ("A",path[0],"B",path[-1],6)
        ])
        curves[label] = bands
    return {"q":q, **curves}


def density_of_states(provider, directory, method):
    mesh = (4,4,4)
    shift = (.23,.41,.17)
    width = .19
    if provider == "ase":
        q = np.indices(mesh).reshape(3,-1).T
        nu = _frequencies((q+shift)/mesh,26.)
        if method != "lorentzian":
            return {"modes":3., "first_moment":nu.sum(axis=1).mean(),
                    "zpe":.5*4.135667696e-3*nu.sum(axis=1).mean()}
        frequencies = nu.ravel()
        upper = max(1.08*frequencies.max(), frequencies.max()+12*width)
        grid = np.linspace(0,upper,600)
        half = width/2
        pure = half / (np.pi*(half**2+(grid[:,None]-frequencies[None,:])**2))
        pure /= np.trapz(pure, grid, axis=0)
        return {"modes":3., "first_moment":np.trapz(grid*pure.sum(axis=1),grid)/len(nu),
                "zpe":.5*4.135667696e-3*nu.sum(axis=1).mean()}
    engine = _ifc_engine(directory, asr_type="none", calculate_dos=True, qpoint_mesh=mesh,
                         qpoint_shift=shift, smearing_method=method, smearing_width=width)
    fc = engine.extract_ifc()
    grid, dos, _, zpe, stable = engine.solve_physical_dos(engine._make_solver(fc))
    assert stable
    return {"modes":np.trapz(dos,grid), "first_moment":np.trapz(grid*dos,grid), "zpe":zpe}


class HarmonicPath:
    """Force oracle from an explicitly given Cartesian quadratic form."""

    def __init__(self, xyz, hessian):
        self.xyz = np.array(xyz, copy=True)
        self.hessian = hessian
        self.displacements = []

    def compute(self, structure):
        disp = structure.cartesian_coords-self.xyz
        self.displacements.append(disp.copy())
        gradient = np.einsum("iajb,jb->ia", self.hessian, disp)
        return float(.5*np.vdot(disp,gradient)), -gradient, np.zeros((3,3))


def _metric(directory, potential):
    (directory/"metrics.json").write_text(json.dumps({"force_evaluations": len(potential.displacements)})+"\n")


def sscha_harmonic_controls(provider, directory):
    hessian, _ = _three_atom_ifc()
    if provider == "ase":
        reference = _sscha_covariance(provider,directory)
        return {"frequency":reference["frequencies"], "ifc2":hessian, "fc3":reference["harmonic_ifc3"],
                "calls":48, "iters":2, "converged":True, "max_freq_change":0.}

    from canvas.core.builder import StructureBuilder
    from canvas.phonon.force_constants import StrictForceConstants
    from canvas.sscha.engine import SSCHAEngine

    prim = _three_atom_structure()
    sc, ids, shifts = StructureBuilder.make_supercell(prim,[1,1,1])
    fc = StrictForceConstants(prim,sc,np.eye(3,dtype=int),ids,shifts,hessian)
    pot = HarmonicPath(sc.cartesian_coords,hessian)
    try:
        report = directory/"sscha-selected.txt"
        params = dict(auto_relax=False, supercell_matrix=[1,1,1], temperature_k=325.,
                      seed=710, num_samples=24, max_iters=2, mixing_alpha=.41, freq_conv_tol=1e-6,
                      extract_fc3=True, asr_iters=11, calculate_scattering=False,
                      output_prefix="harmonic", output_report=str(report))
        result = SSCHAEngine(prim,pot,params,fc2_0k_data=fc).run()
        assert report.stat().st_size > 0
        assert (directory/"harmonic_force_constants_3rd.npz").is_file()
        snapshots = np.array(pot.displacements).reshape(2,24,3,3)
        np.testing.assert_allclose(snapshots[:,:12], -snapshots[:,12:], atol=2e-13)
        return {"frequency":result.freqs_sscha_thz, "ifc2":result.fc2_sscha_data.ifc,
                "fc3":result.ifc3_compact, "calls":len(pot.displacements), "iters":result.iterations_completed,
                "converged":result.converged,"max_freq_change":max(result.history_rms_dfreq)}
    finally:
        _metric(directory,pot)


def tdep_harmonic(provider, directory, sampling, asr_mode="simple"):
    hessian, springs = _three_atom_ifc()
    n, seed, temp = 32,932,275.
    if provider == "ase":
        output = {"ifc2":hessian, "sample_count":n, "fit_error":0.}
        if sampling == "legacy":
            spring_mean = np.mean(springs)*4/3
            sigma = np.sqrt(Boltzmann*temp/(elementary_charge*spring_mean))
            samples = np.random.default_rng(seed).normal(0,sigma,size=(n,3,3))
            output["displacements"] = samples-samples.mean(axis=1,keepdims=True)
        return output
    from canvas.phonon.engine import PhononEngine

    primitive = _three_atom_structure()
    pot = HarmonicPath(primitive.cartesian_coords,hessian)
    finite_disp = .019
    try:
        engine = PhononEngine(primitive,pot,dict(
            supercell_matrix=[1,1,1], phonon_method="tdep", tdep_mode="stochastic",
            auto_relax=False, finite_disp=finite_disp, asr_type=asr_mode, temperature_k=temp,
            tdep_samples=n, tdep_random_seed=seed, tdep_ridge_alpha=0.,
            tdep_sampling_method=sampling, tdep_symmetrize=False,
        ))
        fc = engine.extract_ifc()
        fit = engine.tdep_diagnostics["iterations"][0]["fit"]
        output = {"ifc2":fc.ifc, "sample_count":fit["frames"],
                  "fit_error":fit["force_rmse_ev_per_angstrom"]}
        snapshots = np.array(pot.displacements[-n:])
        np.testing.assert_allclose(snapshots.sum(axis=1),0,atol=1e-12)
        assert np.max(np.abs(snapshots)) > finite_disp
        if sampling == "legacy":
            output["displacements"] = snapshots
        return output
    finally:
        _metric(directory,pot)


CASES = [
    (f"schema_phonon_asr_{mode}", "PhononEngine.extract_ifc and StrictPhononSolver",
     "exact Fourier interpolation of compact blocks and mean projection", "analytic",
     "Gamma translation residual, analytic band shifts across q", "THz; eV/Å²",
     1e-6, 3e-7, partial(acoustic_projection,mode=mode))
    for mode in ("none","simple")
] + [
    ("schema_phonon_crossing_bands","PhononEngine.solve_dispersion",
     "independent polarization branches through an exact band crossing", "analytic",
     "mode continuity and sorted comparison on identical q points", "THz",
     1e-6, 3e-7, crossing_bands),
    ("schema_sscha_harmonic_controls","SSCHAEngine.run",
     "finite-temperature harmonic path closed form", "analytic",
     "antithetic ensemble counts, fixed-point IFC2 and zero IFC3", "THz; eV/Å²; eV/Å³",
     1e-8, 1e-9, sscha_harmonic_controls),
    ("schema_qha_bm3_mesh","QHAEngine.run","ASE Phonons and Birch–Murnaghan EOS", "ASE+analytic",
     "volume-temperature free-energy surface and equilibrium coefficients", "Å³; eV; GPa",
     5e-5, 5e-4, partial(qha,eos_model="bm3")),
]
CASES += [
    (f"schema_phonon_dos_{method}", "PhononEngine.solve_physical_dos",
     "analytic mode sums and truncated Lorentzian line profile" if method == "lorentzian" else
     "analytic mode sums and uniform vertex average",
     "analytic", "DOS normalization, first moment and harmonic zero-point energy",
     "modes; THz; eV", 5e-4 if method!="lorentzian" else 2e-5, 2e-6,
     partial(density_of_states,method=method))
    for method in ("tetrahedron","blochl","ltm","lorentzian")
]
CASES += [
    (f"schema_tdep_{sampling}_harmonic", "PhononEngine.extract_ifc and TDEPEngine.run",
     "Cartesian harmonic path and deterministic sampled coordinates", "analytic",
     "IFC2 recovery, rank-aware fit residual and stochastic displacement contract",
     "eV/Å²; eV/Å", 1e-8, 1e-9, partial(tdep_harmonic,sampling=sampling))
    for sampling in ("canonical","legacy")
]


CASE_OPTIONS = {
    "schema_phonon_asr_none": (("phonon","asr_type","none"),),
    "schema_phonon_asr_simple": (("phonon","asr_type","simple"),),
    "schema_phonon_crossing_bands": _options("phonon","sort_bands"),
    "schema_sscha_harmonic_controls": _options("sscha","supercell_matrix","num_samples","max_iters",
                                                "extract_fc3","output_prefix","output_report"),
    "schema_qha_bm3_mesh": (("qha","eos_model","bm3"),) + _options("qha","finite_disp","smearing_method","smearing_width"),
}
for method in ("tetrahedron","blochl","ltm","lorentzian"):
    CASE_OPTIONS[f"schema_phonon_dos_{method}"] = (("phonon","smearing_method",method),)
for sampling in ("canonical","legacy"):
    CASE_OPTIONS[f"schema_tdep_{sampling}_harmonic"] = (
        ("phonon","phonon_method","tdep"), ("phonon","tdep_mode","stochastic"),
        ("phonon","tdep_sampling_method",sampling),
    ) + _options("phonon","finite_disp","tdep_samples","temperature_k","tdep_ridge_alpha","tdep_random_seed")


def unfolding_asr(provider, directory):
    lattice = np.diag([2.4,9.,11.])
    spring = np.array([[.8,1.75,3.2],[0.,0.,0.],[0.,0.,0.]])
    shift, mass = .38, 36.5
    x = np.array([0., .071, .12])
    qpoints = np.column_stack((x,np.zeros((len(x),2))))
    if provider == "ase":
        energy = (2*np.sin(np.pi*qpoints))**2 @ spring + shift
        corrected = np.maximum(0,energy-shift*((1+2*np.cos(2*np.pi*x))/3)[:,None])
        return {"raw":THZ*np.sqrt(energy/mass),"projected":THZ*np.sqrt(corrected/mass),
                "mode_weights":np.ones((2,3,3))}
    from canvas.core.structure import Structure
    from canvas.phonon.engine import PhononEngine
    from canvas.unfolding.engine import PhononUnfoldingEngine

    primitive = Structure(lattice, ["Al"], [[0,0,0]], backend="native", pbc=(True,False,False))
    data = _monatomic_ifc(directory,lattice,[3,1,1],spring,onsite_error=shift)
    fc = PhononEngine(primitive,ZeroForce(),{**data,"asr_type":"none","auto_kpath":False}).extract_ifc()
    output = {}
    all_weights = []
    for enforce,label in ((False,"raw"),(True,"projected")):
        engine = PhononUnfoldingEngine(fc,params={
            "atomic_masses":[mass], "enforce_asr":enforce, "asr_type":"simple" if enforce else "none",
            "verify":True, "calculate_dos":False,
        })
        engine._run_diagnostic_audit()
        branches, residues = [], []
        for q in qpoints:
            reduced, offset = engine.mapper.fold_qpoint(q)
            freq, modes = engine.solver.solve(reduced @ engine.mapper.supercell.reciprocal_lattice)
            weight, _ = engine.projector.compute_weights(offset,modes)
            branches.append(freq[weight>.75])
            residues.append(weight[weight>.75])
        output[label] = branches
        all_weights.append(residues)
    return {**output,"mode_weights":all_weights}


def anharmonic_asr(provider,directory,mode):
    from ase_schema_lattice_force_cases import N, CUBIC, ChainPotential, _chain, _force_metrics

    pinning = .44
    if provider == "ase":
        raw = np.zeros((N,N,N))
        diagonal = np.arange(N)
        raw[diagonal,diagonal,diagonal] = pinning
        relative = np.eye(N)-1/N
        if mode == "iterative":
            corrected = np.einsum("ia,jb,kc,abc->ijk",relative,relative,relative,raw)
        elif mode == "simple":
            projected = np.einsum("jb,kc,ibc->ijk",relative,relative,raw)
            corrected = (projected + projected.transpose(1,0,2)+projected.transpose(2,1,0))/3
        else:
            corrected = raw
        tensor = np.zeros((3,N,3,N,3))
        tensor[0,:,0,:,0] = corrected[0]
        for bond in range(N):
            pattern = np.eye(N)[(bond+1)%N] - np.eye(N)[bond]
            for axis,cubic in enumerate(CUBIC):
                tensor[axis,:,axis,:,axis] += cubic*pattern[0]*np.outer(pattern,pattern)
        return {"ifc3":tensor,"drift_before":pinning,
                "drift_after":np.max(abs(tensor.sum(axis=1)))}
    from canvas.anharmonic.engine import AnharmonicEngine

    class PinnedChain(ChainPotential):
        def compute(self,structure,**kwargs):
            energy, forces, stress = super().compute(structure,**kwargs)
            x = structure.cartesian_coords[:,0].copy()
            x -= np.rint(x)
            energy += pinning*np.sum(x**3)/6
            forces[:,0] -= pinning*x**2/2
            return energy,forces,stress

    potential = PinnedChain()
    try:
        engine = AnharmonicEngine(_chain(),potential,params={
            "supercell_matrix":[N,1,1],"pair_cutoff":2.1,"asr_mode":mode,
            "asr_iters":90,"asr_tol":1e-13,"auto_relax":False,"calculate_scattering":False,
        })
        fc, before, after = engine.extract_ifc3()
        order = np.argsort(np.rint(engine.r_shifts[:,0]).astype(int)%N)
        tensor = np.take(np.take(fc[0],order,axis=1),order,axis=3)
        return {"ifc3":tensor,"drift_before":before,"drift_after":after}
    finally:
        _force_metrics(directory,potential)


CASES.append((
    "schema_unfolding_asr_projection","PhononUnfoldingEngine and UnfoldingProjector",
    "closed-form projected Fourier spectrum and pristine Bloch weights","analytic",
    "actual enabling of acoustic projection and solver verification across three wavevectors",
    "THz; dimensionless",1e-6,3e-7,unfolding_asr,
))
CASE_OPTIONS["schema_unfolding_asr_projection"] = (
    ("unfolding","asr_type","none"),("unfolding","asr_type","simple"),
) + _options("unfolding","enforce_asr","verify")

for mode in ("none","simple","iterative"):
    name=f"schema_ifc3_asr_{mode}"
    CASES.append((
        name,"AnharmonicEngine.extract_ifc3",
        "closed-form derivative tensor and full-index acoustic projection","analytic",
        "known translation defect, single projection sweep and iterative convergence","eV/Å³",
        1e-10,1e-9,partial(anharmonic_asr,mode=mode),
    ))
    CASE_OPTIONS[name] = (("anharmonic","asr_mode",mode),)
    if mode == "iterative":
        CASE_OPTIONS[name] += _options("anharmonic","asr_iters","asr_tol")


def phonon_fd_checkpoint(provider, directory):
    hessian, _ = _three_atom_ifc()
    amplitude = .027
    if provider == "ase":
        return {"ifc2":hessian, "maximum_offset":amplitude, "evaluations":18,
                "resume_evaluations":0, "identical":True}
    from canvas.phonon.engine import PhononEngine

    class CheckpointPath(HarmonicPath):
        checkpoint_fingerprint = "independent-three-atom-path-v1"

    primitive = _three_atom_structure()
    potential = CheckpointPath(primitive.cartesian_coords,hessian)
    params = dict(phonon_method="fd", supercell_matrix=[1,1,1], finite_disp=amplitude,
                  auto_relax=False, auto_kpath=False, asr_type="none",
                  displacement_symmetry=False, checkpoint_file="fit-progress.json")
    try:
        result = PhononEngine(primitive,potential,params).extract_ifc()
        count = len(potential.displacements)
        checkpoint = directory/"fit-progress.json"
        assert checkpoint.is_file() and checkpoint.stat().st_size > 0
        restored = PhononEngine(primitive,potential,{**params,"resume_calc":True}).extract_ifc()
        return {"ifc2":result.ifc, "maximum_offset":np.max(abs(np.asarray(potential.displacements))),
                "evaluations":count, "resume_evaluations":len(potential.displacements)-count,
                "identical":np.array_equal(result.ifc,restored.ifc)}
    finally:
        _metric(directory,potential)


def phonon_projection_filters(provider, directory):
    lattice = np.diag([4.8,5.2,5.6])
    basis = [[.18,.25,.31],[.58,.54,.66]]
    species = ["Na","Cl"]
    mass = np.array([22.99,35.45])
    spring = np.array([1.,2.3,4.2])
    endpoint = np.array([[.05,.10,.13],[.35,.14,.24]])
    length = 2*np.pi*np.linalg.norm((endpoint[1]-endpoint[0])/np.diag(lattice))
    spacing = length/19
    if provider == "ase":
        return {"labels":["Selected sodium","Bulk / Host"], "ids":[[0],[1]],
                "q":np.linspace(*endpoint,19),
                "optical":np.repeat((mass[::-1]/mass.sum())[None,None],19,axis=0)*np.ones((1,3,1)),
                "split_acoustic":np.tile(3*mass/mass.sum(),(19,1))}
    from canvas.core.structure import Structure
    from canvas.phonon.engine import PhononEngine
    from ase_schema_lattice_cases import _write_full_ifc
    primitive = Structure(lattice,species,basis,backend="native")
    data = _write_full_ifc(directory,lattice,[1,1,1],
                            lambda a,b,r: (1 if a==b else -1)*np.diag(spring),
                            species=species,basis=basis)
    engine = PhononEngine(primitive,ZeroForce(),{
        **data,"atomic_masses":mass.tolist(),"auto_kpath":False,"asr_type":"none","calculate_dos":False,
        "select_atoms":"1-2","select_species":"Na","select_x_range":"0.6,1.1",
        "select_y_range":"1.0,1.5","select_z_range":"1.5,2.0","channel_labels":["Selected sodium"],
        "complement_channel":True,"qpath_spacing":spacing,
    })
    _, q, _, _, _, projected, *_ = engine.solve_dispersion(engine._make_solver(engine.extract_ifc()),
        path_definition=[("U",endpoint[0],"W",endpoint[1],None)])
    return {"labels":[g.label for g in engine.atom_groups],"ids":[g.indices for g in engine.atom_groups],
            "q":q,"optical":projected[:,3:],"split_acoustic":projected[:,:3].sum(axis=1)}


CASES.extend([
    ("schema_phonon_fd_checkpoint","PhononEngine.extract_ifc",
     "quadratic Cartesian Hessian and exact centered differences","analytic",
     "physical displacement amplitude, exact IFC2 and zero additional evaluations on resume",
     "Å; eV/Å²",1e-10,1e-9,phonon_fd_checkpoint),
    ("schema_phonon_projection_filters","PhononEngine.solve_dispersion and AtomSelector",
     "two-mass optical and acoustic spectral projectors","analytic",
     "physical mass fractions, geometry intersection channels and q-path spacing",
     "dimensionless; reciprocal fraction",1e-10,1e-9,phonon_projection_filters),
])
CASE_OPTIONS["schema_phonon_fd_checkpoint"] = (("phonon","phonon_method","fd"),) + _options(
    "phonon","finite_disp","resume_calc","checkpoint_file"
)
CASE_OPTIONS["schema_phonon_projection_filters"] = _options(
    "phonon","select_atoms","select_species","select_x_range","select_y_range","select_z_range",
    "channel_labels","complement_channel","qpath_spacing",
)
