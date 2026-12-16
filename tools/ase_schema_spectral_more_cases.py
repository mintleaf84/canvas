"""Schema behavior on analytic FFT and spectral fixtures."""

from functools import partial
import json
import re

import numpy as np
from scipy.constants import Boltzmann, elementary_charge

from ase_schema_lattice_cases import THZ, ZeroForce, LENGTH, _frequencies, _monatomic_ifc
from ase_schema_lattice_followup_cases import HarmonicPath, _metric, _options
from ase_zero_analysis_cases import _sscha_covariance, _synthetic_energy, _three_atom_ifc, _three_atom_structure


H_THZ_EV = 4.135667696e-3
QHA_SPRINGS = np.full((3,3), 1.9) + 1.4*np.eye(3)


def unfolding_tetrahedron(provider, directory, method):
    lattice = LENGTH*np.eye(3)
    mass = 35.2
    springs = np.array([[1.4,2.1,5.1],[1.3,2.9,4.2],[.8,1.9,3.1]])
    shift = np.array([.23,.41,.17])
    primitive_mesh = np.array([12,12,12])
    if provider == "ase":
        fractional = ((np.indices(primitive_mesh).reshape(3,-1).T + shift)/primitive_mesh)
        frequencies = _frequencies(fractional,mass,springs)
        mean = frequencies.sum(axis=1).mean()
        return {"states":3., "channel_states":3., "zpe_micro_ev":.5e6*H_THZ_EV*mean,
                "mean_frequency":mean/3,"species_labels":["Al (Total)"]}

    from canvas.core.structure import Structure
    from canvas.phonon.engine import PhononEngine
    from canvas.unfolding.engine import PhononUnfoldingEngine

    primitive = Structure(lattice,["Al"],[[0,0,0]],backend="native")
    data = _monatomic_ifc(directory,lattice,[3,3,3],springs)
    fc = PhononEngine(primitive,ZeroForce(),{**data,"asr_type":"none","auto_kpath":False}).extract_ifc()
    engine = PhononUnfoldingEngine(fc,params={
        "atomic_masses":[mass], "asr_type":"none", "verify":False,
        "calculate_dos":True, "dos_method":method, "qpoint_mesh":primitive_mesh.tolist(),
        "qpoint_shift":shift.tolist(), "omega_points":1101,
    })
    nu, dos, pdos, labels, zpe = engine._compute_unfolded_dos(np.linspace(-.2,23.,1101))
    area = np.trapz(dos,nu)
    return {"states":area,"channel_states":np.trapz(pdos[:,0],nu),
            "zpe_micro_ev":1e6*zpe,"mean_frequency":np.trapz(dos*nu,nu)/area,"species_labels":labels}


class ToyQHA:
    """Independent cold EOS plus identical spring constants at every volume."""

    def __init__(self, model):
        self.model = model
        self.calls = 0
        self.displacement_calls = 0

    def compute(self, structure):
        self.calls += 1
        n = structure.num_atoms
        energy = n*_synthetic_energy(self.model,structure.volume/n)
        forces = np.zeros((n,3))
        if n == 1:
            return float(energy), forces, np.zeros((3,3))
        self.displacement_calls += 1
        scale = np.diag(structure.lattice)/3.
        positions = structure.cartesian_coords
        grid = np.rint(positions/scale).astype(int)
        displacement = positions-grid*scale
        order = np.ravel_multi_index((grid%3).T,(3,3,3))
        state = np.empty((27,3))
        state[order] = displacement
        state = state.reshape(3,3,3,3)
        force_grid = np.zeros_like(state)
        for axis in range(3):
            delta = np.roll(state,-1,axis=axis)-state
            energy += .5*np.sum(QHA_SPRINGS[axis]*delta**2)
            force_grid += QHA_SPRINGS[axis]*(delta-np.roll(delta,1,axis=axis))
        return float(energy), force_grid.reshape(27,3)[order],np.zeros((3,3))


def qha_cold_models(provider,directory,model):
    v0, temps = 21.3, np.array([0.,150.,300.])
    volumes = v0*np.linspace(.87,1.13,7)
    anchors = {"v0_300":20.9,"bt_300":106.}
    mass = 39.95
    mesh, shift = np.array([4,4,4]), .5
    width = .04
    if provider == "ase":
        q = (np.indices(mesh).reshape(3,-1).T+shift)/mesh
        nu = _frequencies(q,mass,QHA_SPRINGS).ravel()
        # Each sampled line has a normalized Gaussian with this physical
        # standard deviation. Integrate its harmonic free energy independently.
        x, weights = np.polynomial.hermite.hermgauss(28)
        omega = H_THZ_EV*(nu[:,None]+np.sqrt(2)*width*x)
        zpe = .5*nu.sum()*H_THZ_EV/np.prod(mesh)
        thermal = [0.]
        for t in temps[1:]:
            kbt = Boltzmann*t/elementary_charge
            thermal.append((kbt*np.log(-np.expm1(-omega/kbt))@weights).sum()/np.sqrt(np.pi)/np.prod(mesh))
        correction = zpe+np.asarray(thermal)
        b0 = .68*160.2176634
        return {"volumes":volumes,"surface":_synthetic_energy(model,volumes)[:,None]+correction,
                "v0":np.full(3,v0),"bulk":np.full(3,b0),"f0":-4.37+correction,
                "linear_expansion":np.zeros(3),"anchor_reference":[anchors[key] for key in anchors],
                "fd_calls":14}

    from canvas.core.structure import Structure
    from canvas.qha.engine import QHAEngine

    pot = ToyQHA(model)
    primitive = Structure(np.cbrt(v0)*np.eye(3),["Ar"],[[0,0,0]],backend="native")
    try:
        report = directory/"independent-fit.txt"
        result = QHAEngine(primitive,pot,{
            "eos_model":model, "relax_atoms":False, "strain_range":.13, "num_volumes":7,
            "temp_min":0., "temp_max":300., "temp_step":150., "supercell_matrix":[3,3,3],
            "qpoint_mesh":mesh.tolist(), "qpoint_shift":[shift]*3, "smearing_method":"gaussian",
            "smearing_width":width, "mesh_symmetry":True, "displacement_symmetry":True,
            "symmetry_prec":2e-6, "asr_type":"none", "output_prefix":"thermal",
            "output_report":str(report), "output_plot":"independent-fit.pdf", "ref_anchors":anchors,
        }).run()
        raw = report.read_text()
        assert "Reference comparison at 300 K:" in raw
        assert any(f.read_bytes().startswith(b"%PDF") for f in directory.glob("independent-fit*.pdf"))
        assert (directory/"thermal_qha_fv_curves.dat").is_file()
        anchor_values = [float(re.search(rf"{key}: calculated=[^,]+, reference=([^,]+),",raw)[1])
                         for key in anchors]
        return {"volumes":result.raw_volumes,"surface":result.fv_surface,"v0":result.v0_t,
                "bulk":result.b_t,"f0":result.helmholtz_f,"linear_expansion":result.alpha_l,
                "anchor_reference":anchor_values,"fd_calls":pot.displacement_calls}
    finally:
        (directory/"metrics.json").write_text(json.dumps({"force_evaluations":pot.calls})+"\n")


def _sscha_centroid_reference(provider,directory,temperature,seed,num_samples):
    values = _sscha_covariance(provider,directory)
    k = values["ifc2"]
    covariance = np.asarray(values["covariance"])[1]
    if temperature != 325.:
        raise ValueError("Fixture covariance is specified at 325 K")
    freq = np.asarray(values["frequencies"])[3:]
    expected_modes = np.array([[1.,0.,-1.],[1.,-2.,1.]])/np.sqrt([[2.],[6.]])
    vectors = np.kron(expected_modes,np.eye(3)).reshape(6,9)
    # For the three-site spring path the two spatial eigenvalues are 1 and 3.
    ordering = np.argsort(np.r_[np.array([.85,2.3,5.7]),3*np.array([.85,2.3,5.7])])
    vectors = vectors[ordering]
    normals = np.random.default_rng(seed).standard_normal((num_samples//2,9))[:,3:]
    modal_ms = (normals**2).mean(axis=0)*np.einsum("ki,ij,kj->k",vectors,covariance,vectors)
    return k, freq, modal_ms, vectors


def sscha_centroid_controls(provider,directory):
    temperature, seed, samples = 325., 697, 20
    k, freq, modal_ms, vectors = _sscha_centroid_reference("ase",directory,temperature,seed,samples)
    lr = .13
    offset = np.zeros((3,3))
    offset[0,1], offset[2,1] = .061,-.061
    force = -np.einsum("iajb,jb->ia",k,offset)
    if provider == "ase":
        return {"shift":lr*force,"disabled_shift":np.zeros_like(force),
                "maximum_force":np.max(abs(force)),"sample_modes":modal_ms,"frequency":freq}

    from canvas.core.builder import StructureBuilder
    from canvas.phonon.force_constants import StrictForceConstants
    from canvas.sscha.engine import SSCHAEngine

    primitive = _three_atom_structure()
    equilibrium = primitive.cartesian_coords.copy()
    primitive.cartesian_coords = equilibrium+offset
    sc, ids, translations = StructureBuilder.make_supercell(primitive,[1,1,1])
    fc = StrictForceConstants(primitive,sc,np.eye(3,dtype=int),ids,translations,k)
    potential = HarmonicPath(equilibrium,k)
    outputs = []
    start = primitive.cartesian_coords.copy()
    try:
        for idx, threshold in enumerate([.01,.4]):
            base = f"c-{idx}"
            result = SSCHAEngine(primitive,potential,{
                "supercell_matrix":[1,1,1],"temperature_k":temperature,"seed":seed,"num_samples":samples,
                "max_iters":1,"mixing_alpha":.37,"force_tol":threshold,"relax_positions":True,
                "lr_positions":lr,"extract_fc3":False,"calculate_scattering":False,"auto_relax":False,
                "output_prefix":base,"output_plot":f"{base}-selected.pdf",
            },fc2_0k_data=fc).run()
            assert any(f.read_bytes().startswith(b"%PDF") for f in directory.glob(f"{base}-selected*.pdf"))
            outputs.append(result)
        sample0 = np.array(potential.displacements[:samples])-offset
        sample1 = np.array(potential.displacements[samples:])-offset
        np.testing.assert_allclose(sample0,sample1,rtol=0,atol=1e-13)
        sample_modes = np.mean((sample0.reshape(samples,9)@vectors.T)**2,axis=0)
        return {"shift":outputs[0].primitive.cartesian_coords-start,
                "disabled_shift":outputs[1].primitive.cartesian_coords-start,
                "maximum_force":outputs[0].history_max_mean_force[0],
                "sample_modes":sample_modes,"frequency":outputs[0].freqs_sscha_thz[3:]}
    finally:
        _metric(directory,potential)


CASES=[
    (f"schema_unfolding_dos_{method}","PhononUnfoldingEngine unfolded DOS",
     "independent primitive-cell spring frequencies and reciprocal mesh moments","analytic",
     "total and projected modes per host cell, mean DOS frequency and zero-point energy","dimensionless, THz, μeV",
     .0025,1e-5,partial(unfolding_tetrahedron,method=method))
    for method in ("tetrahedron","blochl","ltm")
] + [
    (f"schema_qha_cold_{model}","QHAEngine.run",
     "exact cold curve and independent harmonic Gaussian energy integral","analytic",
     "isotherm surface, fitted volume/bulk modulus, thermal expansion, symmetry sampling and actual reports",
     "Å³, GPa, eV, K⁻¹",8e-6,2e-6,partial(qha_cold_models,model=model))
    for model in ("murnaghan","bm4","poirier_tarantola")
] + [
    ("schema_sscha_centroid_controls","SSCHAEngine.run",
     "Cartesian harmonic gradient and seeded quantum normal-mode variances","analytic",
     "known force-gated centroid update, antithetic snapshot moments and harmonic modes",
     "Å, Å², eV/Å, THz",2e-10,3e-9,sscha_centroid_controls),
]
CASE_OPTIONS={
    **{f"schema_unfolding_dos_{method}":(("unfolding","dos_method",method),)
       for method in ("tetrahedron","blochl","ltm")},
    **{f"schema_qha_cold_{model}":(("qha","eos_model",model),)
       for model in ("murnaghan","bm4","poirier_tarantola")},
    "schema_sscha_centroid_controls":_options(
        "sscha","seed","temperature_k","force_tol","relax_positions","lr_positions","output_plot"),
}
CASE_OPTIONS["schema_qha_cold_murnaghan"] += _options(
    "qha","displacement_symmetry","output_prefix","output_report","output_plot","ref_anchors")


class LineSpring:
    """A translationally invariant classical chain with three spring constants."""

    checkpoint_fingerprint = "five-site-harmonic-chain-1"

    def __init__(self, spring):
        self.spring = np.asarray(spring)
        self.displacements = []

    def compute(self, structure):
        xyz = structure.cartesian_coords
        displacement = xyz.copy()
        displacement[:,0] -= np.rint(xyz[:,0])
        self.displacements.append(displacement.copy())
        difference = np.roll(displacement,-1,axis=0)-displacement
        gradient = self.spring*difference
        return .5*np.sum(gradient*difference), gradient-np.roll(gradient,1,axis=0), np.zeros((3,3))


def unfolding_sampling(provider,directory,mechanism):
    length = 1.
    lattice = np.diag([length,10.,11.])
    spring = np.array([1.,1.7,3.3])
    x_q = np.linspace(.07,.23,4)
    q = np.column_stack((x_q,np.zeros((len(x_q),2))))
    mass = 39.95
    n, temp, seed = 25, 280., 917
    repeats = [5,1,1]
    step = .013
    if provider == "ase":
        modes = 2*THZ*np.sin(np.pi*x_q[:,None])*np.sqrt(spring/mass)
        expected = {"q":q,"bands":modes,"trace":np.full(4,3.),"fresh_fd_steps":6,"resumed_fd_steps":0}
        if mechanism == "tdep":
            variance = Boltzmann*temp/(elementary_charge*2*np.mean(spring))
            samples = np.random.default_rng(seed).normal(0,np.sqrt(variance),size=(n,repeats[0],3))
            expected["samples"] = samples-samples.mean(axis=1,keepdims=True)
        return expected

    from canvas.controller import CalculateController
    from canvas.core.structure import Structure

    primitive = Structure(lattice,["Ar"],[[0,0,0]],backend="native",pbc=(True,False,False))
    potential = LineSpring(spring)
    params = {
        "ifc_supercell":repeats, "phonon_method":mechanism, "tdep_mode":"stochastic",
        "tdep_samples":n,"tdep_random_seed":seed,"temperature_k":temp,"tdep_ridge_alpha":0.,
        "tdep_sampling_method":"legacy", "auto_relax":False,"auto_kpath":False,
        "asr_type":"simple", "displacement_symmetry":False, "calculate_dos":False,
        "finite_disp":step,"checkpoint_file":"line-progress.json", "output_prefix":"line",
        "qpath_segments":[("P",q[0],"Q",q[-1],len(q))],
    }
    try:
        controller = CalculateController(primitive,potential,params)
        result = controller.run("unfolding")
        outputs = {"q":result.q_coords_frac,"bands":result.discrete_bands,"trace":result.weights.sum(axis=1)}
        if mechanism == "tdep":
            outputs["samples"] = np.asarray(potential.displacements[-n:])
            outputs["fresh_fd_steps"] = len(potential.displacements)-n
            outputs["resumed_fd_steps"] = 0
        else:
            np.testing.assert_allclose(np.max(abs(np.array(potential.displacements))),step,atol=1e-13)
            outputs["fresh_fd_steps"] = len(potential.displacements)
            resumed = controller.run("unfolding",resume_calc=True,output_prefix="restored")
            np.testing.assert_array_equal(resumed.discrete_bands,result.discrete_bands)
            outputs["resumed_fd_steps"] = len(potential.displacements)-outputs["fresh_fd_steps"]
        assert (directory/"line_phonon_ebs.dat").is_file()
        return outputs
    finally:
        _metric(directory,potential)


def sscha_seed_dispersion(provider,directory):
    hessian, _ = _three_atom_ifc()
    amplitude, n, seed = .026,24,287
    if provider == "ase":
        known = _sscha_covariance(provider,directory)
        return {"ifc2":hessian,"frequency":known["frequencies"],"fd_max":amplitude,"force_evaluations":18+2*n}

    from canvas.sscha.engine import SSCHAEngine
    primitive = _three_atom_structure()
    potential = HarmonicPath(primitive.cartesian_coords,hessian)
    try:
        result = SSCHAEngine(primitive,potential,{
            "auto_relax":False,"supercell_matrix":[1,1,1],"init_disp_delta":amplitude,"seed":seed,
            "num_samples":n,"max_iters":2,"freq_conv_tol":1e-7,"mixing_alpha":.53,
            "extract_fc3":False,"calculate_scattering":False,"output_prefix":"seeded",
        }).run()
        assert result.converged
        return {"ifc2":result.fc2_sscha_data.ifc,"frequency":result.freqs_sscha_thz,
                "fd_max":np.max(abs(np.array(potential.displacements[:18]))),
                "force_evaluations":len(potential.displacements)}
    finally:
        _metric(directory,potential)


CASES += [
    (f"schema_unfolding_sampling_{mechanism}","CalculateController.run unfolding + IFC2 extraction",
     "explicit harmonic force law, closed-form Bloch frequencies and/or deterministic sampled displacements",
     "analytic","physical sampling and checkpoint routing through the unfolding workflow",
     "THz; Å",1e-6,3e-7,partial(unfolding_sampling,mechanism=mechanism))
    for mechanism in ("fd","tdep")
]
CASE_OPTIONS["schema_unfolding_sampling_fd"] = (
    ("unfolding","phonon_method","fd"),
) + _options("unfolding","finite_disp","resume_calc","checkpoint_file")
CASE_OPTIONS["schema_unfolding_sampling_tdep"] = (
    ("unfolding","phonon_method","tdep"),("unfolding","tdep_mode","stochastic"),
    ("unfolding","tdep_sampling_method","legacy"),
) + _options("unfolding","tdep_samples","tdep_random_seed","temperature_k")

CASES.append((
    "schema_sscha_fd_trial","SSCHAEngine.run with actual finite-displacement trial",
    "analytic Cartesian Hessian and exact pair displacements","analytic",
    "specified FD amplitude, exact trial Hessian and invariant harmonic spectral output",
    "Å, eV/Å², THz",1e-10,1e-9,sscha_seed_dispersion,
))
CASE_OPTIONS["schema_sscha_fd_trial"] = _options("sscha","init_disp_delta")
