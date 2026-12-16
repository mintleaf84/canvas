"""Behavioral coverage on remaining lattice dynamics settings."""

from functools import partial

import numpy as np
from scipy.constants import Boltzmann, atomic_mass, elementary_charge, hbar

from ase_schema_lattice_cases import THZ, ZeroForce, _write_full_ifc
from ase_schema_lattice_followup_cases import HarmonicPath, _metric, _options
from ase_zero_analysis_cases import _three_atom_ifc, _three_atom_structure


def _same_mass_dimer():
    from canvas.core.structure import Structure

    lattice = np.diag([12.,14.,15.])
    fractional = [[.23,.34,.41],[.38,.46,.52]]
    return Structure(lattice,["Ar","Ar"],fractional,backend="native")


def tdep_md_controls(provider,directory,scope):
    """Fit a held harmonic force model from a short actual TDEP trajectory."""
    spring = np.array([.85,2.3,5.7])
    k = np.kron([[1,-1],[-1,1]],np.diag(spring)).reshape(2,3,2,3)
    steps, dt, stride, equil = 30,.7,2,7
    times = dt*np.arange(0,steps+1,stride)
    discard = np.count_nonzero(times/dt < equil)
    if provider == "ase":
        return {"fit":k,"time_fs":times,"retained":len(times)-discard,
                "discarded":discard,"force_rmse":0.}
    from ase.io import read
    from canvas.phonon.engine import PhononEngine

    primitive = _same_mass_dimer()
    potential = HarmonicPath(primitive.cartesian_coords,k)
    params = {
        "supercell_matrix":[1,1,1],"phonon_method":"tdep","auto_relax":False,"auto_kpath":False,
        "temperature_k":180.,"tdep_mode":"md","tdep_md_steps":steps,"tdep_stride":stride,
        "tdep_timestep_fs":dt,"tdep_equilibration_steps":equil,"tdep_random_seed":808,
        "tdep_ridge_alpha":0.,"asr_type":"simple",
    }
    if scope == "unfolding":
        from canvas.unfolding.schema import phonon_extraction_params
        params["ifc_supercell"] = params.pop("supercell_matrix")
        params = phonon_extraction_params(params)
    try:
        engine = PhononEngine(primitive,potential,params)
        fc = engine.extract_ifc()
        saved = read(directory/"tdep_sampling_trajectory.extxyz",index=":")
        diag = engine.tdep_diagnostics
        assert diag["status"] == "md_fit"
        return {"fit":fc.ifc,"time_fs":[frame.info["Time"] for frame in saved],
                "retained":diag["retained_frames"],"discarded":diag["discarded_frames"],
                "force_rmse":diag["fit"]["force_rmse_ev_per_angstrom"]}
    finally:
        _metric(directory,potential)


def tdep_quantum_probe(provider,directory,scope):
    """At 0 K classical probes short-circuit, while quantum forces have a finite width."""
    springs = np.array([.19,1.7,8.])
    k = np.kron([[1,-1],[-1,1]],np.diag(springs)).reshape(2,3,2,3)
    n, seed, m = 24,611,39.95
    omega = np.sqrt(2*springs*elementary_charge/(atomic_mass*m*1e-20))
    var_bond = hbar/(m*atomic_mass*omega)*1e20
    draws = np.random.default_rng(seed).normal(size=(n,3))
    if provider == "ase":
        return {"classical_calls":12,"quantum_calls":12+n,"ifc":k,
                "squared_bond_displacement_a2":draws**2*var_bond}
    from canvas.phonon.engine import PhononEngine

    primitive = _same_mass_dimer()
    potential = HarmonicPath(primitive.cartesian_coords,k)
    base = {
        "supercell_matrix":[1,1,1],"phonon_method":"tdep","auto_relax":False,"auto_kpath":False,
        "temperature_k":0.,"tdep_mode":"stochastic","tdep_sampling_method":"canonical",
        "tdep_samples":n,"tdep_random_seed":seed,"tdep_ridge_alpha":0.,"asr_type":"simple",
    }
    if scope == "unfolding":
        from canvas.unfolding.schema import phonon_extraction_params
        base["ifc_supercell"] = base.pop("supercell_matrix")
        base = phonon_extraction_params(base)
    result = {}
    try:
        for active,name in ((False,"classical"),(True,"quantum")):
            offset = len(potential.displacements)
            task = PhononEngine(primitive,potential,{**base,"tdep_quantum_sampling":active})
            fit = task.extract_ifc()
            result[f"{name}_calls"] = len(potential.displacements)-offset
            np.testing.assert_allclose(fit.ifc,k,atol=1e-10,rtol=0)
        samples = np.array(potential.displacements[-n:])
        delta = samples[:,1]-samples[:,0]
        return {**result,"ifc":fit.ifc,"squared_bond_displacement_a2":delta**2}
    finally:
        _metric(directory,potential)


def qha_clamped_relax(provider,directory):
    """A diagonal two-atom internal strain at fixed volume with a known minimizer."""
    spring = np.array([1.2,2.5,3.7])
    k = np.kron([[1,-1],[-1,1]],np.diag(spring)).reshape(2,3,2,3)
    lattice = np.diag([12.,14.,15.])
    fractional = [[.23,.34,.41],[.38,.46,.52]]
    equilibrium = np.asarray(fractional)@lattice
    offset = np.array([[.18,-.09,.16],[-.18,.09,-.16]])
    if provider == "ase":
        return {"minimum":0.,"volume":np.linalg.det(lattice),"cell":lattice,
                "bond":equilibrium[1]-equilibrium[0],"no_relax_energy":2*np.sum(spring*offset[0]**2),
                "loose_energy":2*np.sum(spring*offset[0]**2)}
    from canvas.qha.engine import QHAEngine

    primitive = _same_mass_dimer()
    primitive.cartesian_coords += offset
    potential = HarmonicPath(equilibrium,k)
    try:
        engine = QHAEngine(primitive,potential,{"relax_atoms":True,"force_tol":5e-6})
        minimum,value = engine._relax_internal_coordinates(primitive)
        no_relax = QHAEngine(primitive,potential,{"relax_atoms":False})
        _, initial = no_relax._relax_internal_coordinates(primitive)
        loose = QHAEngine(primitive,potential,{"relax_atoms":True,"force_tol":1.5})
        _, loose_energy = loose._relax_internal_coordinates(primitive)
        return {"minimum":value,"volume":minimum.volume,"cell":minimum.lattice,
                "bond":minimum.cartesian_coords[1]-minimum.cartesian_coords[0],"no_relax_energy":initial,
                "loose_energy":loose_energy}
    finally:
        _metric(directory,potential)


def sscha_trial_floor(provider,directory):
    """One weak imaginary mode uses the user floor while positive modes retain their widths."""
    spring = np.array([-.0001,1.4,3.8])
    k = np.kron([[1,-1],[-1,1]],np.diag(spring)).reshape(2,3,2,3)
    seed,n,m = 231,20,39.95
    frequencies = np.sign(spring)*THZ*np.sqrt(2*abs(spring)/m)
    floors = [1.1,2.2]
    if provider == "ase":
        # Signed imaginary frequency is sorted first, ahead of the translations.
        rng = np.random.default_rng(seed).normal(size=(n//2,6))[:,[0,4,5]]
        expected = []
        for cutoff in floors:
            width = hbar*1e20/(atomic_mass*m*2*np.pi*1e12*np.r_[cutoff,frequencies[1:]])
            expected.append(np.mean(rng**2,axis=0)*width)
        return {"variance_a2":expected,"signed_frequencies":np.tile(frequencies,(2,1)),
                "converged":[False,False]}
    from canvas.core.builder import StructureBuilder
    from canvas.phonon.force_constants import StrictForceConstants
    from canvas.sscha.engine import SSCHAEngine

    primitive = _same_mass_dimer()
    sc,indices,shifts = StructureBuilder.make_supercell(primitive,[1,1,1])
    fc = StrictForceConstants(primitive,sc,np.eye(3,dtype=int),indices,shifts,k)
    potential = HarmonicPath(primitive.cartesian_coords,k)
    var,freq,finished = [],[],[]
    try:
        for i,cutoff in enumerate(floors):
            result = SSCHAEngine(primitive,potential,{
                "supercell_matrix":[1,1,1],"auto_relax":False,"temperature_k":0.,
                "cutoff_freq_thz":cutoff,"seed":seed,"num_samples":n,"max_iters":1,
                "extract_fc3":False,"calculate_scattering":False,"output_prefix":f"floor-{i}",
            },fc2_0k_data=fc).run()
            displacements = np.asarray(potential.displacements[-n:])
            var.append(np.mean((displacements[:,1]-displacements[:,0])**2,axis=0))
            freq.append(result.freqs_sscha_thz[[0,4,5]])
            finished.append(result.converged)
        return {"variance_a2":var,"signed_frequencies":freq,"converged":finished}
    finally:
        _metric(directory,potential)


CASES=[
    (f"schema_{scope}_tdep_md_controls","PhononEngine.extract_ifc; TDEPEngine.run MD",
     "prescribed harmonic force constants and exact trajectory sampling schedule","analytic+ASE serialization",
     "short actual NVT dynamics, physical times, skipped frames and fitted IFC2","fs; eV/Å²",
     5e-9,1e-9,partial(tdep_md_controls,scope=scope))
    for scope in ("phonon","unfolding")
]+[
    (f"schema_{scope}_tdep_quantum","PhononEngine.extract_ifc; TDEPEngine quantum sampling",
     "dimer quantum variance and fixed normal probe amplitudes","analytic",
     "0 K classical short circuit, quantum exact squared displacements and expected IFC2","Å²; eV/Å²",
     1e-10,2e-8,partial(tdep_quantum_probe,scope=scope))
    for scope in ("phonon","unfolding")
]+[
    ("schema_qha_clamped_relax","QHAEngine._relax_internal_coordinates",
     "quadratic dimer exact clamped-cell minimum","analytic",
     "relaxed vs unrelaxed energy, converged internal geometry and invariant cell",
     "eV; Å; Å³",5e-6,1e-8,qha_clamped_relax),
    ("schema_sscha_trial_floor","SSCHAEngine.run quantum trial",
     "folded harmonic variance with independent floor for one imaginary mode","analytic",
     "variance scaling, physically unchanged signed eigenfrequencies and lack of stability",
     "Å²; THz",1e-9,2e-8,sscha_trial_floor),
]

CASE_OPTIONS={
    **{f"schema_{scope}_tdep_md_controls": ((scope,"tdep_mode","md"),)+_options(
        scope,"tdep_md_steps","tdep_stride","tdep_timestep_fs","tdep_equilibration_steps")
       for scope in ("phonon","unfolding")},
    **{f"schema_{scope}_tdep_quantum": ((scope,"tdep_sampling_method","canonical"),)+_options(
        scope,"tdep_quantum_sampling") for scope in ("phonon","unfolding")},
    "schema_qha_clamped_relax":_options("qha","relax_atoms","force_tol"),
    "schema_sscha_trial_floor":_options("sscha","cutoff_freq_thz"),
}


def unfolding_longitudinal_split(provider,directory):
    """The same polar IFC must retain directional long-range Γ corrections when unfolded."""
    from ase_schema_lattice_cases import nac_direction

    if provider == "ase":
        target = nac_direction(provider,directory)
        return {"compact":target,"periodic":target}

    from canvas.core.structure import Structure
    from canvas.phonon.engine import PhononEngine
    from canvas.unfolding.engine import PhononUnfoldingEngine
    from canvas.unfolding.schema import phonon_extraction_params

    lattice = 4.5*np.eye(3)
    basis = [[0,0,0],[.5,.5,.5]]
    species = ["Na","Cl"]
    masses = [22.99,35.45]
    spring = np.array([2.,2.7,3.3])
    epsilon = np.diag([2.,3.,4.])
    charge = np.diag([.7,1.1,1.8])
    born = directory/"directional-born.txt"
    with born.open("w") as f:
        f.write("14.4\n")
        np.savetxt(f,[epsilon.ravel(),charge.ravel(),-charge.ravel()])
    primitive = Structure(lattice,species,basis,backend="native")
    files = _write_full_ifc(directory,lattice,[1,1,1],
                            lambda a,b,r: np.diag(spring*(1 if a==b else -1)),
                            species=species,basis=basis)
    files["ifc_supercell"] = files.pop("supercell_matrix")
    params = {**files,"asr_type":"none","atomic_masses":masses,"auto_kpath":False,
              "nac_born_file":str(born),"calculate_dos":False}
    fc = PhononEngine(primitive,ZeroForce(),phonon_extraction_params(params)).extract_ifc()
    outputs = {}
    for label,reference in (("compact",None),("periodic",primitive)):
        rows = []
        for direction in ([1,0,0],[0,0,1],[0,0,0]):
            engine = PhononUnfoldingEngine(fc,{**params,"nac_direction":direction},reference_primitive=reference)
            frequencies,_ = engine.solver.solve(np.zeros(3))
            rows.append(frequencies)
        for overrides in (
            {"nac_born_file": "none"},
            {"nac_born_file": " NuLl "},
            {"nac_direction": "none"},
        ):
            engine = PhononUnfoldingEngine(
                fc, {**params, **overrides}, reference_primitive=reference,
            )
            frequencies, _ = engine.solver.solve(np.zeros(3))
            np.testing.assert_allclose(frequencies, rows[-1], rtol=0, atol=1e-10)
        for direction in ("1, 0, 0", np.array([1, 0, 0])):
            engine = PhononUnfoldingEngine(
                fc, {**params, "nac_direction": direction},
                reference_primitive=reference,
            )
            frequencies, _ = engine.solver.solve(np.zeros(3))
            np.testing.assert_allclose(frequencies, rows[0], rtol=0, atol=1e-10)
        outputs[label] = rows
    return outputs


CASES.append((
    "schema_unfolding_nac_direction","PhononUnfoldingEngine and periodic modal diagonalization",
    "independent screened dipole matrix","analytic",
    "Gamma longitudinal–transverse splitting for two polarization directions and zero correction",
    "THz",2e-6,2e-6,unfolding_longitudinal_split,
))
CASE_OPTIONS["schema_unfolding_nac_direction"] = _options("unfolding","nac_born_file","nac_direction")


def unfolding_displaced_site(provider,directory):
    """A displaced site can stay on its host orbit or become an auxiliary orbit."""
    diagonal = np.array([2.,2.5,3.])
    spectra = THZ*np.sqrt(np.r_[diagonal-1,diagonal+1]/26.981538)
    close = np.array([[1,1,1,0,0,0],[0,0,0,1,1,1]])
    far = np.full((2,6),.5)
    if provider == "ase":
        return {"host":{"weights":close,"partial":np.tile(.5*close,(2,1,1)),
                        "discrete":[spectra[:3],spectra[3:]],"vacant":0,"interstitials":0},
                "auxiliary":{"weights":far,"partial":np.tile(.5*far,(2,1,1)),
                             "discrete":[[None]*3,[None]*3],"vacant":1,"interstitials":1}}

    from canvas.core.builder import StructureBuilder
    from canvas.core.structure import Structure
    from canvas.phonon.force_constants import StrictForceConstants
    from canvas.unfolding.engine import PhononUnfoldingEngine

    lattice = np.diag([3.2,9.,11.])
    host = Structure(lattice,["Al"],[[0.,0,0]],backend="native",pbc=(True,False,False))
    replicas = [2,1,1]
    sc, ids, shifts = StructureBuilder.make_supercell(host,replicas)
    xyz = sc.cartesian_coords.copy()
    xyz[np.argmax(xyz[:,0]),0] += .32
    sc.cartesian_coords = xyz
    hessian = np.block([[np.diag(diagonal),-np.eye(3)],[-np.eye(3),np.diag(diagonal)]])
    fc = StrictForceConstants(host,sc,np.diag(replicas),ids,shifts,hessian.reshape(2,3,2,3))
    outputs={}
    for mode,tolerance in (("host",.5),("auxiliary",.1)):
        engine = PhononUnfoldingEngine(fc,params={
            "defect_tol":tolerance,"weight_tol":.71,"select_x_range":"-0.1,0.1",
            "asr_type":"none","verify":False,"calculate_dos":False,"output_prefix":mode,
        })
        result = engine.run(path_definition=[("G",np.zeros(3),"X",np.array([.5,0,0]),2)])
        discrete = [[float(f) if np.isfinite(f) else None for f in row] for row in result.discrete_bands]
        outputs[mode]={"weights":result.weights,"partial":result.partial_weights,"discrete":discrete,
                       "vacant":len(engine.mapper.vacancy_sites),"interstitials":len(engine.mapper.interstitial_indices)}
    return outputs


CASES.append((
    "schema_unfolding_displaced_site","PhononUnfoldingEngine and virtual-orbit projector",
    "two-site symmetric/antisymmetric modes and explicit Bloch phase interference","analytic",
    "displaced-site assignment, auxiliary weights, spatial channels and discrete-band threshold",
    "THz; dimensionless",1e-8,3e-7,unfolding_displaced_site,
))
CASE_OPTIONS["schema_unfolding_displaced_site"] = _options("unfolding","defect_tol","weight_tol","select_x_range")
