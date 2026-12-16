"""MD and MC runtime behavior of selected schema options."""

from functools import partial
import json
from pathlib import Path

import numpy as np

from ase_physics_cases import _calculator, _structure
from ase_zero_analysis_cases import _geometry, _random_walk, _structure_frames, _transport, _velocity


def _selected_analyses(directory, coords, species, cell, options, dt_fs, velocities=None, enabled=None):
    from canvas.md.analysis import export_selected_analyses
    from canvas.md.result import MDResult
    from canvas.md.schema import resolve_md_params

    times = np.arange(len(coords))*dt_fs
    zeros = np.zeros(len(coords))
    cells = np.repeat(cell[None],len(coords),axis=0)
    result = MDResult("nve", times, zeros, zeros.copy(), zeros.copy(), zeros.copy(),
                      np.full(len(coords),abs(np.linalg.det(cell))), zeros.copy(),
                      coords, cells, species, trajectory_velocities=velocities, trajectory_times_fs=times)
    options_path = directory/"analysis_options.json"
    options_path.write_text(json.dumps(options), encoding="utf-8")
    chosen = tuple(options) if enabled is None else enabled
    destination = directory/"selected"
    params = resolve_md_params({
        "output_prefix": str(directory/"checks"),
        "analysis_options_file": str(options_path),
        "analysis_output_dir": str(destination),
        **{"calculate_"+key: True for key in chosen},
    })
    files = export_selected_analyses(result, params)
    assert set(files) == set(chosen)
    assert sorted(path.name for path in destination.glob("*.json")) == sorted(
        f"checks_{name}.json" for name in chosen
    )
    output = {}
    for name, path in files.items():
        payload = json.loads(destination.joinpath(f"checks_{name}.json").read_text())
        assert destination.joinpath(f"checks_{name}.json").as_posix() == path
        assert payload["property"] == name
        output[name] = payload["result"]
    return output


GEOMETRY_OPTIONS = {
    "rdf": {"center_selection": "Na", "neighbor_selection": "Cl", "r_max": 3., "n_bins": 12, "stride": 1},
    "coordination_number": {"center_selection": "Na", "neighbor_selection": "Cl", "r_max": 3., "stride": 1},
    "angle_distribution": {"center_selection": "Na", "neighbor_selection": "Cl", "r_cut": 3., "n_bins": 12, "stride": 1},
    "time_resolved_rdf": {"center_selection": "Na", "neighbor_selection": "Cl", "r_max": 3., "n_bins": 12, "block_frames": 2},
    "rdf_2d": {"center_selection": "Na", "neighbor_selection": "Cl", "r_max": 3., "n_bins": 12, "block_frames": 2},
    "dynamic_coordination": {"center_selection": "Na", "neighbor_selection": "Cl", "cutoff": 2.},
    "bond_histogram": {"group_a": "Cl", "group_b": "Na", "cutoff": 3., "bin_width": .4},
    "sro": {"center_selection": "Cl", "neighbor_selection": "Na", "cutoff": 2.8, "return_counts": True},
}

def geometry_dispatch(provider, directory):
    if provider == "canvas":
        xyz, cell, species = _structure_frames()
        return _selected_analyses(directory, xyz, species, cell,
                                  {**GEOMETRY_OPTIONS, "msd": {"selection": "Na"}}, 2., enabled=tuple(GEOMETRY_OPTIONS))
    from ase_additional_analysis_cases import _bond_histogram, _warren_cowley
    references = {
        "rdf": "rdf", "coordination_number": "coordination", "angle_distribution": "angle",
        "time_resolved_rdf": "block-rdf", "rdf_2d": "rdf-2d", "dynamic_coordination": "dynamic-coordination",
    }
    return {
        **{key: _geometry(provider, directory, kind) for key, kind in references.items()},
        "bond_histogram": _bond_histogram(provider, directory), "sro": _warren_cowley(provider, directory),
    }


WALK_OPTIONS = {
    "msd": {"selection": "Ar", "return_components": True},
    "diffusion_coefficient": {"selection": "Ar", "fit_range": [0, 1]},
    "van_hove": {"selection": "Ar", "lag_frame": 1, "r_max": 1., "n_bins": 10},
    "non_gaussian": {"selection": "Ar", "max_lag": 1},
    "msd_fit": {"selection": "Ar", "method": "manual", "last_points": 6},
    "diffusion_tensor": {"selection": "Ar", "fit_lags": [1,4], "block_frames": 6},
    "atomic_displacement": {"selection": "Ar"},
    "rmsd_rmsf": {"selection": "Ar"},
    "diffusion_decomposition": {"selection": "Ar", "max_lag": 5},
}

def transport_dispatch(provider, directory):
    xyz, increments, dt_fs = _random_walk()
    if provider == "canvas":
        out = _selected_analyses(directory, xyz, ["Ar"]*xyz.shape[1], 9*np.eye(3), WALK_OPTIONS, dt_fs)
        del out["diffusion_tensor"]["Ar"]["eigenvectors"]
        return out

    from ase_additional_analysis_cases import _msd_fit

    time_fs = np.arange(len(xyz))*dt_fs
    covariance = np.diag(increments**2)
    tensor = covariance*.05/dt_fs
    total_msd = np.arange(6)*np.sum(increments**2)
    return {
        "msd": _transport(provider, directory, "msd"),
        "diffusion_coefficient": [_transport(provider, directory, "diffusion")[0], 1.],
        "van_hove": _transport(provider, directory, "van-hove"),
        "non_gaussian": _transport(provider, directory, "non-gaussian"),
        "msd_fit": _msd_fit(provider, directory),
        "diffusion_tensor": {"Ar": {
            "time_fs": time_fs[:5], "covariance_a2": np.arange(5)[:,None,None]*covariance,
            "tensor_cm2_s": tensor, "mean_diffusion_cm2_s": np.trace(tensor)/3.,
            "eigenvalues_cm2_s": np.diag(tensor), "block_tensors_cm2_s": [tensor,tensor],
            "block_sd_cm2_s": np.zeros((3,3)),
        }},
        "atomic_displacement": {"time_fs": time_fs, "atom_ids": np.arange(1,65),
                                "displacement_a": xyz, "magnitude_a": np.linalg.norm(xyz,axis=2)},
        "rmsd_rmsf": {"time_fs": time_fs, "atom_ids": np.arange(1,65),
                     "rmsd_a": np.sqrt(np.arange(len(xyz))*np.sum(increments**2)),
                     "rmsf_a": np.sqrt(((xyz-xyz.mean(axis=0))**2).sum(axis=2).mean(axis=0))},
        "diffusion_decomposition": (time_fs[:6]/1000, total_msd, -total_msd, np.zeros(6)),
    }


def _md_history(positions, velocities, energy, times, records):
    return {"time_fs": times, "trajectory_time_fs": times[records],
            "positions": np.asarray(positions)[records], "velocities": np.asarray(velocities)[records],
            "potential_energy_ev": energy}


def md_engine_controls(provider, directory):
    cell = np.diag([12., 13., 14.])
    xyz = np.array([[3.1,4.,5.], [6.9,4.2,5.1], [5.,7.2,5.8], [4.7,5.8,8.]])
    dt, warm, total, interval = 3., 2, 5, 2
    target, seed = 330., 73
    calculator = _calculator(provider)
    atoms = _structure(provider, cell, xyz @ np.linalg.inv(cell), (False,)*3)
    frames = np.arange(0,total+1,interval)
    if provider == "canvas":
        from contextlib import redirect_stdout
        from canvas.md.engine import MDEngine

        params = {
            "ensemble_type": "nve", "temperature_k": target, "random_seed": seed,
            "timestep_fs": dt, "total_steps": total, "equil_steps": warm,
            "traj_interval": interval, "print_interval": 3, "exact_initial_temperature": True,
            "fix_com": True, "zero_angular_momentum": True, "auto_plot": True, "plot_summary": True,
            "output_prefix": str(directory/"history"),
        }
        with (directory/"md_stdout.txt").open("w") as log, redirect_stdout(log):
            result = MDEngine(atoms, calculator, params).run()
        progress = [int(row.split("|")[1]) for row in (directory/"md_stdout.txt").read_text().splitlines()
                    if row.startswith("|") and row.split("|")[1].strip().isdigit()]
        assert progress == [3, 6]
        manifest = json.loads((directory/"history_plots.json").read_text())
        assert (directory/"history_temperature.pdf").read_bytes().startswith(b"%PDF")
        thermo = [path for name,path in manifest["saved"].items() if name.startswith("thermo_")]
        assert thermo and all(Path(path).read_bytes().startswith(b"%PDF") for path in thermo)
        (directory/"metrics.json").write_text(json.dumps(calculator.audit)+ "\n")
        assert result.trajectory_times_fs.tolist() == [6.,12.,18.]
        assert (directory/"history_summary.txt").is_file() and (directory/"history_trajectory.extxyz").is_file()
        report = _md_history(result.trajectory_coords, result.trajectory_velocities, result.potential_energies,
                             result.time_points_fs, np.arange(len(frames)))
        report["trajectory_time_fs"] = result.trajectory_times_fs
        return report

    from ase import units
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary, ZeroRotation
    from ase.md.verlet import VelocityVerlet

    atoms.calc = calculator
    # Match the effective mass in eV·fs²/Å² across the two unit systems.
    atoms.set_masses(atoms.get_masses() * (103.64269197 * units.fs**2))
    kbt = 8.617333262e-5*target
    MaxwellBoltzmannDistribution(atoms, temperature_K=kbt/units.kB, rng=np.random.default_rng(seed))
    Stationary(atoms, preserve_temperature=False)
    ZeroRotation(atoms, preserve_temperature=False)
    # CANVAS thermodynamic DOF removes the fixed three COM components.
    # Initial rotation is removed once, not maintained as a constraint.
    atoms.set_momenta(atoms.get_momenta()*np.sqrt(.5*9*kbt/atoms.get_kinetic_energy()))
    dynamics = VelocityVerlet(atoms, timestep=dt*units.fs)
    dynamics.run(warm)
    positions, velocities, energies = [], [], []
    for step in range(total+1):
        positions.append(atoms.get_positions())
        velocities.append(atoms.get_velocities()*units.fs)
        energies.append(atoms.get_potential_energy())
        if step < total:
            dynamics.run(1)
    (directory/"metrics.json").write_text(json.dumps(calculator.audit)+ "\n")
    return _md_history(positions, velocities, energies, (warm+np.arange(total+1))*dt, frames)


def _wc(elements, distances, cutoff):
    labels = np.asarray(elements)
    species = sorted(set(labels))
    rows = np.zeros((len(species),len(species)))
    adjacent = (distances > 1e-4) & (distances <= cutoff)
    for i, first in enumerate(species):
        contacts = adjacent[labels == first]
        if not contacts.any():
            continue
        for j, second in enumerate(species):
            rows[i,j] = 1 - contacts[:,labels == second].sum()/contacts.sum()/np.mean(labels == second)
    return (rows+rows.T)/2


def monte_carlo_swap(provider, directory, schedule, swap_mode):
    """Small fixed-lattice LJ alloy with nontrivial uphill and downhill moves."""
    seed, steps = 39, 9
    target = 300.
    initial = 500. if schedule != "isothermal" else target
    hybrid_ratio, cutoff, shell = .35, 3.85, 4.45
    record_interval, sro_interval, movie_interval = 2, 3, 4
    cell = np.diag([15.,16.,17.])
    xyz = np.array([[4.,4.,4.],[7.8,4.,4.],[4.,7.9,4.],[6.9,7.,4.]])
    symbols = ["Ar","Ne","Ar","Ne"]
    onsite_ev = np.array([.09, .0, .04, .013])
    calculator = _calculator(provider)
    atoms = _structure(provider, cell, xyz@np.linalg.inv(cell))
    mode = "canonical" if schedule == "isothermal" else "sa"

    def species_energy(elements):
        return float(onsite_ev[np.asarray(elements) == "Ne"].sum())

    if provider == "canvas":
        from ase.io import read
        from canvas.mc.engine import run_mc_workflow

        class Alloy:
            def compute(self, structure):
                energy, forces, stress = calculator.compute(structure, compute_forces=False, compute_stress=False)
                return energy+species_energy(structure.elements), forces, stress

        atoms.elements = symbols.copy()
        result = run_mc_workflow(atoms, Alloy(), {
            "mc_mode": mode, "cooling_schedule": schedule,
            "initial_temperature_k": initial, "temperature_k": target,
            "total_steps": steps, "swap_mode": swap_mode, "hybrid_ratio": hybrid_ratio,
            "neighbor_cutoff": cutoff, "shell_cutoff": shell, "sample_interval": record_interval,
            "sro_interval": sro_interval, "print_interval": 4, "traj_interval": movie_interval,
            "random_seed": seed, "output_prefix": str(directory/"alloy"),
        })
        movie = read(directory/"alloy_movie.extxyz", index=":")
        rows = np.loadtxt(directory/"alloy_trajectory.dat", usecols=(0,1,2))
        np.testing.assert_allclose(rows[:,0], result.steps)
        np.testing.assert_allclose(rows[:,2], result.energies, atol=5e-9, rtol=0)
        assert (directory/"alloy_summary.txt").is_file() and (directory/"alloy_lowest.vasp").is_file()
        (directory/"metrics.json").write_text(json.dumps(calculator.audit)+ "\n")
        return {
            "steps": result.steps, "temperature": result.temperatures,
            "energy": result.energies, "acceptance": result.acceptance_rates,
            "sro_steps": result.sro_steps, "sro": result.sro_matrices,
            "movie_steps": [frame.info["Step"] for frame in movie],
            "movie_species": [frame.get_chemical_symbols() for frame in movie],
            "lowest": result.lowest_energy, "lowest_species": result.lowest_structure.elements,
        }

    from scipy.constants import Boltzmann, elementary_charge

    atoms.set_chemical_symbols(symbols)
    atoms.calc = calculator
    baseline = atoms.get_potential_energy()
    neighbors = np.triu(atoms.get_all_distances(mic=True) <= cutoff, k=1)
    distances = atoms.get_all_distances(mic=True)
    pairs = np.argwhere(neighbors)
    temperatures = (np.linspace(initial,target,steps+1) if schedule == "linear" else
                    np.geomspace(initial,target,steps+1))
    accepted = 0
    rng = np.random.default_rng(seed)
    state = np.asarray(symbols)
    energy = baseline+species_energy(state)
    low, low_state = energy, state.copy()
    records = {"steps":[0], "temperature":[temperatures[0]], "energy":[energy], "acceptance":[1.],
               "sro_steps":[0], "sro":[_wc(state,distances,shell)],
               "movie_steps":[0], "movie_species":[state.tolist()]}
    for step in range(1,steps+1):
        global_move = swap_mode == "random" or (swap_mode == "hybrid" and rng.random() < hybrid_ratio)
        first, second = rng.choice(len(state),2,replace=False) if global_move else pairs[rng.integers(len(pairs))]
        trial = state.copy()
        trial[[first,second]] = trial[[second,first]]
        difference = species_energy(trial)-species_energy(state)
        if difference <= 0. or rng.random() < np.exp(-elementary_charge*difference/(Boltzmann*temperatures[step])):
            accepted += 1
            state = trial
            energy = baseline+species_energy(state)
        if energy < low:
            low,low_state = energy,state.copy()
        if step % record_interval == 0 or step == steps:
            records["steps"].append(step)
            records["temperature"].append(temperatures[step])
            records["energy"].append(energy)
            records["acceptance"].append(accepted/step)
        if step % sro_interval == 0 or step == steps:
            records["sro_steps"].append(step)
            records["sro"].append(_wc(state,distances,shell))
        if step % movie_interval == 0 or step == steps:
            records["movie_steps"].append(step)
            records["movie_species"].append(state.tolist())
    (directory/"metrics.json").write_text(json.dumps(calculator.audit)+ "\n")
    return {**records, "lowest":low, "lowest_species":low_state.tolist()}


CASES = [
    ("schema_md_geometry_dispatch", "export_selected_analyses; TrajectoryAnalyzer physical geometry",
     "ASE minimum-image geometry and independent shell/bin counts", "ASE+analytic",
     "selected analysis JSON contents, options and exact file routing", "Å; dimensionless; degree",
     1e-10, 1e-10, geometry_dispatch),
    ("schema_md_transport_dispatch", "export_selected_analyses; TrajectoryAnalyzer transport",
     "ASE DiffusionCoefficient and covariance of orthogonal steps", "ASE+analytic",
     "exported displacement, MSD, van Hove, diffusion, anisotropy and RMSD/RMSF",
     "fs; ps; Å; Å²; cm²/s", 1e-11, 1e-10, transport_dispatch),
    ("schema_md_nve_controls", "MDEngine.run",
     "ase.md.VelocityVerlet and matched Maxwell-Boltzmann initialization", "direct",
     "equilibration, production times, saved frames with initialized velocities and LJ energy",
     "fs; Å; Å/fs; eV", 1e-8, 5e-8, md_engine_controls),
] + [
    (f"schema_mc_{schedule}_{proposal}", "run_mc_workflow; MCEngine.run",
     "ASE LJ reference energy, distance graph and explicit Metropolis update", "ASE+analytic",
     "schedule, move acceptance, energy, order parameters and saved frames",
     "K; eV; dimensionless", 1e-10, 1e-9, partial(monte_carlo_swap, schedule=schedule, swap_mode=proposal))
    for schedule, proposal in (("exponential","neighbor"),("linear","hybrid"),("isothermal","random"))
]


def _md_switches(options):
    return tuple(("md","calculate_"+name,"parameter") for name in options)


CASE_OPTIONS = {
    "schema_md_geometry_dispatch": _md_switches(GEOMETRY_OPTIONS) + (
        ("md","analysis_options_file","parameter"), ("md","analysis_output_dir","parameter")
    ),
    "schema_md_transport_dispatch": _md_switches(WALK_OPTIONS),
    "schema_md_nve_controls": tuple(("md",key,"parameter") for key in (
        "total_steps","timestep_fs","equil_steps","temperature_k","random_seed",
        "fix_com","zero_angular_momentum","exact_initial_temperature","traj_interval","output_prefix",
        "print_interval","auto_plot","plot_summary"
    )) + (("md","ensemble_type","nve"),),
}
for schedule, proposal in (("exponential","neighbor"),("linear","hybrid"),("isothermal","random")):
    options = [
        ("mc","cooling_schedule",schedule), ("mc","swap_mode",proposal),
        ("mc","mc_mode","canonical" if schedule == "isothermal" else "sa"),
        *[("mc",key,"parameter") for key in (
            "initial_temperature_k","temperature_k","total_steps","sample_interval","sro_interval",
            "traj_interval","random_seed","output_prefix","shell_cutoff"
        )],
    ]
    if proposal != "random":
        options.append(("mc","neighbor_cutoff","parameter"))
    if proposal == "hybrid":
        options.append(("mc","hybrid_ratio","parameter"))
    CASE_OPTIONS[f"schema_mc_{schedule}_{proposal}"] = tuple(options)


SPECTRUM_OPTIONS = {
    "vdos": {"max_freq_thz": 140.},
    "vacf": {},
    "velocity_spectrum": {"source": "saved", "max_lag": 14, "quantity": "vacf"},
    "isf": {"selection": "Ar", "q_vectors": [[.32, -.14, .25]], "max_lag": 4},
    "dsf": {"selection": "Ar", "q_vectors": [[.32, -.14, .25]], "max_lag": 4, "window": "none"},
    "four_point_susceptibility": {"selection": "Ar", "overlap_cutoff": .75, "max_lag": 3},
}


def spectrum_dispatch(provider, directory):
    n, dt = 128, 4.
    phase = 2*np.pi*9*np.arange(n)/n
    coords = np.arange(n)[:,None,None] * np.array([[.20,.05,-.07],[-.22,.09,.13]])
    cell = 9*np.eye(3)
    velocities = np.zeros((n,2,3))
    velocities[:,0,0], velocities[:,1,1] = .02*np.cos(phase), .02*np.sin(phase)
    if provider == "canvas":
        out = _selected_analyses(directory, coords, ["Ar"]*2, cell, SPECTRUM_OPTIONS, dt, velocities)
        freq, power = np.array(out["vdos"])
        out["vdos"] = [freq[np.argmax(power)], np.trapz(power,freq)]
        return out

    vacf_time, normalized = _velocity(provider, directory, "vacf")
    lags = np.arange(5)
    delta = coords[1]-coords[0]
    qdot = delta@np.array([.32,-.14,.25])
    corr = np.exp(1j*lags[:,None]*qdot).mean(axis=1)
    frequency = np.arange(-4,5)/(9*dt/1000)
    explicit_dft = 1.+2*np.real(np.exp(-2j*np.pi*np.outer(frequency,lags[1:]*dt/1000))@corr[1:])
    q = (np.linalg.norm(lags[:4,None,None]*delta, axis=2)<.75).mean(axis=1)
    return {
        "vdos": _velocity(provider, directory, "vdos"), "vacf": (vacf_time, normalized),
        "velocity_spectrum": {"time_fs": dt*np.arange(15), "vacf_a2_ps2": 200*normalized[:15],
                              "normalized_vacf": normalized[:15], "velocity_source": "saved"},
        "isf": (lags, [[{"real": z.real, "imag": z.imag}] for z in corr]),
        "dsf": (frequency, explicit_dft[:,None]*dt/1000),
        "four_point_susceptibility": (lags[:4]*dt/1000, q, np.zeros(4)),
    }


CASES.append((
    "schema_md_spectrum_dispatch", "export_selected_analyses; TrajectoryAnalyzer velocity and scattering spectra",
    "periodic quadrature VACF, sine peak, overlap counts and explicit DFT", "analytic",
    "exported VACF, VDOS, complex ISF, DSF and four-point susceptibility", "THz; Å²/ps²; ps",
    1e-9, 1e-10, spectrum_dispatch,
))
CASE_OPTIONS["schema_md_spectrum_dispatch"] = _md_switches(SPECTRUM_OPTIONS)


def kinetic_exchange(provider, directory, mechanism):
    cell = 12*np.eye(3)
    xyz = np.array([[.42,4.,5.],[9.34,4.,5.]])
    symbols = ["Ar","Vac" if mechanism == "vacancy" else "Ne"]
    cutoff, temperature = 3.5, 575.
    seed, steps = 8, 3
    frequency, bare_barrier, alpha = 2.4e12, .31, .27
    field = .067
    calculator = _calculator(provider)
    if provider == "canvas":
        from canvas.mc.engine import run_mc_workflow

        atoms = _structure(provider, cell, xyz/12)
        atoms.elements = symbols
        class TiltedSites:
            def compute(self, structure):
                e, f, s = calculator.compute(structure, compute_forces=False, compute_stress=False)
                species = np.asarray(structure.elements)
                x = structure.cartesian_coords[:,0]
                return e+float(field*np.count_nonzero((species=="Ar") & (x>5.))), f, s

        param = {
            "output_prefix": str(directory/"kinetics"), "mc_mode": "kmc", "kmc_mode": mechanism,
            "total_steps": steps, "temperature_k": temperature, "random_seed": seed,
            "neighbor_cutoff": cutoff, "sample_interval": 1, "print_interval": 1,
            "attempt_frequency": frequency, "base_barrier": bare_barrier, "bep_alpha": alpha,
        }
        if mechanism == "vacancy":
            param["max_time_s"] = 1.
        result = run_mc_workflow(atoms, TiltedSites(), param)
        values = np.loadtxt(directory/"kinetics_trajectory.dat", usecols=(0,1,2,3,4))
        np.testing.assert_array_equal(result.steps[1:], values[:,0])
        (directory/"metrics.json").write_text(json.dumps(calculator.audit)+"\n")
        return {"steps": result.steps, "energy": result.energies, "time_ps": values[:,1]*1e12,
                "rate_per_s": values[:,3], "msd_a2": values[:,4],
                "species": result.final_structure.elements, "terminal_time_ps": result.extra_metadata["physical_time_s"]*1e12}

    from ase import Atoms
    from scipy.constants import Boltzmann, elementary_charge

    real_count = 1 if mechanism == "vacancy" else 2
    atoms = Atoms("Ar" if real_count == 1 else "ArNe", positions=xyz[:real_count],
                  cell=cell, pbc=True, calculator=calculator)
    baseline = atoms.get_potential_energy()
    pair = Atoms("ArNe", positions=xyz, cell=cell, pbc=True)
    hop = pair.get_distance(0,1,mic=True)
    # Only one event is possible. The forward transition state is at
    # E_left + bare_barrier + alpha * delta, and the reverse has the same saddle.
    energies = baseline + np.array([0.,field,0.,field])
    barrier = bare_barrier + alpha*field - np.array([0.,field,0.])
    rates = frequency*np.exp(-barrier*elementary_charge/(Boltzmann*temperature))
    uniform = np.random.default_rng(seed).random(2*steps)[::2]
    time = np.cumsum(-np.log(uniform)/rates)
    (directory/"metrics.json").write_text(json.dumps(calculator.audit)+"\n")
    return {"steps": np.arange(steps+1), "energy": energies, "time_ps": time*1e12,
            "rate_per_s": rates, "msd_a2": np.array([hop**2,0.,hop**2]),
            "species": symbols[::-1], "terminal_time_ps": time[-1]*1e12}


for mechanism in ("exchange","vacancy"):
    case = f"schema_mc_kinetic_{mechanism}"
    CASES.append((
        case, "run_mc_workflow; KMCEngine.run", "ASE minimum image and explicit one-channel Gillespie model",
        "ASE+analytic", "single-event rates, continuous-time waiting, occupancy and unwrapped tracer MSD",
        "eV; ps; s⁻¹; Å²", 2e-8, 1e-8, partial(kinetic_exchange, mechanism=mechanism),
    ))
    CASE_OPTIONS[case] = (("mc","mc_mode","kmc"),("mc","kmc_mode",mechanism)) + tuple(
        ("mc",key,"parameter") for key in ("attempt_frequency","base_barrier","bep_alpha","neighbor_cutoff")
    )


def local_profile_dispatch(provider, directory):
    from ase_additional_analysis_cases import _sdf, _layer_profile, _quality

    if provider == "ase":
        return {"sdf": _sdf(provider, directory), "layer_profile": _layer_profile(provider, directory),
                "trajectory_quality": _quality(provider, directory)}
    grid_cell = np.diag([5.,6.,7.])
    scaled = np.array([[[.126,.833,.351],[.714,.207,.662]], [[1.126,-.167,.351],[.012,.358,.48]]])
    grid_folder = directory/"grid"
    grid_folder.mkdir()
    grid = _selected_analyses(grid_folder, scaled@grid_cell, ["Si","Al"], grid_cell, {"sdf":{"grid_spacing":.49}}, 2.)
    cell = np.diag([5.,6.,8.])
    z = np.array([[1.1,2.5,5.1],[1.8,3.2,5.7],[9.1,4.6,7.9],[2.2,-1.7,6.1],[7.1,7.4,7.8]])
    positions = np.zeros((*z.shape,3))
    positions[:,:,2] = z
    layers_folder = directory/"layers"
    layers_folder.mkdir()
    layers = _selected_analyses(layers_folder, positions, ["Cu","Si","Cu"], cell,
                               {"layer_profile":{"axis":"c","bins":4,"block_frames":2}}, 2.)
    oszicar = directory/"OSZICAR"
    oszicar.write_text("".join(
        f" {i} T= {300+2*i} E= {-5+.003*i:.8f} F= {-5.12+.002*i:.8f} E0= -5\n" for i in range(1,8)
    ))
    quality_folder = directory/"quality"
    quality_folder.mkdir()
    quality = _selected_analyses(quality_folder, np.zeros((7,1,3)), ["Si"], cell,
                                {"trajectory_quality":{"filename":str(oszicar),"block_frames":3}}, 2.)
    return {**grid, **layers, **quality}


def ion_hopping_dispatch(provider, directory):
    from ase_additional_analysis_cases import _ion_hopping

    names = ("ion_hopping","site_occupancy","migration_network")
    if provider == "ase":
        expected = _ion_hopping(provider, directory)["hops"]
        return dict.fromkeys(names, expected)
    states = np.array([0,0,1,0,0,1,1,1,2,2,2])
    sites = np.array([[.08,.1,.2],[.45,.1,.2],[.92,.1,.2]])
    cell = np.diag([10.,9.,11.])
    xyz = (sites[states] @ cell)[:,None,:]
    xyz[-2:,0,0] -= cell[0,0]
    options = {"selection":"Li","site_fractional":sites.tolist(),"max_site_distance":.6,
               "min_dwell_frames":2,"dwell_mode":"causal"}
    return _selected_analyses(directory, xyz, ["Li"], cell, dict.fromkeys(names,options), 50.)


CASES.extend([
    ("schema_md_profiles_dispatch", "MDResult.calculate_trajectory_quality; exported spatial and layer profiles",
     "ASE wrapping, known geometric occupation and exact synthetic OSZICAR histories", "ASE+analytic",
     "selected volumetric, mass/number-density and time-block diagnostics", "Å; g/cm³; fs; eV; K",
     1e-10, 1e-9, local_profile_dispatch),
    ("schema_md_hopping_dispatch", "export_selected_analyses; trajectory hopping/occupancy/network APIs",
     "explicit periodic site states and causal dwell filtering", "analytic",
     "event times, assignments, transition matrix, normalized rates and occupations", "fs; ps⁻¹; dimensionless",
     1e-12, 1e-10, ion_hopping_dispatch),
])
CASE_OPTIONS["schema_md_profiles_dispatch"] = _md_switches(("sdf","layer_profile","trajectory_quality"))
CASE_OPTIONS["schema_md_hopping_dispatch"] = _md_switches(("ion_hopping","site_occupancy","migration_network"))
