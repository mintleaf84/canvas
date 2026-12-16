"""Additional force-free references for the MD analysis APIs."""

from functools import partial
from math import factorial

import numpy as np

from ase_zero_analysis_cases import _random_walk, _structure_frames


def _analysis(coords, cell, species, dt=2., velocities=None, **kwargs):
    from canvas.md.analysis import TrajectoryAnalyzer

    return TrajectoryAnalyzer(coords, species, cell, timestep_fs=dt, velocities=velocities, **kwargs)


def _thermo(provider, directory, ensemble):
    from scipy.constants import Avogadro, Boltzmann, elementary_charge

    t0, pressure, natoms = 317., 3.25, 4
    temperature = np.array([310., 318., 346., 334.])
    energy = -14.7 + np.array([-.08, -.04, .04, .08])
    volume = 385.+np.array([-9., -3., 3., 9.])
    instantaneous_pressure = np.array([2., 7., -3., 0.])
    if ensemble == "nvt":
        volume[:] = volume.mean()
    if provider == "canvas":
        from canvas.md.result import MDResult

        cells = np.cbrt(volume)[:, None, None]*np.eye(3)[None]
        result = MDResult(
            ensemble, 5.*np.arange(len(volume)), energy-1, np.ones(4),
            temperature, instantaneous_pressure, volume, energy,
            np.zeros((4, natoms, 3)), cells, ["Si"]*natoms,
            target_temperature_k=t0, target_pressure_gpa=pressure,
        )
        return result.extract_thermodynamic_properties()

    expected = {"mean_temperature_k": 327., "mean_volume_ang3": 385.}
    if ensemble == "nvt":
        var_energy_j = ((.08*elementary_charge)**2 + (.04*elementary_charge)**2)/2
        expected["cv_molar_j_mol_k"] = Avogadro*var_energy_j/(natoms*Boltzmann*t0**2)
    elif ensemble == "npt":
        v_rms_m3 = np.array([9., 3.])*1e-30
        h_rms_j = np.array([.08,.04])*elementary_charge + pressure*1e9*v_rms_m3
        mean_volume_m3 = 385e-30
        expected.update(
            cp_molar_j_mol_k=Avogadro*np.dot(h_rms_j, h_rms_j)/(2*natoms*Boltzmann*t0**2),
            isothermal_compressibility_gpa_inv=1e9*np.dot(v_rms_m3, v_rms_m3)/(2*Boltzmann*t0*mean_volume_m3),
        )
        expected["thermal_expansion_alpha_p_1e-5_k_inv"] = 1e5*np.dot(v_rms_m3, h_rms_j)/(2*Boltzmann*t0**2*mean_volume_m3)
    return expected


def _diffusion_tensor(provider, directory):
    xyz, increments, dt = _random_walk()
    mixing = np.array([[1., .35, -.2], [.13, 1., .5], [-.5, .17, .8]])
    xyz = xyz @ mixing
    if provider == "canvas":
        result = _analysis(xyz, 9*np.eye(3), ["Ar"]*xyz.shape[1], dt).calculate_diffusion_tensor(
            fit_lags=(1, 4), block_frames=6
        )["Ar"]
        fields = ("time_fs", "covariance_a2", "tensor_cm2_s", "mean_diffusion_cm2_s",
                  "eigenvalues_cm2_s", "block_tensors_cm2_s", "block_sd_cm2_s")
        return {key: result[key] for key in fields}
    step_covariance = mixing.T @ np.diag(increments**2) @ mixing
    tensor = step_covariance*(.1/(2*dt))
    return {
        "time_fs": np.arange(5)*dt, "covariance_a2": np.arange(5)[:, None, None]*step_covariance,
        "tensor_cm2_s": tensor, "mean_diffusion_cm2_s": np.trace(tensor)/3,
        "eigenvalues_cm2_s": np.linalg.eigvalsh(tensor), "block_tensors_cm2_s": [tensor, tensor],
        "block_sd_cm2_s": np.zeros((3, 3)),
    }


def _msd_fit(provider, directory):
    xyz, increments, dt = _random_walk()
    if provider == "canvas":
        return _analysis(xyz, 9*np.eye(3), ["Ar"]*xyz.shape[1], dt).calculate_msd_fit(
            method="manual", last_points=6
        )
    slope = np.r_[increments**2, np.dot(increments, increments)]/dt
    lags = [len(xyz)-6, len(xyz)-1]
    return {
        "fit_lags": lags, "fit_times_fs": np.array(lags)*dt, "r2": 1.,
        "diffusion_cm2_s": slope*np.array([.1/2]*3+[.1/6]),
        "slopes_a2_fs": slope, "intercepts_a2": np.zeros(4),
    }


def _arrhenius(provider, directory):
    from scipy.constants import Boltzmann, elementary_charge

    t = np.array([350., 510., 700., 850., 1150.])
    weights = np.array([1., 3., 7., 2., 8.])
    energy, prefactor = .32, .035
    diffusion = prefactor*np.exp(-energy*elementary_charge/(Boltzmann*t))
    if provider == "canvas":
        return _analysis(np.zeros((2, 1, 3)), np.eye(3), ["Ar"]).calculate_arrhenius(t, diffusion, weights)
    return {"activation_energy_ev": energy, "prefactor_cm2_s": prefactor, "r_squared": 1.,
            "activation_energy_stderr_ev": 0., "fit_diffusion_cm2_s": diffusion,
            "temperature_k": t, "weighted": True}


def _ionic(provider, directory):
    from scipy.constants import Boltzmann, elementary_charge

    time_fs, temperature = 20., 330.
    cell = np.diag([8., 9., 10.])
    signal = np.cumsum([0., .11, .14, -.09, .08, .17, -.04, .14, .05])
    coords = np.zeros((len(signal), 2, 3))
    coords[:, 0, 0] = signal
    coords[:, 1, 0] = -2*signal
    coords[:, 1, 2] = 2.5
    if provider == "canvas":
        analysis = _analysis(coords, cell, ["Li", "F"], time_fs)
        options = {"max_lag": 4, "dim": 1, "axes": (0,), "fit_lags": (1, 4)}
        sigma = analysis.calculate_ionic_conductivity({"Li": 1., "F": -1.}, temperature, **options)
        haven = analysis.calculate_haven_ratio({"Li": 1., "F": -1.}, temperature, **options)
        decomp = analysis.calculate_diffusion_decomposition("all", max_lag=4)
        keys = ("time_ps", "self_weighted_msd_a2", "charge_msd_e2_a2", "sigma_ne_s_m",
                "sigma_charge_s_m", "haven_ratio_ne_over_charge")
        return {**{key: sigma[key] for key in keys}, "haven_alias": haven["haven_ratio_ne_over_charge"],
                "decomposition": decomp}

    per_ion = np.array([sum((signal[t+i]-signal[t])**2 for t in range(len(signal)-i))/(len(signal)-i)
                        for i in range(5)])
    time = np.arange(5)*time_fs
    ts = time[1:]*1e-15
    slope = np.dot(ts-ts.mean(), per_ion[1:])/np.dot(ts-ts.mean(), ts-ts.mean())
    one = elementary_charge**2*slope*1e-20/(2*np.prod(np.diag(cell))*1e-30*Boltzmann*temperature)
    return {"time_ps": time/1000, "self_weighted_msd_a2": 5*per_ion,
            "charge_msd_e2_a2": 9*per_ion, "sigma_ne_s_m": 5*one, "sigma_charge_s_m": 9*one,
            "haven_ratio_ne_over_charge": 5/9, "haven_alias": 5/9,
            "decomposition": (time/1000, 2.5*per_ion, -2*per_ion, .5*per_ion)}


def _velocity(provider, directory):
    n, dt, max_lag = 15, 5., 8
    times = np.arange(n)*dt
    phase = 2*np.pi*times/(7*dt)
    velocities = np.zeros((n, 2, 3))
    velocities[:,0,0], velocities[:,1,1] = .012*np.cos(phase), .012*np.sin(phase)
    base = np.array([[.04,-.012,.022],[.015,.032,.018]])
    coords = times[:,None,None]*base
    if provider == "canvas":
        md = _analysis(coords, 8*np.eye(3), ["Ar"]*2, dt, velocities)
        return {source: md.calculate_velocity_spectrum(source=source, max_lag=max_lag)
                for source in ("saved", "difference")}

    lag = np.arange(max_lag+1)
    def reference(vacf, source):
        # Evaluate the even correlation sums directly in real space.
        w = np.cos(np.pi*lag/(2*max_lag))**2
        weighted = vacf*w
        phase_matrix = np.cos(np.pi*np.outer(lag, lag)/max_lag)
        spectrum = dt*(weighted[0]+2*phase_matrix[:,1:-1]@weighted[1:-1])
        return {"time_fs": lag*dt, "vacf_a2_ps2": vacf, "normalized_vacf": vacf/vacf[0],
                "frequency_thz": 1000*lag/(2*max_lag*dt), "spectrum": spectrum, "velocity_source": source}
    saved = .5*(.012*1000)**2*np.cos(2*np.pi*lag/7)
    difference = np.full_like(lag, (base**2).sum()*1e6/2, dtype=float)
    return {"saved": reference(saved,"saved"), "difference": reference(difference,"difference")}


def _collective_spectrum(provider, directory):
    cell = np.array([[7.,0,0],[.5,7.,0],[.3,1.,9.]])
    q_frac = np.array([[1.,0,0],[0,1.,-1.]])
    fractional = np.array([[.1,.1,.1],[.24,.33,.54]]) + (
        np.arange(10)[:, None, None]*np.array([[.018,.026,.012],[.041,.015,.038]]))
    dt, max_lag = 4., 5
    if provider == "canvas":
        md = _analysis(fractional @ cell, cell, ["Si"]*2, dt)
        lag, values = md.calculate_isf("all", q_frac, max_lag, coherent=True, q_coordinate="reciprocal")
        result = {"lags": lag, "real": values.real, "imag": values.imag}
        for grid in ("native", "vaspkit"):
            result[grid] = md.calculate_dsf("all", q_frac, max_lag, coherent=True, q_coordinate="reciprocal",
                                            window="none", spectrum_grid=grid)
        return result

    rho = np.exp(2j*np.pi*(fractional @ q_frac.T)).sum(axis=1)
    correlation = np.array([np.mean(rho.conj()*rho,axis=0)/2]+[
        np.mean(rho[lag:]*rho[:-lag].conj(),axis=0)/2 for lag in range(1,max_lag+1)
    ])
    result = {"lags": np.arange(max_lag+1), "real": correlation.real, "imag": correlation.imag}
    ts = np.arange(1,max_lag+1)*dt/1000
    frequency = np.arange(-max_lag,max_lag+1)/(dt/1000*(2*max_lag+1))
    phase = np.exp(-2j*np.pi*np.outer(frequency,ts))
    result["native"] = (frequency, (correlation[0].real+2*np.real(phase @ correlation[1:]))*dt/1000)
    n_fft = 16
    frequency = np.arange(n_fft//2+1)/(dt/1000*n_fft)
    phase = np.exp(-2j*np.pi*np.outer(frequency,ts))
    result["vaspkit"] = (frequency, (correlation[0].real+2*np.real(phase @ correlation[1:]))*dt)
    return result


def _van_hove_series(provider, directory):
    xyz, cell, elements = _structure_frames()
    radius, bins, lag = 3.5, 14, 2
    if provider == "canvas":
        return _analysis(xyz, cell, elements).calculate_van_hove_series(
            "Cl", "Na", part="both", max_lag=lag, r_max=radius, n_bins=bins
        )

    from ase.geometry import find_mic

    edges = np.linspace(0., radius, bins+1)
    shells = 4*np.pi/3*np.diff(edges**3)
    self_values, distinct = [], []
    for separation in range(lag+1):
        count = len(xyz)-separation
        before, after = xyz[:count,1:3], xyz[separation:]
        displacement = np.linalg.norm(after[:,1:3]-before, axis=-1)
        _, cross = find_mic((after[:,0:1]-before).reshape(-1,3), cell, pbc=True)
        self_values.append(np.histogram(displacement, edges)[0]/(2*count*np.diff(edges)))
        distinct.append(np.histogram(cross, edges)[0]/(2*count*shells))
    return {"time_fs": 2*np.arange(lag+1), "radius_a": .5*(edges[1:]+edges[:-1]),
            "self_radial_probability_a_inv": self_values, "distinct_number_density_a3_inv": distinct}


def _chi4(provider, directory):
    xyz = np.zeros((5, 3, 3))
    xyz[:,:,0] = np.array([[0,0,0], [.3,0,1.2], [.4,1.5,1.6], [1.3,1.9,1.8], [1.29,2.7,2.]])
    threshold = .95
    if provider == "canvas":
        return _analysis(xyz, 8*np.eye(3), ["Ar"]*3).calculate_four_point_susceptibility(
            "all", overlap_cutoff=threshold, max_lag=3
        )
    overlaps = [[3,3,3,3,3], [2,2,3,3], [1,1,2], [0,1]]
    fraction = [np.mean(row)/3 for row in overlaps]
    chi = [np.var(row)/3 for row in overlaps]
    return .002*np.arange(4), fraction, chi


def _motion(provider, directory):
    angle = np.array([0., .28, -.67, .92])
    t = np.arange(len(angle))
    base = np.array([[1., .8, .5], [2.4,.6,.3], [1.2,2.1,.9], [.9,1.2,1.9]])
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[[a,-b,0],[b,a,0],[0,0,1]] for a,b in zip(c,s)])
    translation = t[:,None]*np.array([.32,-.17,.4])
    xyz = base[None] @ rotation + translation[:,None]
    if provider == "canvas":
        md = _analysis(xyz, 13*np.eye(3), ["Ar"]*4)
        return {"rotation_aligned": md.calculate_rmsd_rmsf(alignment="rotation"),
                "displacement": md.calculate_atomic_displacement()}
    displacement = xyz-base
    return {"rotation_aligned": {"time_fs": 2*t, "rmsd_a": np.zeros(4),
                                 "rmsf_a": np.zeros(4), "atom_ids": [1,2,3,4]},
            "displacement": {"time_fs": 2*t, "atom_ids": [1,2,3,4],
                             "displacement_a": displacement, "magnitude_a": np.linalg.norm(displacement,axis=2)}}


def _layer_profile(provider, directory):
    from scipy.constants import atomic_mass

    species = ["Cu", "Si", "Cu"]
    cell = np.diag([5., 6., 8.])
    z = np.array([[1.1, 2.5, 5.1], [1.8, 3.2, 5.7], [9.1, 4.6, 7.9], [2.2, -1.7, 6.1], [7.1, 7.4, 7.8]])
    xyz = np.zeros((*z.shape,3))
    xyz[:,:,2] = z
    if provider == "canvas":
        return _analysis(xyz, cell, species).calculate_layer_profile(axis="c", bins=4, block_frames=2)
    from ase.data import atomic_masses, atomic_numbers

    vol = 60.
    indices = np.array([[0,1,2],[0,1,2],[0,2,3],[1,3,3],[3,3,3]])
    masses = np.array([atomic_masses[atomic_numbers[symbol]] for symbol in species])
    counts = np.zeros((len(z), 3, 4), dtype=int)
    for frame, atoms in enumerate(indices):
        for atom, block in enumerate(atoms):
            counts[frame,atom,block] = 1
    total = counts.sum(axis=(0,1))
    groups = {}
    for label, ids in (("total",[0,1,2]),("Cu",[0,2]),("Si",[1])):
        selected = counts[:,ids]
        number = selected.sum(axis=(0,1))
        mass = np.einsum("tab,a->b", selected, masses[ids])
        blocks = selected[:4].reshape(2,2,len(ids),4).sum(axis=(1,2))/(2*vol)
        groups[label] = {"number_density_a3": number/(len(z)*vol),
                         "mass_density_g_cm3": mass*atomic_mass*1e27/(len(z)*vol),
                         "atomic_fraction": number/total,
                         "number_density_block_sd": np.abs(blocks[1]-blocks[0])/np.sqrt(2)}
    return {"distance_a": [1.,3.,5.,7.], "groups": groups, "bin_volume_a3": vol, "complete_blocks": 2}


def _sdf(provider, directory):
    cell = np.diag([5., 6., 7.])
    scaled = np.array([[[.126,.833,.351],[.714,.207,.662]], [[1.126,-.167,.351],[.012,.358,.48]]])
    xyz = scaled @ cell
    if provider == "canvas":
        return _analysis(xyz, cell, ["Si", "Al"]).calculate_sdf(grid_spacing=.49)

    from ase.geometry import wrap_positions

    wrapped = wrap_positions(xyz.reshape(-1,3), cell, eps=0)
    shape = np.array([10,12,14])
    ijk = np.floor(wrapped/np.diag(cell)*shape).astype(int)
    expected = np.zeros(shape)
    for index in ijk:
        expected[tuple(index)] += .25
    return {"cell_a": cell, "grid_shape": shape, "probability": expected}


def _sdf_variable_cell(provider, directory):
    if provider == "ase":
        return True
    cells = np.array([np.diag([5., 6., 7.]), np.diag([8., 6., 7.])])
    scaled = np.array([[[.24, .37, .51]], [[.24, .37, .51]]])
    xyz = scaled @ cells
    try:
        _analysis(xyz, cells[0], ["Si"], trajectory_cells=cells).calculate_sdf(grid_spacing=.49)
    except ValueError as error:
        return "fixed" in str(error).lower() and "cell" in str(error).lower()
    return False


def _quality(provider, directory):
    steps = np.arange(1,8)
    temperature = 300+2*steps
    energy = -5+.003*steps
    free = -5.12+.002*steps
    if provider == "canvas":
        oszicar = directory/"OSZICAR"
        oszicar.write_text("".join(
            f" {i:3d} T= {t:.3f} E= {e:.6f} F= {f:.6f} E0= -5\n"
            for i,t,e,f in zip(steps,temperature,energy,free)
        ))
        md = _analysis(np.zeros((7,1,3)), 7*np.eye(3), ["Si"], 2.)
        return md.calculate_trajectory_quality(oszicar, block_frames=3)

    sample = {"temperature_k": temperature, "free_energy_ev": free, "md_energy_ev": energy}
    statistics = {}
    for name, values in sample.items():
        first, second = values[1], values[4]
        statistics[name] = {"mean": values[3], "drift_per_ps": (values[-1]-values[0])/(6*.002),
                            "block_sd": abs(second-first)/np.sqrt(2), "block_means": [first, second]}
    return {"ionic_steps": steps, "time_fs": 2*(steps-1), "block_frames": 3,
            "complete_blocks": 2, "excluded_tail": 1, "samples": sample, "statistics": statistics}


def _bond_histogram(provider, directory):
    xyz, cell, elements = _structure_frames()
    cutoff, width = 3., .4
    if provider == "canvas":
        return _analysis(xyz, cell, elements).calculate_bond_histogram("Cl", "Na", cutoff, width)
    from ase import Atoms

    frames = [Atoms(elements, x, cell=cell, pbc=True) for x in xyz]
    values = [frame.get_distance(0, a, mic=True) for frame in frames for a in [1,2]]
    edges = np.linspace(float(np.float32(1e-5)), cutoff, 9)
    counts = np.histogram(values, edges)[0]
    return {"centers": .5*(edges[:-1]+edges[1:]), "counts": counts,
            "percent": 100*counts/counts.sum()}


def _warren_cowley(provider, directory):
    xyz, cell, elements = _structure_frames()
    cutoff = 2.8
    if provider == "canvas":
        return _analysis(xyz, cell, elements).calculate_sro("Cl","Na",cutoff,return_counts=True)
    from ase import Atoms
    from ase.neighborlist import neighbor_list

    samples = []
    labels = np.array(elements)
    for frame in xyz:
        i,j = neighbor_list("ij", Atoms(elements, frame, cell=cell, pbc=True), cutoff)
        centers = labels[i]=="Cl"
        samples.append([centers.sum(), (centers & (labels[j]=="Na")).sum()])
    den, num = np.array(samples).T
    return {"alpha": 1-4*num/den, "contacts_all": den, "contacts_ab": num}


def _non_affine(provider, directory):
    cell = np.diag([9.,10.,11.])
    xyz = np.array([[1.,1.,1.], [2.4,1.,1.], [1.2,2.5,1.], [1.,1.4,2.3]])
    row_transform = np.array([[.97,.21,.12],[.11,1.06,-.07],[.04,.16,.91]])
    frames = np.array([xyz, xyz @ row_transform + np.array([.76, -.8, 1.5])])
    if provider == "canvas":
        return _analysis(frames, cell, ["Ar"]*4).calculate_non_affine(cutoff=3.5)
    return {"d2min_a2": np.zeros(4), "deformation_gradient": [row_transform.T]*4,
            "rank": [3]*4, "valid": [True]*4}


def _bond_order(provider, directory):
    # A line of two isolated atoms has one local bond per atom.
    xyz = np.array([[1.,2.,3.],[1.8,2.3,3.4]])
    xyz = np.array([xyz, xyz[:, [2,0,1]]])
    cell = 12*np.eye(3)
    if provider == "canvas":
        md = _analysis(xyz, cell, ["Ar"]*2)
        return {"series": md.calculate_steinhardt_series(cutoff=2.), "crystalline": md.calculate_crystallinity(
            cutoff=2., min_solid_bonds=1)}
    wl = {l: (-1)**(3*l//2)*factorial(3*l//2)/factorial(l//2)**3
              *np.sqrt(factorial(l)**3/factorial(3*l+1)) for l in (4,6)}
    shape = (2,2)
    return {"series": {"coordination": np.ones(shape,int), "time_fs": [0.,2.],
                       "local_q": {l:np.ones(shape) for l in (4,6)},
                       "local_w": {l:np.full(shape,w) for l,w in wl.items()}},
            "crystalline": {"solid_like": np.ones(shape,bool), "solid_bonds": np.ones(shape,int),
                            "crystalline_fraction": [1.,1.]}}


def _pair_survival(contact, max_lag):
    survival, origins = [], []
    for lag in range(max_lag+1):
        starts = [i for i in range(len(contact)-lag) if contact[i]]
        origins.append(len(starts))
        survival.append(sum(bool(contact[i+lag]) for i in starts)/len(starts))
    return np.array(survival), np.array(origins)


def _hydrogen_bond(provider, directory):
    cell = np.diag([8., 9., 11.])
    donor = [7.5, 1., 1.]
    hydrogen = [.46, 1., 1.]
    acceptors = [[1.4,1.2,1.], [1.4,2.5,1.], [1.7,1.1,1.], [2.2,1.3,1.], [4.9,1.,1.]]
    frames = np.array([[donor,hydrogen,p] for p in acceptors])
    species = ["O", "H", "F"]
    max_lag = 3
    if provider == "canvas":
        md = _analysis(frames, cell, species)
        return {"hydrogen": md.calculate_hydrogen_bonds([0],[1],[2],3.1,155.,max_lag),
                "paired": md.calculate_paired_residence("O","F",3.1,max_lag)}

    from ase import Atoms

    frames = [Atoms(species, x, cell=cell, pbc=True) for x in frames]
    pair = np.array([frame.get_distance(0,2,mic=True)<3.1 for frame in frames])
    contact = pair & np.array([frame.get_angle(0,1,2,mic=True)>=155. for frame in frames])
    hc, ho = _pair_survival(contact, max_lag)
    pc, po = _pair_survival(pair, max_lag)
    return {"hydrogen": {"contacts": contact[None,None], "population": contact.astype(int),
                         "correlation": hc, "origins": ho},
            "paired": {"time_fs": 2*np.arange(max_lag+1), "correlation": pc, "origins": po}}


def _ion_hopping(provider, directory):
    states = np.array([0,0,1,0,0,1,1,1,2,2,2])
    sites = np.array([[.08,.1,.2],[.45,.1,.2],[.92,.1,.2]])
    cell = np.diag([10., 9., 11.])
    dt = 50.
    xyz = (sites[states] @ cell)[:,None,:]
    xyz[-2:,0,0] -= cell[0,0]
    if provider == "canvas":
        md = _analysis(xyz, cell, ["Li"], dt)
        args = ("Li", sites, .6, 2, "causal")
        return {"hops": md.calculate_ion_hopping(*args),
                "occupancy_alias": md.calculate_site_occupancy(*args)["occupancy"],
                "network_alias": md.calculate_migration_network(*args)["hop_counts"]}

    assigned = np.array([0,0,0,0,0,0,1,1,1,2,2])
    counts = np.array([[0,1,0],[0,0,1],[0,0,0]])
    occupancy = np.array([6.,3.,2.])/len(states)
    rates = np.array([[0,1/(6*.05),0],[0,0,1/(3*.05)],[0,0,0]])
    return {"hops": {
        "assignments": assigned[:,None], "occupancy": occupancy, "events": [[0,6,0,1],[0,9,1,2]],
        "hop_counts": counts, "transition_probability": counts, "rates_per_ps": rates,
        "event_time_fs": np.array([6,9])*dt, "unassigned_fraction": 0.,
    }, "occupancy_alias": occupancy,"network_alias": counts}


CASES = [
    (f"md.analysis.thermo.{ensemble}",
     "MDResult.extract_thermodynamic_properties; md.thermo.extract_thermodynamic_properties",
     "canonical fluctuation identities with exact SI constants" if ensemble != "nve" else "microcanonical ensemble response policy",
     "analytic", "mean T and V; ensemble response from population variance/covariance",
     "K, Å³, J/(mol K), GPa⁻¹, 10⁻⁵ K⁻¹", 1e-10, 1e-9, partial(_thermo, ensemble=ensemble))
    for ensemble in ("nvt", "npt", "nve")
] + [
    ("md.analysis.diffusion_tensor", "TrajectoryAnalyzer.calculate_diffusion_tensor; md.transport.diffusion_tensor",
     "closed-form covariance of orthogonal mixed-direction steps", "analytic",
     "anisotropic covariance, tensor, eigenvalues, block spread and volume-independent units",
     "fs, Å², cm²/s", 1e-12, 1e-10, _diffusion_tensor),
    ("md.analysis.msd_fit", "TrajectoryAnalyzer.calculate_msd_fit; md.transport.fit_msd_window",
     "linear Cartesian MSD with known slopes", "analytic", "manual window, slope, intercept and diffusion",
     "fs, Å², Å²/fs, cm²/s", 1e-12, 1e-10, _msd_fit),
    ("md.analysis.arrhenius", "TrajectoryAnalyzer.calculate_arrhenius; md.transport.compute_arrhenius_analysis",
     "known Arrhenius line and nonuniform fit weights", "analytic", "fit values, activation energy and prefactor",
     "K, eV, cm²/s", 1e-12, 1e-10, _arrhenius),
    ("md.analysis.ionic_conductivity", "TrajectoryAnalyzer.calculate_ionic_conductivity; calculate_haven_ratio; calculate_diffusion_decomposition",
     "charged-pair Einstein slopes and all-origin displacement sums", "analytic",
     "correlated conductivity, Nernst–Einstein conductivity, Haven ratio and decomposition",
     "ps, Å², S/m", 1e-11, 1e-9, _ionic),
    ("md.analysis.velocity_spectrum", "TrajectoryAnalyzer.calculate_velocity_spectrum; md.transport.velocity_correlation",
     "quadrature sinusoid and uniform drift; explicit cosine sum", "analytic", "saved and coordinate-derived dot VACF and VDOS",
     "fs, THz, Å²/ps²; VASPKIT relative spectrum", 1e-9, 1e-10, _velocity),
    ("md.analysis.collective_scattering", "TrajectoryAnalyzer.calculate_isf; calculate_dsf",
     "explicit complex density correlations and two DFT grids", "analytic",
     "reciprocal q conversion, coherent ISF and native/VASPKIT structure factors",
     "dimensionless, THz, ps; VASPKIT relative spectrum", 1e-10, 1e-10, _collective_spectrum),
    ("md.analysis.van_hove_series", "TrajectoryAnalyzer.calculate_van_hove_series; calculate_distinct_van_hove",
     "ASE minimum image and direct normalized shell counts", "ASE+analytic",
     "self radial density and distinct cross-origin density", "fs, Å, Å⁻¹, Å⁻³", 1e-11, 1e-10, _van_hove_series),
    ("md.analysis.four_point_susceptibility", "TrajectoryAnalyzer.calculate_four_point_susceptibility",
     "enumerated all-origin overlap counts", "analytic", "four-point susceptibility and mean overlap",
     "ps, dimensionless", 1e-12, 1e-10, _chi4),
    ("md.analysis.local_motion", "TrajectoryAnalyzer.calculate_rmsd_rmsf; calculate_atomic_displacement",
     "rigid 3D rotation/translation and explicit Cartesian displacements", "analytic", "aligned RMSD/RMSF and atomic displacement",
     "fs, Å", 1e-12, 1e-10, _motion),
    ("md.analysis.layer_profile", "TrajectoryAnalyzer.calculate_layer_profile; md.profiles.layer_profile",
     "explicit slab counts, ASE elemental masses and SI mass conversion", "ASE+analytic",
     "number density, mass density, species fraction and block spread with a partial tail",
     "Å, Å³, Å⁻³, g/cm³", 1e-11, 1e-8, _layer_profile),
    ("md.analysis.sdf", "TrajectoryAnalyzer.calculate_sdf; md.profiles.voxel_distribution",
     "ASE wrap_positions and explicit voxel index counts", "ASE+analytic",
     "periodic image invariance and normalized fractional voxel grid", "Å, dimensionless", 0., 0., _sdf),
    ("md.analysis.sdf_variable_cell", "TrajectoryAnalyzer.calculate_sdf",
     "fixed-cell spatial-distribution API contract", "analytic", "variable cells rejected before pooling",
     "boolean", 0., 0., _sdf_variable_cell),
    ("md.analysis.trajectory_quality", "TrajectoryAnalyzer.calculate_trajectory_quality; md.profiles.quality_statistics",
     "exact linear OSZICAR histories and complete-block sample spread", "analytic",
     "temperature, free and total energy drift; block accounting", "K, eV, K/ps, eV/ps", 1e-10, 1e-10, _quality),
    ("md.analysis.bond_histogram", "TrajectoryAnalyzer.calculate_bond_histogram; md.structural.compute_bond_histogram",
     "ase.Atoms.get_distance MIC and explicit histogram normalization", "ASE+analytic",
     "bond-length bin centers, counts and population percentages", "Å, %", 1e-12, 1e-10, _bond_histogram),
    ("md.analysis.warren_cowley", "TrajectoryAnalyzer.calculate_sro; md.ordering.compute_warren_cowley",
     "ase.neighborlist.neighbor_list and conditional pair probability", "ASE+analytic",
     "partial and total contact counts and Warren–Cowley alpha", "dimensionless", 1e-12, 1e-10, _warren_cowley),
    ("md.analysis.non_affine", "TrajectoryAnalyzer.calculate_non_affine; md.ordering.compute_nonaffine_d2min",
     "known affine map on a complete tetrahedron", "analytic", "zero non-affine residual and recovered deformation gradient",
     "Å², dimensionless", 1e-11, 1e-10, _non_affine),
    ("md.analysis.bond_order", "TrajectoryAnalyzer.calculate_steinhardt_series; calculate_crystallinity",
     "one-bond spherical harmonic addition theorem and zero-m Wigner 3j coefficient", "analytic",
     "q4/q6 and w4/w6 rotational invariance and bond-similarity classification", "dimensionless", 1e-10, 1e-10, _bond_order),
    ("md.analysis.hydrogen_bond_survival", "TrajectoryAnalyzer.calculate_hydrogen_bonds; calculate_paired_residence",
     "ASE minimum-image distances and angles, explicit conditional survival", "ASE+analytic",
     "periodic hydrogen-bond/contact populations, correlations and origin counts", "fs, dimensionless",
     1e-12, 1e-10, _hydrogen_bond),
    ("md.analysis.ion_hopping", "TrajectoryAnalyzer.calculate_ion_hopping; calculate_site_occupancy; calculate_migration_network",
     "specified site occupations, periodic images and causal dwell sequence", "analytic",
     "dwell filtering, transition events, rates and occupancy aliases", "fs, ps⁻¹, dimensionless",
     1e-12, 1e-10, _ion_hopping),
]
