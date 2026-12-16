"""Zero-force lattice options checked against independent mode formulas."""

from functools import partial
from itertools import product

import numpy as np
from scipy.constants import atomic_mass, elementary_charge, Boltzmann, hbar

from ase_physics_cases import PLANCK_EV_THz


THZ = np.sqrt(elementary_charge / (atomic_mass * 1e-20)) / (2 * np.pi * 1e12)
LENGTH = 3.2
SPRINGS = np.array([[2.6, 3.9, 6.1], [1.8, 2.7, 4.2], [1.1, 1.9, 2.9]])


class ZeroForce:
    """Imported IFC tests must never evaluate a potential."""

    def compute(self, *args, **kwargs):
        raise AssertionError("Force evaluation in a zero-force IFC case")


def _write_full_ifc(directory, lattice, repeats, blocks, species=("Al",), basis=((0, 0, 0),)):
    """Write Phonopy text and its ordered POSCAR from neutral Cartesian tensor data."""

    translations = np.array(list(product(*(range(n) for n in repeats))))
    dims = np.asarray(repeats)
    coords = np.array([(np.array(atom) + cell) / dims for atom in basis for cell in translations])
    cells = np.tile(translations, (len(species), 1))
    sites = np.repeat(np.arange(len(species)), len(translations))
    poscar = directory / "IFC_POSCAR"
    with poscar.open("w") as handle:
        handle.write("Independent IFC fixture\n1.0\n")
        np.savetxt(handle, dims[:, None] * lattice, fmt="%.16g")
        handle.write(" ".join(species) + "\n" + " ".join([str(len(translations))] * len(species)) + "\nDirect\n")
        np.savetxt(handle, coords, fmt="%.16g")
    filename = directory / "FORCE_CONSTANTS"
    with filename.open("w") as handle:
        handle.write(f"{len(coords)} {len(coords)}\n")
        for i, (a, left) in enumerate(zip(sites, cells), 1):
            for j, (b, right) in enumerate(zip(sites, cells), 1):
                shift = tuple((right - left + dims // 2) % dims - dims // 2)
                handle.write(f"{i} {j}\n")
                np.savetxt(handle, blocks(a, b, shift), fmt="%.16g")
    return dict(input_fc_file=str(filename), ifc_supercell_file=str(poscar),
                supercell_matrix=list(repeats))


def _monatomic_ifc(directory, lattice, repeats, springs, onsite_error=0.0):
    spring_sum = springs.sum(axis=0)

    def blocks(a, b, shift):
        if not any(shift):
            return np.diag(2 * spring_sum + onsite_error)
        if sum(abs(i) for i in shift) == 1:
            return -np.diag(springs[np.flatnonzero(shift)[0]])
        return np.zeros((3, 3))

    return _write_full_ifc(directory, lattice, repeats, blocks)


def _frequencies(qpoints, mass, springs=SPRINGS):
    return 2 * THZ * np.sqrt((np.sin(np.pi * qpoints)**2 @ springs) / mass)


def _mode_file(path, form):
    if form == "extxyz":
        rows = path.read_text().splitlines()
        values = rows[2].split()
        assert rows[0] == "1" and "Mode=2" in rows[1] and 'QPoint="V"' in rows[1]
        return np.abs(np.array(values[-3:], dtype=float))
    if form == "axsf":
        rows = path.read_text().splitlines()
        assert rows[0] == "ANIMSTEPS 1"
        return np.abs(np.array(rows[-1].split()[-3:], dtype=float))
    rows = path.read_text().splitlines()
    assert rows[0].startswith("#VESTA_FORMAT_VERSION")
    vector = rows[rows.index("VECTR") + 1].split()[1:4]
    return np.abs(np.array(vector, dtype=float))


def phonon_imported(provider, directory, *, form="extxyz"):
    lattice = LENGTH * np.eye(3)
    qpoints = np.linspace([.12, .16, .21], [.31, .35, .26], 3)
    mesh = (4, 4, 4)
    temp = np.array([0, 175, 600])
    mass = 26.9815385
    if provider == "ase":
        from ase.dft.kpoints import monkhorst_pack
        centered = monkhorst_pack(mesh) + .5 / np.array(mesh)
        frequencies = _frequencies(centered, mass)
        omega = 2 * np.pi * 1e12 * frequencies[np.max(np.abs(centered), axis=1) > 0]
        excitations = 2 * Boltzmann * temp[:, None, None]
        arguments = np.divide(hbar * omega[None], excitations,
                              out=np.full((len(temp), *omega.shape), np.inf), where=excitations > 0)
        variance = 1e20 * hbar / (2 * mass * atomic_mass * omega)
        adp = np.sum(variance[None] / np.tanh(arguments), axis=1) / np.prod(mesh)
        # Central differentiation in cycles/Å followed by THz·Å → km/s.
        offsets = 1e-6 * lattice
        velocities = np.stack([
            (_frequencies(qpoints + offset, mass) - _frequencies(qpoints - offset, mass))
            * .1 / (2e-6) for offset in offsets
        ], axis=-1)
        return dict(bands=_frequencies(qpoints, mass), q=qpoints,
                    distances=2 * np.pi * np.linalg.norm(qpoints - qpoints[0], axis=1) / LENGTH,
                    velocity=velocities, adp=adp, temperatures=temp, vector=[0, .23, 0])

    from canvas.phonon.engine import PhononEngine
    from canvas.core.structure import Structure
    atoms = Structure(lattice, ["Al"], [[0, 0, 0]], backend="native")
    files = _monatomic_ifc(directory, lattice, [3, 3, 3], SPRINGS)
    result = PhononEngine(atoms, ZeroForce(), dict(
        **files, auto_kpath=False, asr_type="none", calculate_dos=False, qpoint_mesh=mesh,
        qpath_segments=[("U", qpoints[0], "V", qpoints[-1], 3)],
        calculate_velocity=True, calculate_adp=True, adp_temperatures=temp.tolist(),
        animate_band="2", animate_qpoint="V", animate_format=form, animate_scale=.23,
        output_prefix="probe", output_phonon_plot="chosen-dispersion.pdf",
        output_fc_file="chosen-ifc.txt",
    )).run()
    for name in ("probe_phonon_band.dat", "probe_phonon_velocity.dat", "chosen-ifc.txt"):
        assert (directory / name).stat().st_size > 0
    assert any(p.read_bytes().startswith(b"%PDF") for p in directory.glob("chosen-dispersion*.pdf"))
    report = (directory / "probe_phonon_adp.txt").read_text().splitlines()
    written_t = [float(row.split()[1]) for row in report if row.startswith("TEMPERATURE:")]
    written_u = [list(map(float, row.split()[2:5])) for row in report if row.strip().startswith("1 ") and "Al" in row]
    assert len(list(directory.glob(f"probe_phonon_mode*.{form}"))) == 1
    plot_vector = _mode_file(directory / f"probe_phonon_mode_b2_V.{form}", form)
    return dict(bands=result.bands, q=result.q_coords_frac, distances=result.q_path_dist,
                velocity=result.velocities, adp=written_u, temperatures=written_t, vector=plot_vector)


def nac_direction(provider, directory):
    lattice = 4.5 * np.eye(3)
    basis = [[0, 0, 0], [.5, .5, .5]]
    species = ["Na", "Cl"]
    masses = [22.99, 35.45]
    spring = np.array([2., 2.7, 3.3])
    eps = np.diag([2., 3., 4.])
    z = np.diag([.7, 1.1, 1.8])
    factor = 14.4
    directions = [[1, 0, 0], [0, 0, 1], [0, 0, 0]]
    if provider == "ase":
        base = np.array([[1., -1.], [-1., 1.]])
        mass_scale = np.repeat(np.sqrt(masses), 3)
        output = []
        for direction in directions:
            q = np.array(direction)
            dynamical = np.kron(base, np.diag(spring))
            if np.any(q):
                charge = q @ z
                dynamical += 4 * np.pi * factor / (np.linalg.det(lattice) * (q @ eps @ q)) * np.kron(base, np.outer(charge, charge))
            eigenvalues = np.linalg.eigvalsh(dynamical / mass_scale[:, None] / mass_scale)
            output.append(THZ * np.sqrt(np.maximum(eigenvalues, 0)))
        return output

    from canvas.core.structure import Structure
    from canvas.phonon.engine import PhononEngine
    atoms = Structure(lattice, species, basis, backend="native")
    files = _write_full_ifc(directory, lattice, [1, 1, 1],
                            lambda a, b, r: np.diag(spring * (1 if a == b else -1)),
                            species=species, basis=basis)
    born = directory / "BORN"
    with born.open("w") as handle:
        handle.write(f"{factor}\n")
        np.savetxt(handle, np.array([eps.ravel(), z.ravel(), -z.ravel()]))
    output = []
    for direction in directions:
        engine = PhononEngine(atoms, ZeroForce(), dict(
            **files, nac_born_file=str(born), nac_direction=direction,
            atomic_masses=masses, calculate_dos=False, auto_kpath=False,
        ))
        solver = engine._make_solver(engine.extract_ifc())
        output.append(solver.solve_eigenvalues(np.zeros(3))[0])
    return output


def unfolding_spectrum(provider, directory, *, shift=0.5):
    lattice = np.diag([2.4, 9, 11])
    spring = np.array([[.8, 1.75, 3.2], [0, 0, 0], [0, 0, 0]])
    mass = 36.5
    start, end, spacing = .085, .39, .19
    qx = np.linspace(start, end, 4)
    omega_points, band_width, dos_width = 500, .13, .21
    mesh = 5
    threshold = .02
    expected_labels = ["Probe", "Bulk / Host"]
    if provider == "ase":
        qpoints = np.column_stack((qx, np.zeros((len(qx), 2))))
        exact = _frequencies(qpoints, mass, spring)
        full_q = (np.arange(mesh * 3) + shift) / (mesh * 3)
        mesh_freq = _frequencies(np.column_stack((full_q, np.zeros((len(full_q), 2)))), mass, spring)
        return dict(q=qpoints, bands=exact, total_weight=[3.] * len(qx),
                    channel_trace=[[1, 2]] * len(qx), labels=expected_labels,
                    zpe=.5 * PLANCK_EV_THz * mesh_freq.sum(axis=1).mean(),
                    dos_area=3., pdos_area=[1., 2.],
                    dos_moment=np.mean(np.sum(mesh_freq**2 + dos_width**2, axis=1)),
                    ebs_moment=np.sum(exact**2 + band_width**2, axis=1),
                    grid_points=omega_points, retained_modes=[3] * len(qx))

    from canvas.core.structure import Structure
    from canvas.phonon.engine import PhononEngine
    from canvas.unfolding.engine import PhononUnfoldingEngine
    from canvas.unfolding.schema import phonon_extraction_params
    primitive = Structure(lattice, ["Al"], [[0, 0, 0]], backend="native",
                          pbc=(True, False, False))
    files = _monatomic_ifc(directory, lattice, [3, 1, 1], spring)
    files["ifc_supercell"] = files.pop("supercell_matrix")
    params = {**files, "atomic_masses": [mass], "auto_kpath": False,
              "asr_type": "none", "enforce_asr": False,
              "qpath_segments": [("U", np.array([start, 0, 0]), "V", np.array([end, 0, 0]), None)],
              "qpath_spacing": spacing, "output_prefix": "probe",
              "select_atoms": "1", "channel_labels": ["Probe"], "complement_channel": True,
              "calculate_dos": True, "dos_method": "gaussian", "dos_smearing": dos_width,
              "qpoint_mesh": [mesh*3, 1, 1], "qpoint_shift": [shift, 0, 0],
              "omega_points": omega_points, "smear_width": band_width, "weight_tol": threshold}
    fc = PhononEngine(primitive, ZeroForce(), phonon_extraction_params(params)).extract_ifc()
    result = PhononUnfoldingEngine(fc, params=params).run()
    assert (directory / "probe_phonon_ebs.dat").stat().st_size > 0
    assert (directory / "probe_phonon_unfolded_dos.dat").stat().st_size > 0
    return dict(q=result.q_coords_frac, bands=result.discrete_bands, total_weight=result.weights.sum(axis=1),
                channel_trace=result.partial_weights.sum(axis=2).T, labels=result.channel_labels,
                zpe=result.zpe_ev, dos_area=np.trapz(result.total_dos, result.dos_omega),
                pdos_area=np.trapz(result.pdos_channels, result.dos_omega, axis=0),
                dos_moment=np.trapz(result.total_dos * result.dos_omega**2, result.dos_omega),
                ebs_moment=np.trapz(result.ebs_map * result.w_grid[:, None]**2, result.w_grid, axis=0),
                grid_points=len(result.w_grid), retained_modes=np.count_nonzero(result.weights > threshold, axis=1))


CASES = [
    (f"schema_phonon_ifc_{form}", "PhononEngine.run / read_full_force_constants",
     "ASE mesh + independent anisotropic spring model", "analytic",
     "Phonopy IFC input, velocities, thermal displacements and polarization export",
     "THz, km/s, Å², Å", 8e-6, 3e-6, partial(phonon_imported, form=form))
    for form in ("extxyz", "axsf", "vesta")
] + [
    ("schema_phonon_nac_direction", "PhononEngine.extract_ifc + WangNAC",
     "independent screened dipole matrix", "analytic", "Direction-dependent Γ LO-TO frequencies",
     "THz", 2e-6, 2e-6, nac_direction),
    ("schema_unfolding_shifted_mesh", "PhononUnfoldingEngine.run",
     "independent analytic Bloch-chain spectrum", "analytic", "Bloch weights, channels, EBS and shifted-mesh DOS",
     "THz, eV, THz²", 1e-5, 4e-6, unfolding_spectrum),
]


CASE_OPTIONS = {
    "schema_phonon_ifc_extxyz": tuple(("phonon", name, "parameter") for name in (
        "input_fc_file", "ifc_supercell_file", "supercell_matrix", "qpath_segments",
        "calculate_adp", "adp_temperatures", "calculate_velocity", "animate_band",
        "animate_qpoint", "animate_scale", "output_prefix", "output_phonon_plot", "output_fc_file",
    )) + (("phonon", "animate_format", "extxyz"),),
    "schema_phonon_ifc_axsf": (("phonon", "animate_format", "axsf"),),
    "schema_phonon_ifc_vesta": (("phonon", "animate_format", "vesta"),),
    "schema_phonon_nac_direction": (
        ("phonon", "nac_born_file", "parameter"), ("phonon", "nac_direction", "parameter"),
    ),
    "schema_unfolding_shifted_mesh": tuple(("unfolding", name, "parameter") for name in (
        "input_fc_file", "ifc_supercell_file", "ifc_supercell", "atomic_masses", "qpath_segments",
        "qpath_spacing", "select_atoms", "channel_labels", "complement_channel", "qpoint_mesh",
        "qpoint_shift", "calculate_dos", "dos_smearing", "omega_points", "smear_width", "output_prefix",
    )) + (("unfolding", "dos_method", "gaussian"),),
}
