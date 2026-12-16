"""Numerical references for unfolded ASR, band connection, and mesh certification."""

from itertools import permutations, product
from unittest.mock import patch

import numpy as np

from ase_schema_lattice_cases import (
    THZ, ZeroForce, _monatomic_ifc, _write_full_ifc,
)


MASS = 26.9815385


def _primitive(lattice, pbc):
    from canvas.core.structure import Structure

    return Structure(lattice, ["Al"], [[0., 0., 0.]], backend="native", pbc=pbc)


def _load(primitive, files):
    from canvas.phonon.engine import PhononEngine

    return PhononEngine(primitive, ZeroForce(), {
        **files, "asr_type": "none", "auto_kpath": False,
    }).extract_ifc()


def reciprocal_asr(provider, directory):
    """Preserve non-Gamma commensurate blocks while correcting translations."""
    lattice = np.diag([3., 9., 10.])
    springs = np.array([[1.2, 2.3, 3.1], [0., 0., 0.], [0., 0., 0.]])
    q = np.linspace(0, 1 / 3, 3)
    pinning = .45
    raw = 4 * np.sin(np.pi*q[:, None])**2 * springs[0]
    if provider == "ase":
        sharing = (1 + 2 * np.cos(2*np.pi*q[:, None])) / 3
        return {"asr": THZ*np.sqrt((raw + pinning*(1-sharing))/MASS),
                "raw": THZ*np.sqrt((raw + pinning)/MASS), "calls": ["reciprocal"]}

    from canvas.phonon.force_constants import StrictForceConstants
    from canvas.unfolding.engine import PhononUnfoldingEngine
    from canvas.unfolding.schema import phonon_extraction_params

    primitive = _primitive(lattice, (True, False, False))
    files = _monatomic_ifc(directory, lattice, [3, 1, 1], springs, pinning)
    assert phonon_extraction_params({"asr_type": "reciprocal"})["asr_type"] == "none"
    fc = _load(primitive, files)
    original = fc.ifc.copy()
    calls = []
    implementation = StrictForceConstants.apply_asr

    def audit(force_constants, mode):
        calls.append(mode)
        return implementation(force_constants, mode)

    points = [("G", [0., 0., 0.], "A", [1/3, 0., 0.], 3)]
    with patch.object(StrictForceConstants, "apply_asr", audit):
        projected = PhononUnfoldingEngine(
            fc, {"asr_type": "reciprocal", "calculate_dos": False,
                 "verify": False, "output_prefix": "reciprocal"},
        ).run(path_definition=points)
    raw_result = PhononUnfoldingEngine(
        fc, {"asr_type": "none", "calculate_dos": False,
             "verify": False, "output_prefix": "raw"},
    ).run(path_definition=points)
    np.testing.assert_array_equal(original, fc.ifc)
    return {"asr": projected.discrete_bands, "raw": raw_result.discrete_bands,
            "calls": calls}


def band_crossing(provider, directory):
    """Follow crossing site polarizations and group nearby modes."""
    lattice = np.diag([3., 9., 10.])
    basis = [[0., 0., 0.], [.34, 0., 0.]]
    species = ("Al", "Si")
    q = np.linspace(.06, .27, 5)
    amplitude = np.array([[2., .3, .2], [1., .3, .2]])
    onsite = np.array([[.5, 6., 8.], [1., 5., 7.]])
    widths = (.02, .6)
    eigenvalues = onsite + (1-np.cos(2*np.pi*q[:, None, None]))*amplitude
    dimension = 6
    native_order = [0, 3, 4, 1, 5, 2]
    physical = THZ * np.sqrt(eigenvalues.reshape(-1, dimension)/MASS)[:, native_order]
    separation = abs(physical[:, 1]-physical[:, 0])
    if provider == "ase":
        # The first, fourth, and sixth connected columns live on Al.
        channels = np.broadcast_to([1., 0., 0., 1., 0., 1.], physical.shape)
        return {"branches": physical, "legacy": np.sort(physical, axis=1),
                "partial": channels, "weights": np.ones_like(physical),
                "groups": [separation <= width for width in widths]}

    from ase.data import atomic_masses, atomic_numbers
    from canvas.core.structure import Structure
    from canvas.unfolding.engine import PhononUnfoldingEngine

    primitive = Structure(lattice, species, basis, backend="native", pbc=(True, False, False))

    def blocks(a, b, translation):
        if a != b:
            return np.zeros((3, 3))
        mass_factor = atomic_masses[atomic_numbers[species[a]]] / MASS
        diagonal = -amplitude[a]/2 if translation[0] else onsite[a]+amplitude[a]
        return np.diag(mass_factor * diagonal)

    fc = _load(primitive, _write_full_ifc(directory, lattice, [3, 1, 1], blocks,
                                         species=species, basis=basis))
    path = [("Q", [q[0], 0, 0], "P", [q[-1], 0, 0], len(q))]
    common = {"asr_type": "none", "verify": False, "calculate_dos": False,
              "select_atoms": "1"}
    reports = []
    for index, width in enumerate(widths):
        tag = f"sort-{index}"
        run = PhononUnfoldingEngine(
            fc, {**common, "sort_bands": True, "degen_tol": width, "output_prefix": tag},
            reference_primitive=primitive,
        ).run(path_definition=path)
        with np.load(f"{tag}_phonon_mode_groups.npz") as archive:
            labels = archive["groups"]
            reports.append(labels[:, 0] == labels[:, 1])
            assert np.all(np.sort(archive["mode_indices"], axis=1) == np.arange(dimension))
    legacy = PhononUnfoldingEngine(
        fc, {**common, "output_prefix": "legacy"}, reference_primitive=primitive,
    ).run(path_definition=path)
    assert not (directory/"legacy_phonon_mode_groups.npz").exists()
    np.testing.assert_allclose(run.freqs, run.discrete_bands, atol=1e-10)
    return {"branches": run.discrete_bands, "legacy": legacy.discrete_bands,
            "partial": run.partial_weights[0], "weights": run.weights, "groups": reports}


def _distinct_orbits(offset):
    """Enumerate cubic signed-coordinate images of exact rational mesh points."""
    denominator = 8
    grid = set(product(range(offset, denominator, 2), repeat=3))
    result = 0
    while grid:
        selected = min(grid)
        result += 1
        for indices in permutations(selected):
            for signs in product((-1, 1), repeat=3):
                grid.discard(tuple((sign*x) % denominator for sign, x in zip(signs, indices)))
    return result


def spatial_mesh(provider, directory):
    """Exercise crystal reuse, tetrahedral vertex conservation, and full fallback."""
    lattice = 3*np.eye(3)
    springs = np.ones((3, 3))
    if provider == "ase":
        mesh = np.indices((4, 4, 4)).reshape(3, -1).T
        exact_freq = []
        for offset in (0, 1):
            grid = (mesh+.5*offset)/4
            exact_freq.append(THZ*np.sqrt(
                4*np.sin(np.pi*grid)**2 @ springs / MASS).mean())
        return {"representatives": [_distinct_orbits(0), _distinct_orbits(1), 64],
                "means": exact_freq, "reference_agrees": [True, True, True]}

    from canvas.unfolding.engine import PhononUnfoldingEngine

    primitive = _primitive(lattice, (True, True, True))
    files = _monatomic_ifc(directory, lattice, [3, 3, 3], springs)
    fc = _load(primitive, files)
    grid = np.linspace(-.1, 14., 600)
    reports = {"representatives": [], "means": [], "reference_agrees": []}
    for index, (offset, select, method) in enumerate(
        [(0., None, "tetrahedron"), (.5, None, "gaussian"), (0., "1", "gaussian")]
    ):
        common = {"asr_type": "none", "verify": False, "qpoint_mesh": [4]*3,
                  "qpoint_shift": [offset]*3, "dos_method": method,
                  "select_atoms": select, "output_prefix": f"mesh-{index}"}
        reduced = PhononUnfoldingEngine(
            fc, {**common, "mesh_symmetry": True}, reference_primitive=primitive,
        )
        full = PhononUnfoldingEngine(fc, common, reference_primitive=primitive)
        computed = reduced._compute_unfolded_dos(grid)
        reference = full._compute_unfolded_dos(grid)
        info = reduced._dos_mesh_info
        reports["representatives"].append(len(info["representatives"]))
        assert info["weights"].sum() == 64 and len(info["mapping"]) == 64
        if select is not None:
            assert info["fallback_reason"] and np.array_equal(info["mapping"], np.arange(64))
        else:
            mass = reduced.solver.masses[0]
            from canvas.constants import HBAR_PLANCK_EV_PER_THZ
            reports["means"].append(computed[-1] * 2 /
                                    (HBAR_PLANCK_EV_PER_THZ * 3))
            assert abs(mass-MASS) < 1e-6
        np.testing.assert_allclose(computed[0], reference[0], atol=1e-10, rtol=0)
        np.testing.assert_allclose(computed[1], reference[1], atol=2e-8, rtol=2e-8)
        np.testing.assert_allclose(computed[2], reference[2], atol=2e-8, rtol=2e-8)
        reports["reference_agrees"].append(True)
    return reports


def matching_tolerance(provider, directory):
    """Discriminate tolerated and rejected reciprocal fraction residuals."""
    trial = .55
    nearest = -.5 + 2e-4
    if provider == "ase":
        return {"loose": [trial*2-1, nearest], "tight_rejected": True,
                "legacy_rejected": True}

    from canvas.unfolding.engine import PhononUnfoldingEngine

    primitive = _primitive(np.diag([3., 9., 10.]), (True, False, False))
    files = _monatomic_ifc(directory, primitive.lattice, [2, 1, 1], np.ones((3, 3)))
    fc = _load(primitive, files)
    results = {}
    for label, parameters in (
        ("loose", {"q_symmetry_prec": 4e-4}), ("tight", {"q_symmetry_prec": 1e-4}),
        ("legacy", {}),
    ):
        engine = PhononUnfoldingEngine(fc, parameters)
        # A tabulated reciprocal coordinate is 0.0002 from the exact coset.
        points = engine.mapper.commensurate_points
        points[np.argmin(abs(points[:, 0] + .5)), 0] = nearest
        try:
            folded, shift = engine.mapper.fold_qpoint(np.array([trial, 0., 0.]))
        except ValueError:
            results[f"{label}_rejected"] = True
        else:
            results[label] = [folded[0], shift[0]]
    return results


CASES = [
    ("remaining23_reciprocal_asr", "PhononUnfoldingEngine.run",
     "closed-form Fourier modes and projection of the Gamma IFC block", "analytic",
     "Gamma translations and non-Gamma commensurate frequencies", "THz",
     2e-6, 1e-7, reciprocal_asr),
    ("remaining23_band_connection", "PhononUnfoldingEngine.run",
     "diagonal analytic crossing spectrum", "analytic",
     "connected polarization frequencies, weights and near-degenerate groups", "THz",
     2e-6, 1e-7, band_crossing),
    ("remaining23_spatial_mesh", "PhononUnfoldingEngine._compute_unfolded_dos",
     "exact signed permutation orbits, sinusoidal dispersion and full mesh reference",
     "analytic", "representative count, modal ZPE and total/projected DOS", "THz",
     2e-6, 1e-7, spatial_mesh),
    ("remaining23_matching_tolerance", "UnfoldingMapper.fold_qpoint",
     "fractional reciprocal coset closure", "analytic",
     "accepted and rejected residuals against two configured tolerances", "fraction",
     1e-12, 0., matching_tolerance),
]
CASE_OPTIONS = {
    "remaining23_reciprocal_asr": (("unfolding", "asr_type", "reciprocal"),),
    "remaining23_band_connection": (("unfolding", "sort_bands", "parameter"),
                                    ("unfolding", "degen_tol", "parameter")),
    "remaining23_spatial_mesh": (("unfolding", "mesh_symmetry", "parameter"),),
    "remaining23_matching_tolerance": (("unfolding", "q_symmetry_prec", "parameter"),),
}


def skew_vacancy_pdos(provider, directory):
    """Compare the absolute projected DOS of a vacancy in a skew slab."""
    host = np.diag([2.5, 3., 12.])
    matrix = np.array([[2, 1, 0], [0, 1, 0], [0, 0, 1]])
    lattice = matrix @ host
    periodic = (True, True, False)
    springs = np.array([[1.5, 2.1, 3.2], [.9, 1.4, 2.4], [0., 0., 0.]])
    sigma = .30
    freq_grid = np.linspace(-3., 16., 600)
    if provider == "ase":
        from itertools import product

        points = (np.asarray(list(product(range(4), range(4), [0])))
                  + np.array([.5, .5, 0.]))/np.array([4., 4., 1.])
        freqs = THZ * np.sqrt(4*np.sin(np.pi*points)**2 @ springs / MASS)
        density = (
            np.exp(-.5*((freq_grid[:, None, None]-freqs[None])/sigma)**2)
            .sum(axis=(1, 2)) / (np.sqrt(2*np.pi)*sigma*len(points)*2)
        )
        return {"density": density, "projected": density, "vacancy_count": 1,
                "integrated_modes": 1.5, "weight_sum": len(points)}

    from scipy.integrate import trapezoid

    from canvas.unfolding.engine import PhononUnfoldingEngine

    primitive = _primitive(lattice, periodic)
    reference = _primitive(host, periodic)
    files = _monatomic_ifc(directory, lattice, [3, 3, 1], springs)
    fc = _load(primitive, files)
    engine = PhononUnfoldingEngine(fc, {
        "asr_type": "none", "verify": False, "mesh_symmetry": True,
        "qpoint_mesh": [4, 4, 1], "qpoint_shift": [.5, .5, 0.],
        "dos_method": "gaussian", "dos_smearing": sigma,
    }, reference_primitive=reference)
    grid, dos, pdos, _, _ = engine._compute_unfolded_dos(freq_grid)
    np.testing.assert_array_equal(grid, freq_grid)
    return {"density": dos, "projected": pdos[:, 0],
            "vacancy_count": len(engine.mapper.vacancy_sites),
            "integrated_modes": float(trapezoid(dos, grid)),
            "weight_sum": int(engine._dos_mesh_info["weights"].sum())}


CASES.append((
    "remaining23_skew_vacancy_mesh", "PhononUnfoldingEngine._compute_unfolded_dos",
    "independent skew-image harmonic spectrum and Gaussian mode sum", "analytic",
    "low-dimensional and non-diagonal host mapping with one missing site", "THz^-1",
    2e-6, 1e-7, skew_vacancy_pdos,
))
CASE_OPTIONS["remaining23_skew_vacancy_mesh"] = (("unfolding", "mesh_symmetry", "parameter"),)


def band_connection_at_fold(provider, directory):
    """Connect bands across a reciprocal supercell boundary in a common gauge."""
    lattice = np.diag([3., 9., 10.])
    q = np.linspace(.12, .21, 4)
    amplitude = np.array([2., 1., .3])
    onsite = np.array([.5, 5., 9.])
    if provider == "ase":
        shifts = np.array([0., -1/3, 1/3])
        values = THZ*np.sqrt(
            (onsite + (1-np.cos(2*np.pi*(q[:, None, None]+shifts[None, :, None])))
             * amplitude)/MASS
        )
        order = np.argsort(values[0].ravel())
        weights = np.broadcast_to(np.repeat([1., 0., 0.], 3)[order], (len(q), 9))
        return {"frequencies": values.reshape(-1, 9)[:, order], "weights": weights}

    from canvas.unfolding.engine import PhononUnfoldingEngine

    primitive = _primitive(lattice, (True, False, False))

    def blocks(a, b, translation):
        return np.diag(-amplitude/2 if translation[0] else onsite+amplitude)

    fc = _load(primitive, _write_full_ifc(directory, lattice, [3, 1, 1], blocks))
    path = [("Q", [q[0], 0, 0], "P", [q[-1], 0, 0], len(q))]
    run = PhononUnfoldingEngine(fc, {
        "asr_type": "none", "verify": False, "calculate_dos": False,
        "sort_bands": True, "degen_tol": 2e-5,
    }).run(path_definition=path)
    return {"frequencies": run.freqs, "weights": run.weights}


CASES.append((
    "remaining23_band_folding_gauge", "PhononUnfoldingEngine.run",
    "independent preserved reciprocal-shift branches across a fold", "analytic",
    "mode frequency and unfolding weight continuity across the supercell boundary",
    "THz", 2e-6, 1e-7, band_connection_at_fold,
))
CASE_OPTIONS["remaining23_band_folding_gauge"] = (("unfolding", "sort_bands", "parameter"),)
