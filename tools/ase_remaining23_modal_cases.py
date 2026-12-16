"""Independent folded-supercell modal checks for the remaining unfolding controls."""

from pathlib import Path
from fractions import Fraction
import json
import re

import numpy as np


MASSES = np.array([18.0, 43.0])
ELEMENTS = ["Ne", "Ar"]
LATTICE = np.diag([5.0, 8.0, 10.0])
BASIS = np.array([[.1, .25, .3], [.6, .25, .3]])
SPRING = np.array([[2.1, .37, .16], [.37, 3.55, -.27], [.16, -.27, 5.4]])
Q_POINTS = np.array([[0., 0., 0.], [.125, 0., 0.], [.375, 0., 0.]])
LABELS = ["GAMMA", "X", "Y"]


def _reference_modes(k_frac):
    """The closed two-site alternating-mass lattice matrix for one periodic axis."""
    from scipy.constants import electron_volt, atomic_mass

    z = 1 + np.exp(-2j * np.pi * k_frac)
    ma, mb = MASSES
    scalar = np.array([[2 / ma, -z / np.sqrt(ma * mb)],
                       [-z.conjugate() / np.sqrt(ma * mb), 2 / mb]])
    eigenvalues, modes = np.linalg.eigh(np.kron(scalar, SPRING))
    thz = np.sqrt(electron_volt / (atomic_mass * 1e-20)) * 1e-12 / (2 * np.pi)
    return np.sqrt(np.maximum(0, eigenvalues)) * thz, modes


def _canvas_modal(directory, name, **controls):
    from canvas.core.builder import StructureBuilder
    from canvas.core.structure import Structure
    from canvas.phonon.force_constants import StrictForceConstants
    from canvas.unfolding.engine import PhononUnfoldingEngine

    pbc = (True, False, False)
    motif = Structure(LATTICE, ELEMENTS, BASIS, backend="native", pbc=pbc)
    host = Structure(np.diag([2.5, 8.0, 10.0]), ["Ne"], [[.2, .25, .3]],
                     backend="native", pbc=pbc)
    sampling, basis_ids, translations = StructureBuilder.make_supercell(motif, [3, 1, 1])
    hessian = np.zeros((2, 3, sampling.num_atoms, 3))
    for col, (site, image) in enumerate(zip(basis_ids, translations[:, 0] / LATTICE[0, 0])):
        if image == 0:
            hessian[site, :, col, :] = 2 * SPRING
        if image in (0, 1 - 2 * site):
            hessian[1 - site, :, col, :] = -SPRING
    fc = StrictForceConstants(motif, sampling, np.diag([3, 1, 1]), basis_ids, translations, hessian)
    path = [(LABELS[i], Q_POINTS[i], LABELS[i + 1], Q_POINTS[i + 1], 2) for i in range(2)]
    return PhononUnfoldingEngine(fc, {
        "atomic_masses": MASSES.tolist(), "asr_type": "none", "calculate_dos": False,
        "verify": False, "qpoint_mesh": [8, 1, 1], "qpath_segments": path,
        "output_prefix": str(directory / name), **controls,
    }, reference_primitive=host).run()


def _record(directory, controls):
    (directory / "input.json").write_text(json.dumps({
        "actual_cell_angstrom": LATTICE.tolist(), "motif_fractional": BASIS.tolist(),
        "species": ELEMENTS, "masses_amu": MASSES.tolist(), "spring_ev_a2": SPRING.tolist(),
        "host_qpoints": Q_POINTS.tolist(), "actual_ifc_sampling_matrix": [3, 1, 1],
        "requested_host_mesh": [8, 1, 1], "expected_actual_mesh": [4, 1, 1],
        "controls": controls,
    }, indent=2) + "\n", encoding="utf-8")


def _analytic_velocities():
    from scipy.constants import electron_volt, atomic_mass

    inverse_sum = np.sum(1 / MASSES)
    ma, mb = MASSES
    springs = np.linalg.eigvalsh(SPRING)
    theta = 4 * np.pi * Q_POINTS[:, 0]
    out = np.zeros((len(theta), 6, 3))
    finite = np.zeros_like(out)
    conversion = np.sqrt(electron_volt / atomic_mass) * 1e-3
    for iq, angle in enumerate(theta):
        gap = np.sqrt((1 / ma - 1 / mb) ** 2 + 4 * np.cos(angle / 2) ** 2 / (ma * mb))
        lam = np.array([inverse_sum - gap, inverse_sum + gap])[:, None] * springs
        deriv = np.array([1, -1])[:, None] * (np.sin(angle) / (ma * mb * gap)) * springs
        order = np.argsort(lam, axis=None)
        speed = np.divide(LATTICE[0, 0] * conversion * deriv, 2 * np.sqrt(np.maximum(lam, 0)),
                          out=np.zeros_like(lam), where=lam > 1e-12)
        out[iq, :, 0] = speed.ravel()[order]
        step_cart = 1e-5
        step = step_cart * LATTICE[0, 0] / (2 * np.pi)
        plus = _reference_modes(angle / (2 * np.pi) + step)[0]
        minus = _reference_modes(angle / (2 * np.pi) - step)[0]
        finite[iq, :, 0] = (plus - minus) / (2 * step_cart) * (2 * np.pi * .1)
    np.testing.assert_allclose(finite, out, rtol=2e-7, atol=2e-7)
    return out, finite


def modal_velocity(provider, directory):
    _record(directory, {"disabled": {"calculate_velocity": False},
                        "enabled": {"calculate_velocity": True}})
    if provider == "ase":
        reference, finite = _analytic_velocities()
        np.savetxt(directory / "finite-difference-velocity-km-s.dat", finite.reshape(-1, 3))
        frequencies = np.array([_reference_modes(2 * q[0])[0] for q in Q_POINTS])
        unique = np.ones_like(frequencies, dtype=bool)
        unique[0, :3] = False
        return {"inactive": True, "bands": frequencies, "velocities": reference,
                "file_velocities": reference, "velocity_unique": unique, "file_unique": unique}

    disabled = _canvas_modal(directory, "disabled", calculate_velocity=False)
    enabled = _canvas_modal(directory, "enabled", calculate_velocity=True)
    table = directory / "enabled_phonon_unfolded_velocity.dat"
    file_velocities = file_unique = None
    if table.is_file():
        records = np.loadtxt(table)
        np.testing.assert_allclose(records[:, :4], np.column_stack((enabled.q_path_dist, Q_POINTS)), atol=2e-9)
        file_velocities = records[:, 4:22].reshape(-1, 6, 3)
        file_unique = records[:, 22:].astype(bool)
    return {"inactive": (getattr(disabled, "velocities", None) is None
                         and getattr(disabled, "velocity_unique", None) is None
                         and not list(directory.glob("disabled*velocity*"))),
            "bands": enabled.freqs, "velocities": getattr(enabled, "velocities", None),
            "velocity_unique": getattr(enabled, "velocity_unique", None),
            "file_velocities": file_velocities, "file_unique": file_unique}


def _analytic_adp(temperatures, shift):
    from scipy.constants import h, k, hbar, atomic_mass

    output = np.zeros((len(temperatures), 2, 3, 3))
    for k_frac in (np.arange(4) + shift) / 4:
        frequencies, modes = _reference_modes(k_frac)
        for mode, frequency in enumerate(frequencies):
            if frequency < 1e-5:
                continue
            frequency_hz = frequency * 1e12
            for i, temp in enumerate(temperatures):
                bose = 0 if temp == 0 else 1 / np.expm1(h * frequency_hz / (k * temp))
                for atom, mass in enumerate(MASSES):
                    v = modes[3 * atom : 3 * atom + 3, mode]
                    output[i, atom] += ((bose + .5) * hbar / (2 * np.pi * frequency_hz * mass * atomic_mass)
                                        * 1e20 / 4 * np.outer(v, v.conj()).real)
    return output


def _read_adp_table(path):
    records = np.loadtxt(path)
    a, b, c, yz, xz, xy = records[:, 3:].T
    return np.array([[a, xy, xz], [xy, b, yz], [xz, yz, c]]).transpose(2, 0, 1).reshape(-1, 2, 3, 3)


def modal_adp(provider, directory):
    sets = {"default": ([100., 200., 300., 500.], 0.), "custom": ([0., 75., 340.], .5)}
    _record(directory, {name: {"calculate_adp": True, "qpoint_shift": [shift, 0, 0],
                               **({"adp_temperatures": t} if name == "custom" else {})}
                        for name, (t, shift) in sets.items()})
    if provider == "ase":
        result = {}
        for name, (temperatures, shift) in sets.items():
            expected = _analytic_adp(temperatures, shift)
            result[name] = {"temperatures": temperatures, "tensors": expected, "file_tensors": expected}
        return {"inactive": True, **result}

    disabled = _canvas_modal(directory, "disabled", calculate_adp=False, adp_temperatures=[999])
    result = {"inactive": (getattr(disabled, "adp", None) is None
                           and not list(directory.glob("disabled*adp*")))}
    for name, (temperatures, shift) in sets.items():
        controls = {"adp_temperatures": temperatures} if name == "custom" else {}
        active = _canvas_modal(directory, name, calculate_adp=True, qpoint_shift=[shift, 0, 0], **controls)
        table = directory / f"{name}_phonon_unfolded_adp.dat"
        adp = getattr(active, "adp", None)
        result[name] = {"temperatures": adp["T"] if adp else None,
                        "tensors": adp["U_cart"] if adp else None,
                        "file_tensors": _read_adp_table(table) if table.is_file() else None}
    return result


def _reference_frames(q, band, scale, num_frames):
    from ase import Atoms

    k_frac = 2 * q
    frequencies, vectors = _reference_modes(k_frac)
    cart_mode = vectors[:, band - 1].reshape(2, 3) / np.sqrt(MASSES)[:, None]
    largest = cart_mode.ravel()[np.argmax(np.abs(cart_mode))]
    cart_mode *= largest.conjugate() / abs(largest)
    cart_mode *= scale / np.linalg.norm(cart_mode, axis=1).max()

    repeats = Fraction(k_frac).denominator
    motif = Atoms(ELEMENTS, scaled_positions=BASIS, cell=LATTICE, pbc=(True, False, False))
    # The serialized supercell is basis-major; ASE's repeat is cell-major.
    atoms = motif.repeat((repeats, 1, 1))[np.arange(2 * repeats).reshape(-1, 2).T.ravel()]
    cell_phases = np.exp(2j * np.pi * k_frac * np.arange(repeats))
    mode = (cart_mode[:, None, :] * cell_phases[None, :, None]).reshape(-1, 3)
    phases = np.exp(-2j * np.pi * np.arange(num_frames) / num_frames)
    return {"elements": atoms.get_chemical_symbols(), "cell": atoms.cell.array,
            "positions": atoms.positions, "shifts": (phases[:, None, None] * mode).real,
            "frequency": frequencies[band - 1]}


def _read_vesta(path):
    from ase.cell import Cell

    lines = path.read_text(encoding="utf-8").splitlines()
    title = lines[lines.index("TITLE") + 1]
    cell = Cell.fromcellpar(list(map(float, lines[lines.index("CELLP") + 1].split()))).array
    sites = []
    line = lines.index("STRUC") + 1
    while lines[line].split()[0] != "0":
        sites.append(lines[line].split())
        line += 2
    vectors = []
    line = lines.index("VECTR") + 1
    while lines[line].split()[0] != "0":
        vectors.append(lines[line].split())
        assert lines[line + 1].split()[0] == vectors[-1][0]
        assert lines[line + 2].split()[0] == "0"
        line += 3
    assert len(vectors) == len(sites)
    return {"elements": [site[1] for site in sites], "cell": cell,
            "positions": np.array([[float(s) for s in site[4:7]] for site in sites]) @ cell,
            "shifts": np.array([[float(s) for s in v[1:4]] for v in vectors])[None, :, :],
            "frequency": float(re.search(r"Frequency:\s*([-+\d.]+)", title)[1])}


def _read_mode(path, fmt, expected_band):
    from ase.io import read

    if fmt == "vesta":
        return _read_vesta(path)
    images = read(path, index=":", format="xsf" if fmt == "axsf" else "extxyz")
    all_pos = np.array([atoms.positions for atoms in images])
    equilibrium = all_pos.mean(axis=0)
    assert all(atoms.pbc.tolist() == [True, False, False] for atoms in images)
    if fmt == "extxyz":
        assert all(atoms.info["Mode"] == expected_band for atoms in images)
        np.testing.assert_allclose([atoms.arrays["vector"] for atoms in images],
                                   all_pos - equilibrium, atol=2e-8)
        frequency = images[0].info["Frequency_THz"]
    else:
        title = Path(path).read_text(encoding="utf-8").splitlines()[0]
        frequency = float(re.search(r"Frequency:\s*([-+\d.]+)", title)[1])
    return {"elements": images[0].get_chemical_symbols(), "cell": images[0].cell.array,
            "positions": equilibrium, "shifts": all_pos - equilibrium, "frequency": frequency}


def _sort_frame_sites(frames):
    """Compare the two files by element and equilibrium site, independent of atom order."""
    sites = frames["positions"]
    species = np.array([ELEMENTS.index(symbol) for symbol in frames["elements"]])
    order = np.lexsort((sites[:, 2], sites[:, 1], sites[:, 0], species))
    return {**frames, "positions": sites[order], "shifts": frames["shifts"][:, order],
            "elements": [frames["elements"][i] for i in order]}


def modal_animations(provider, directory):
    controls = {
        "vesta": {"animate_band": "1:2", "animate_qpoint": "X", "animate_format": "vesta", "animate_scale": .34},
        "axsf": {"animate_band": "2", "animate_qpoint": "3", "animate_format": "axsf", "animate_scale": .34},
        "small": {"animate_band": "2", "animate_qpoint": ".125 0 0", "animate_format": "extxyz", "animate_scale": .17},
        "large": {"animate_band": "2", "animate_qpoint": ".125 0 0", "animate_format": "extxyz", "animate_scale": .51},
        "all": {"animate_band": "4", "animate_qpoint": "all", "animate_format": "extxyz", "animate_scale": .21,
                "qpath_segments": [("GAMMA", [0, 0, 0], "X", [.125, 0, 0], 2),
                                   ("X", [.125, 0, 0], "Y", [.375, 0, 0], 2),
                                   ("Y", [.375, 0, 0], "GAMMA", [0, 0, 0], 2)]},
    }
    _record(directory, controls)
    expected = {"vesta": [(1, .125, "X"), (2, .125, "X")], "axsf": [(2, .375, "q3")],
                "small": [(2, .125, "q2")], "large": [(2, .125, "q2")],
                "all": [(4, 0., "GAMMA"), (4, 0., "GAMMA_q4"), (4, .125, "X"), (4, .375, "Y")]}

    if provider == "ase":
        out = {"inactive": True}
        for key, spec in controls.items():
            fmt = spec["animate_format"]
            out[key] = {"names": [f"{key}_phonon_mode_b{b}_{label}.{fmt}" for b, _, label in expected[key]],
                        "frames": [_reference_frames(q, b, spec["animate_scale"], 1 if fmt == "vesta" else 24)
                                   for b, q, _ in expected[key]]}
        return out

    _canvas_modal(directory, "disabled", animate_band=None, animate_qpoint="Y",
                  animate_format="extxyz", animate_scale=.41)
    out = {"inactive": not list(directory.glob("disabled*mode*"))}
    for key, spec in controls.items():
        fmt = spec["animate_format"]
        result = _canvas_modal(directory, key, **spec)
        files = sorted(directory.glob(f"{key}*_mode*.{fmt}"))
        if files:
            assert [p.resolve() for p in files] == sorted(result.animation_files)
        out[key] = {"names": [p.name for p in files], "frames": [
            _sort_frame_sites(_read_mode(path, fmt, band)) for path, (band, _, _) in zip(files, expected[key])
        ]}
    return out


CASES = [
    ("remaining23_unfolding_velocity", "PhononUnfoldingEngine.run",
     "analytic alternating-mass chain derivative plus centered frequency differences", "analytic",
     "folded mode frequencies and vectors from return data and file with the switch off/on", "THz; km/s",
     2e-7, 2e-7, modal_velocity),
    ("remaining23_unfolding_adp", "PhononUnfoldingEngine.run",
     "Cartesian quantum covariance of a two-mass chain on default and shifted SBZ meshes", "analytic",
     "temperature grids, anisotropic atom tensors and file tables with the switch off/on", "K; Å²",
     3e-8, 3e-7, modal_adp),
    ("remaining23_unfolding_animations", "PhononUnfoldingEngine.run",
     "analytic mass-weighted Bloch oscillator, ASE supercell and AXSF/ExtXYZ readers plus VESTA parsing",
     "ASE + analytic", "band and q selection, amplitude, positions, vectors and format-specific readback",
     "Å; THz", 1e-7, 2e-7, modal_animations),
]

CASE_OPTIONS = {
    "remaining23_unfolding_velocity": (("unfolding", "calculate_velocity", "parameter"),),
    "remaining23_unfolding_adp": tuple(("unfolding", key, "parameter")
                                      for key in ("calculate_adp", "adp_temperatures")),
    "remaining23_unfolding_animations": (
        *(("unfolding", key, "parameter") for key in ("animate_band", "animate_qpoint", "animate_scale")),
        *(("unfolding", "animate_format", fmt) for fmt in ("vesta", "axsf", "extxyz")),
    ),
}
